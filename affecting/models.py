from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel


class ResidualDilatedBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.shortcut = nn.Identity() if in_ch == out_ch else nn.Conv1d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.dropout(out)
        out = self.act(out + residual)
        return out


class TemporalBranch(nn.Module):
    def __init__(self, in_dim: int, channels: int, dropout: float) -> None:
        super().__init__()
        self.proj = nn.Conv1d(in_dim, channels, kernel_size=1)
        self.blocks = nn.Sequential(
            ResidualDilatedBlock(channels, channels, dilation=1, dropout=dropout),
            ResidualDilatedBlock(channels, channels, dilation=2, dropout=dropout),
            ResidualDilatedBlock(channels, channels, dilation=4, dropout=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        x = x.transpose(1, 2)  # [B, C, T]
        x = self.proj(x)
        return self.blocks(x)


class AttentionPooling(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        attn_logits = self.score(x).squeeze(-1)
        attn = torch.softmax(attn_logits, dim=-1)
        pooled = torch.einsum("bt,btc->bc", attn, x)
        return pooled


class DualBranchTransformerClassifier(nn.Module):
    def __init__(
        self,
        mocap_in_dim: int,
        emg_in_dim: int,
        mocap_channels: int,
        emg_channels: int,
        transformer_layers: int,
        transformer_heads: int,
        dropout: float,
        use_emg: bool = True,
    ) -> None:
        super().__init__()
        self.use_emg = use_emg

        self.mocap_in_dim = int(mocap_in_dim)
        self.emg_in_dim = int(emg_in_dim)
        self.mocap_branch = TemporalBranch(self.mocap_in_dim, mocap_channels, dropout=dropout)
        if use_emg and self.emg_in_dim > 0:
            self.emg_branch = TemporalBranch(self.emg_in_dim, emg_channels, dropout=dropout)
            fusion_dim = mocap_channels + emg_channels
        else:
            self.emg_branch = None
            fusion_dim = mocap_channels

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=fusion_dim,
            nhead=transformer_heads,
            dim_feedforward=fusion_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=transformer_layers,
            enable_nested_tensor=False,
        )
        self.pool = AttentionPooling(fusion_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mocap = x[..., : self.mocap_in_dim]
        mocap_feat = self.mocap_branch(mocap)

        if self.use_emg and self.emg_branch is not None:
            emg = x[..., self.mocap_in_dim : self.mocap_in_dim + self.emg_in_dim]
            emg_feat = self.emg_branch(emg)
            feat = torch.cat([mocap_feat, emg_feat], dim=1)
        else:
            feat = mocap_feat

        feat = feat.transpose(1, 2)  # [B, T, C]
        if feat.device.type != "cpu":
            # DGX Spark (aarch64 / GB10 / PyTorch 2.10+cu128): Flash-SDP and
            # MemEfficient-SDP kernels can deadlock during backward on this
            # hardware+driver combo.  Force math SDP to avoid the hang.
            with sdpa_kernel(SDPBackend.MATH):
                feat = self.transformer(feat)
        pooled = self.pool(feat)
        logits = self.classifier(pooled).squeeze(-1)
        return logits


class EarlyFusionTemporalClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        fusion_channels: int,
        transformer_layers: int,
        transformer_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.branch = TemporalBranch(self.input_dim, fusion_channels, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=fusion_channels,
            nhead=transformer_heads,
            dim_feedforward=fusion_channels * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=transformer_layers,
            enable_nested_tensor=False,
        )
        self.pool = AttentionPooling(fusion_channels)
        self.classifier = nn.Sequential(
            nn.LayerNorm(fusion_channels),
            nn.Dropout(dropout),
            nn.Linear(fusion_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.branch(x).transpose(1, 2)
        if feat.device.type != "cpu":
            # DGX Spark (aarch64 / GB10 / PyTorch 2.10+cu128): Flash-SDP and
            # MemEfficient-SDP kernels can deadlock during backward on this
            # hardware+driver combo.  Force math SDP to avoid the hang.
            with sdpa_kernel(SDPBackend.MATH):
                feat = self.transformer(feat)
        pooled = self.pool(feat)
        logits = self.classifier(pooled).squeeze(-1)
        return logits


class LateFusionDualHeadClassifier(nn.Module):
    def __init__(
        self,
        mocap_in_dim: int,
        emg_in_dim: int,
        mocap_channels: int,
        emg_channels: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.mocap_in_dim = int(mocap_in_dim)
        self.emg_in_dim = int(emg_in_dim)
        self.mocap_branch = TemporalBranch(self.mocap_in_dim, mocap_channels, dropout=dropout)
        self.emg_branch = TemporalBranch(self.emg_in_dim, emg_channels, dropout=dropout)
        self.mocap_pool = AttentionPooling(mocap_channels)
        self.emg_pool = AttentionPooling(emg_channels)
        self.mocap_head = nn.Sequential(
            nn.LayerNorm(mocap_channels),
            nn.Dropout(dropout),
            nn.Linear(mocap_channels, 1),
        )
        self.emg_head = nn.Sequential(
            nn.LayerNorm(emg_channels),
            nn.Dropout(dropout),
            nn.Linear(emg_channels, 1),
        )
        self.alpha_logit = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mocap = x[..., : self.mocap_in_dim]
        emg = x[..., self.mocap_in_dim : self.mocap_in_dim + self.emg_in_dim]

        mocap_feat = self.mocap_branch(mocap).transpose(1, 2)
        emg_feat = self.emg_branch(emg).transpose(1, 2)

        mocap_logit = self.mocap_head(self.mocap_pool(mocap_feat)).squeeze(-1)
        emg_logit = self.emg_head(self.emg_pool(emg_feat)).squeeze(-1)
        alpha = torch.sigmoid(self.alpha_logit)
        return alpha * mocap_logit + (1.0 - alpha) * emg_logit


class SingleBranchTCNClassifier(nn.Module):
    def __init__(self, mocap_in_dim: int, channels: int, dropout: float) -> None:
        super().__init__()
        self.mocap_in_dim = int(mocap_in_dim)
        self.branch = TemporalBranch(self.mocap_in_dim, channels, dropout=dropout)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Dropout(dropout),
            nn.Linear(channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mocap = x[..., : self.mocap_in_dim]
        feat = self.branch(mocap)  # [B, C, T]
        pooled = self.pool(feat).squeeze(-1)
        logits = self.classifier(pooled).squeeze(-1)
        return logits


@dataclass
class MajorityBaseline:
    positive_probability: float = 0.0

    def fit(self, labels: torch.Tensor | list[float] | list[int]) -> None:
        if isinstance(labels, torch.Tensor):
            labels_t = labels.float()
            self.positive_probability = float(labels_t.mean().item())
        else:
            if not labels:
                self.positive_probability = 0.0
            else:
                self.positive_probability = float(sum(labels) / len(labels))

    def predict_prob(self, n_samples: int) -> torch.Tensor:
        return torch.full((n_samples,), self.positive_probability, dtype=torch.float32)


def build_model(model_cfg: dict) -> nn.Module | MajorityBaseline:
    variant = model_cfg["variant"]
    dropout = float(model_cfg["dropout"])
    mocap_in_dim = int(model_cfg.get("mocap_input_dim", 66))
    emg_in_dim = int(model_cfg.get("emg_input_dim", 4))
    total_input_dim = int(model_cfg.get("total_input_dim", mocap_in_dim + emg_in_dim))

    if variant == "early_fusion_temporal":
        fusion_channels = int(model_cfg.get("fusion_channels", model_cfg.get("mocap_channels", 128)))
        return EarlyFusionTemporalClassifier(
            input_dim=total_input_dim,
            fusion_channels=fusion_channels,
            transformer_layers=int(model_cfg["transformer_layers"]),
            transformer_heads=int(model_cfg["transformer_heads"]),
            dropout=dropout,
        )

    if variant in {"middle_fusion_dual_branch", "dual_branch_transformer"}:
        return DualBranchTransformerClassifier(
            mocap_in_dim=mocap_in_dim,
            emg_in_dim=emg_in_dim,
            mocap_channels=int(model_cfg["mocap_channels"]),
            emg_channels=int(model_cfg["emg_channels"]),
            transformer_layers=int(model_cfg["transformer_layers"]),
            transformer_heads=int(model_cfg["transformer_heads"]),
            dropout=dropout,
            use_emg=True,
        )
    if variant == "dual_branch_no_emg":
        return DualBranchTransformerClassifier(
            mocap_in_dim=mocap_in_dim,
            emg_in_dim=emg_in_dim,
            mocap_channels=int(model_cfg["mocap_channels"]),
            emg_channels=int(model_cfg["emg_channels"]),
            transformer_layers=int(model_cfg["transformer_layers"]),
            transformer_heads=int(model_cfg["transformer_heads"]),
            dropout=dropout,
            use_emg=False,
        )
    if variant == "late_fusion_dual_head":
        if emg_in_dim <= 0:
            raise ValueError("late_fusion_dual_head requires emg_input_dim > 0")
        return LateFusionDualHeadClassifier(
            mocap_in_dim=mocap_in_dim,
            emg_in_dim=emg_in_dim,
            mocap_channels=int(model_cfg["mocap_channels"]),
            emg_channels=int(model_cfg["emg_channels"]),
            dropout=dropout,
        )
    if variant == "single_branch_tcn":
        return SingleBranchTCNClassifier(
            mocap_in_dim=mocap_in_dim,
            channels=int(model_cfg["mocap_channels"]),
            dropout=dropout,
        )
    if variant == "majority_baseline":
        return MajorityBaseline()

    raise ValueError(f"Unknown model.variant: {variant}")
