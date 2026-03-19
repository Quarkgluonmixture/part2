from __future__ import annotations

import unittest

import torch

from affecting.models import build_model


class TestFusionModels(unittest.TestCase):
    def test_three_fusion_variants_forward_shape(self) -> None:
        batch = 4
        steps = 60
        mocap_dim = 198
        emg_dim = 8
        total_dim = mocap_dim + emg_dim
        x = torch.randn(batch, steps, total_dim)

        variants = [
            "early_fusion_temporal",
            "middle_fusion_dual_branch",
            "late_fusion_dual_head",
        ]

        for variant in variants:
            cfg = {
                "variant": variant,
                "mocap_channels": 32,
                "emg_channels": 16,
                "fusion_channels": 48,
                "transformer_layers": 1,
                "transformer_heads": 4,
                "dropout": 0.1,
                "mocap_input_dim": mocap_dim,
                "emg_input_dim": emg_dim,
                "total_input_dim": total_dim,
            }
            model = build_model(cfg)
            self.assertTrue(isinstance(model, torch.nn.Module))
            out = model(x)
            self.assertEqual(tuple(out.shape), (batch,))
            self.assertTrue(torch.isfinite(out).all().item())


if __name__ == "__main__":
    unittest.main()
