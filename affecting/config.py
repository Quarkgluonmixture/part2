from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "data": {
        "roots": ["train", "validation"],
        "feature_set": "raw",  # raw | engineered
        "emg_rms_window": 9,
    },
    "window": {
        "size": 180,
        "stride": 45,
        "label_ratio": 0.1,
    },
    "cv": {
        "protocol": "loso",
        "group_by": "subject",
        "val_ratio": 0.2,
        "val_min_subjects": 1,
    },
    "model": {
        "variant": "middle_fusion_dual_branch",
        "mocap_channels": 128,
        "emg_channels": 32,
        "fusion_channels": 160,
        "transformer_layers": 2,
        "transformer_heads": 4,
        "dropout": 0.2,
    },
    "train": {
        "seeds": [42, 43, 44],
        "batch_size": 256,
        "max_epoch": 80,
        "early_stop": 12,
        "learning_rate": 3e-4,
        "weight_decay": 1e-2,
        "grad_clip": 1.0,
        "amp": True,
        "num_workers": 4,
        "pin_memory": True,
        "device": "auto",
        "output_dir": "outputs",
        "run_name": None,
        "threshold": 0.5,
        "save_train_predictions": False,
        "threshold_tuning": {
            "enabled": True,
            "min": 0.10,
            "max": 0.90,
            "step": 0.02,
        },
        "weighted_sampler": {
            "enabled": True,
        },
    },
    "evaluate": {
        "threshold": 0.5,
        "bootstrap_iters": 1000,
        "bootstrap_seed": 123,
        "top_error_plots": 8,
        "use_existing_pred": True,
        "save_confusion_plots": True,
    },
    "predict": {
        "checkpoint": "auto",
        "threshold": 0.5,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _ensure_type(value: Any, expected: type | tuple[type, ...], key: str) -> None:
    if not isinstance(value, expected):
        if isinstance(expected, tuple):
            expected_name = "/".join(t.__name__ for t in expected)
        else:
            expected_name = expected.__name__
        raise TypeError(f"Config key '{key}' expects {expected_name}, got {type(value).__name__}")


def validate_config(cfg: dict[str, Any]) -> None:
    required_top = ["data", "window", "cv", "model", "train", "evaluate", "predict"]
    for key in required_top:
        if key not in cfg:
            raise KeyError(f"Missing config section: '{key}'")

    _ensure_type(cfg["data"]["roots"], list, "data.roots")
    _ensure_type(cfg["data"]["feature_set"], str, "data.feature_set")
    if cfg["data"]["feature_set"] not in {"raw", "engineered"}:
        raise ValueError("data.feature_set must be one of: raw, engineered")
    _ensure_type(cfg["data"]["emg_rms_window"], int, "data.emg_rms_window")
    if cfg["data"]["emg_rms_window"] <= 0:
        raise ValueError("data.emg_rms_window must be > 0")

    _ensure_type(cfg["window"]["size"], int, "window.size")
    _ensure_type(cfg["window"]["stride"], int, "window.stride")
    _ensure_type(cfg["window"]["label_ratio"], (int, float), "window.label_ratio")
    if cfg["window"]["size"] <= 0:
        raise ValueError("window.size must be > 0")
    if cfg["window"]["stride"] <= 0:
        raise ValueError("window.stride must be > 0")

    if cfg["cv"]["protocol"] != "loso":
        raise ValueError("Only cv.protocol='loso' is supported")
    if cfg["cv"]["group_by"] != "subject":
        raise ValueError("Only cv.group_by='subject' is supported")

    _ensure_type(cfg["model"]["variant"], str, "model.variant")
    _ensure_type(cfg["model"]["dropout"], (int, float), "model.dropout")

    variant = str(cfg["model"]["variant"])
    transformer_variants = {"early_fusion_temporal", "middle_fusion_dual_branch", "dual_branch_transformer", "dual_branch_no_emg"}
    if variant in transformer_variants:
        _ensure_type(cfg["model"]["transformer_layers"], int, "model.transformer_layers")
        _ensure_type(cfg["model"]["transformer_heads"], int, "model.transformer_heads")
        heads = int(cfg["model"]["transformer_heads"])
        if heads <= 0:
            raise ValueError("model.transformer_heads must be > 0")

        if variant == "early_fusion_temporal":
            _ensure_type(cfg["model"]["fusion_channels"], int, "model.fusion_channels")
            fusion_dim = int(cfg["model"]["fusion_channels"])
            if fusion_dim % heads != 0:
                raise ValueError(
                    f"early_fusion_temporal requires model.fusion_channels ({fusion_dim}) "
                    f"to be divisible by model.transformer_heads ({heads})"
                )
        elif variant == "dual_branch_no_emg":
            _ensure_type(cfg["model"]["mocap_channels"], int, "model.mocap_channels")
            fusion_dim = int(cfg["model"]["mocap_channels"])
            if fusion_dim % heads != 0:
                raise ValueError(
                    f"{variant} requires model.mocap_channels ({fusion_dim}) "
                    f"to be divisible by model.transformer_heads ({heads})"
                )
        else:
            _ensure_type(cfg["model"]["mocap_channels"], int, "model.mocap_channels")
            _ensure_type(cfg["model"]["emg_channels"], int, "model.emg_channels")
            fusion_dim = int(cfg["model"]["mocap_channels"]) + int(cfg["model"]["emg_channels"])
            if fusion_dim % heads != 0:
                raise ValueError(
                    f"{variant} requires mocap_channels + emg_channels ({fusion_dim}) "
                    f"to be divisible by model.transformer_heads ({heads})"
                )

    _ensure_type(cfg["train"]["seeds"], list, "train.seeds")
    _ensure_type(cfg["train"]["batch_size"], int, "train.batch_size")
    _ensure_type(cfg["train"]["max_epoch"], int, "train.max_epoch")
    _ensure_type(cfg["train"]["early_stop"], int, "train.early_stop")
    _ensure_type(cfg["train"]["learning_rate"], (int, float), "train.learning_rate")
    _ensure_type(cfg["train"]["weight_decay"], (int, float), "train.weight_decay")
    _ensure_type(cfg["train"]["grad_clip"], (int, float), "train.grad_clip")
    _ensure_type(cfg["train"]["threshold_tuning"], dict, "train.threshold_tuning")
    _ensure_type(cfg["train"]["threshold_tuning"]["enabled"], bool, "train.threshold_tuning.enabled")
    _ensure_type(cfg["train"]["threshold_tuning"]["min"], (int, float), "train.threshold_tuning.min")
    _ensure_type(cfg["train"]["threshold_tuning"]["max"], (int, float), "train.threshold_tuning.max")
    _ensure_type(cfg["train"]["threshold_tuning"]["step"], (int, float), "train.threshold_tuning.step")
    _ensure_type(cfg["train"]["weighted_sampler"], dict, "train.weighted_sampler")
    _ensure_type(cfg["train"]["weighted_sampler"]["enabled"], bool, "train.weighted_sampler.enabled")

    _ensure_type(cfg["evaluate"]["bootstrap_iters"], int, "evaluate.bootstrap_iters")
    _ensure_type(cfg["evaluate"]["top_error_plots"], int, "evaluate.top_error_plots")
    _ensure_type(cfg["evaluate"]["use_existing_pred"], bool, "evaluate.use_existing_pred")
    _ensure_type(cfg["evaluate"]["save_confusion_plots"], bool, "evaluate.save_confusion_plots")


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}

    if not isinstance(user_cfg, dict):
        raise TypeError("Top-level config must be a dictionary")

    cfg = _deep_merge(DEFAULT_CONFIG, user_cfg)
    validate_config(cfg)
    return cfg


def save_effective_config(cfg: dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
