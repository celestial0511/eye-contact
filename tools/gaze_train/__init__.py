"""Offline training tooling for the gated repair eye-contact model.

Importing this package is side-effect free and never imports ``torch``.
Commands live in ``tools.gaze_train.__main__``.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

TOOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parents[1]
DEFAULT_CONFIG_PATH = TOOL_DIR / "defaults.toml"

MODEL_VERSION = "gated-repair-v2"
PREPROCESS_VERSION = "roi-v1"
PAIR_SCHEMA = "gaze-pair-v1"
RIGHTS_SCHEMA = "gaze-rights-v1"
EVAL_SCHEMA = "gaze-eval-v1"
CHECKPOINT_SCHEMA = "gaze-ckpt-v1"
CONFIG_SCHEMA = 1

KINDS = {
    "small_left": 1,
    "small_right": 1,
    "small_vertical": 1,
    "front": 0,
    "closed": 0,
    "large_side": 0,
}
ALLOWED_USE = ("train", "eval", "release")
SPLITS = ("train", "val", "test")


class GazeTrainError(Exception):
    """Base class for actionable errors reported by the training CLI."""


class ConfigError(GazeTrainError, ValueError):
    """Raised when a defaults.toml override is malformed."""


def _expect_mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"config {path} must be a table")
    return value


def _check_keys(table: dict[str, Any], expected: set[str], path: str) -> None:
    missing = sorted(expected - set(table))
    extra = sorted(set(table) - expected)
    if missing:
        raise ConfigError(f"config {path} missing keys: {', '.join(missing)}")
    if extra:
        raise ConfigError(f"config {path} has unknown keys: {', '.join(extra)}")


def _number(value: Any, path: str, *, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"config {path} must be a number")
    number = float(value)
    if not (low <= number <= high):
        raise ConfigError(f"config {path} must be within [{low}, {high}]")
    return number


def _integer(value: Any, path: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"config {path} must be an integer")
    if value < minimum:
        raise ConfigError(f"config {path} must be >= {minimum}")
    return value


def validate_config(raw: Any) -> dict[str, Any]:
    """Validate a loaded configuration dictionary and return a deep copy."""
    config = _expect_mapping(raw, "root")
    _check_keys(
        config,
        {"schema", "device", "seed", "model", "roi", "baseline", "loss", "train", "data"},
        "root",
    )
    if config["schema"] != CONFIG_SCHEMA:
        raise ConfigError(f"config schema must be {CONFIG_SCHEMA}")
    if not isinstance(config["device"], str) or not config["device"]:
        raise ConfigError("config device must be a non-empty string")
    _integer(config["seed"], "seed", minimum=0)

    model = _expect_mapping(config["model"], "model")
    _check_keys(
        model,
        {
            "version",
            "preprocess",
            "stem_channels",
            "encoder_channels",
            "residual_scale",
            "gate_threshold",
        },
        "model",
    )
    if model["version"] != MODEL_VERSION:
        raise ConfigError(f"config model.version must be {MODEL_VERSION!r}")
    if model["preprocess"] != PREPROCESS_VERSION:
        raise ConfigError(f"config model.preprocess must be {PREPROCESS_VERSION!r}")
    _integer(model["stem_channels"], "model.stem_channels", minimum=1)
    channels = model["encoder_channels"]
    if (
        not isinstance(channels, list)
        or len(channels) != 2
        or any(isinstance(c, bool) or not isinstance(c, int) or c < 1 for c in channels)
    ):
        raise ConfigError("config model.encoder_channels must be two positive integers")
    _number(model["residual_scale"], "model.residual_scale", low=0.0, high=1.0)
    if float(model["residual_scale"]) <= 0.0:
        raise ConfigError("config model.residual_scale must be > 0")
    _number(model["gate_threshold"], "model.gate_threshold", low=0.0, high=1.0)
    if not 0.0 < float(model["gate_threshold"]) < 1.0:
        raise ConfigError("config model.gate_threshold must be within (0, 1)")

    roi = _expect_mapping(config["roi"], "roi")
    _check_keys(roi, {"width", "height", "context", "edge_fade"}, "roi")
    _integer(roi["width"], "roi.width", minimum=4)
    _integer(roi["height"], "roi.height", minimum=4)
    if roi["width"] % 4 or roi["height"] % 4:
        raise ConfigError("config roi width/height must be divisible by 4")
    _number(roi["context"], "roi.context", low=0.0, high=1.0)
    fade = _number(roi["edge_fade"], "roi.edge_fade", low=0.0, high=1.0)
    if fade <= 0.0:
        raise ConfigError("config roi.edge_fade must be > 0")

    baseline = _expect_mapping(config["baseline"], "baseline")
    _check_keys(
        baseline,
        {"min_confidence", "max_shift_ratio", "strength"},
        "baseline",
    )
    _number(baseline["min_confidence"], "baseline.min_confidence", low=0.0, high=1.0)
    ratio = _number(baseline["max_shift_ratio"], "baseline.max_shift_ratio", low=0.0, high=0.9)
    if ratio <= 0.0:
        raise ConfigError("config baseline.max_shift_ratio must be > 0")
    _number(baseline["strength"], "baseline.strength", low=0.0, high=1.0)

    loss = _expect_mapping(config["loss"], "loss")
    _check_keys(
        loss,
        {"roi_weight", "edge_weight", "gate_weight", "keep_weight"},
        "loss",
    )
    for key in ("roi_weight", "edge_weight", "gate_weight", "keep_weight"):
        _number(loss[key], f"loss.{key}", low=0.0, high=100.0)

    train = _expect_mapping(config["train"], "train")
    _check_keys(
        train,
        {
            "batch_size",
            "num_workers",
            "max_epochs",
            "early_stop_patience",
            "learning_rate",
            "weight_decay",
            "adam_foreach",
            "adam_fused",
        },
        "train",
    )
    _integer(train["batch_size"], "train.batch_size", minimum=2)
    _integer(train["num_workers"], "train.num_workers", minimum=0)
    if train["num_workers"] != 0:
        raise ConfigError("config train.num_workers must be 0")
    _integer(train["max_epochs"], "train.max_epochs", minimum=1)
    _integer(train["early_stop_patience"], "train.early_stop_patience", minimum=1)
    lr = _number(train["learning_rate"], "train.learning_rate", low=0.0, high=1.0)
    if lr <= 0.0:
        raise ConfigError("config train.learning_rate must be > 0")
    _number(train["weight_decay"], "train.weight_decay", low=0.0, high=1.0)
    for flag in ("adam_foreach", "adam_fused"):
        if not isinstance(train[flag], bool):
            raise ConfigError(f"config train.{flag} must be a boolean")
        if train[flag]:
            raise ConfigError(f"config train.{flag} must be false for XPU training")

    data = _expect_mapping(config["data"], "data")
    _check_keys(data, {"subjects"}, "data")
    _integer(data["subjects"], "data.subjects", minimum=3)
    return config


def load_config(explicit: str | Path | None = None) -> dict[str, Any]:
    """Load the bundled defaults, optionally replaced entirely by ``explicit``."""
    path = Path(explicit) if explicit is not None else DEFAULT_CONFIG_PATH
    try:
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in config {path}: {exc}") from exc
    return validate_config(raw)


def network_config_from_config(config: dict[str, Any]) -> dict[str, Any]:
    """Primitive network/ROI/baseline metadata stored in checkpoints (no torch import)."""
    model = config["model"]
    roi = config["roi"]
    baseline = config["baseline"]
    return {
        "model_version": MODEL_VERSION,
        "preprocess_version": PREPROCESS_VERSION,
        "stem_channels": int(model["stem_channels"]),
        "encoder_channels": [int(value) for value in model["encoder_channels"]],
        "residual_scale": float(model["residual_scale"]),
        "gate_threshold": float(model["gate_threshold"]),
        "roi_width": int(roi["width"]),
        "roi_height": int(roi["height"]),
        "roi_context": float(roi["context"]),
        "roi_edge_fade": float(roi["edge_fade"]),
        "baseline_min_confidence": float(baseline["min_confidence"]),
        "baseline_max_shift_ratio": float(baseline["max_shift_ratio"]),
        "baseline_strength": float(baseline["strength"]),
    }
