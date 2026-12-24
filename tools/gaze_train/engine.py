"""Training control flow, deterministic data order, dry-run and recovery.

Pure helpers (selection, balanced batches, checkpoint compatibility and
aggregation) are importable without torch. Torch imports happen only inside
explicit dry-run/train paths after the XPU device guard has passed; nothing in
this module performs real updates unless ``run_train`` is called after the CLI
``--confirm-train`` gate.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import shutil
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import (
    CHECKPOINT_SCHEMA,
    GazeTrainError,
    MODEL_VERSION,
    PREPROCESS_VERSION,
    REPO_ROOT,
    network_config_from_config,
)
from . import device as device_mod
from . import evaluate as evaluate_mod
from .pairs import load_manifest, load_rgb
from .regions import (
    build_dataset_samples,
    build_eye_samples,
    full_ellipse_mask,
    paste_roi,
    paste_roi_residual,
    reference_region_from_box,
    sample_input,
)

RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
NEGATIVE_MISEDIT_LIMIT = 0.05
CHECKPOINT_REQUIRED_KEYS = {
    "checkpoint_schema",
    "model_version",
    "preprocess_version",
    "network_config",
    "data_digest",
    "seed",
    "run_id",
    "epoch",
    "best_epoch",
    "best_score",
    "best_metrics",
    "early_stop_count",
    "model_state",
    "optimizer_state",
    "torch_rng_state",
    "sampler_rng_state",
}


@dataclass
class SelectionState:
    best_epoch: int = 0
    best_score: float = math.inf
    best_metrics: dict[str, float] = field(default_factory=dict)
    early_stop_count: int = 0

    def update(
        self,
        epoch: int,
        positive_mae: float,
        negative_misedit_rate: float,
        patience: int,
    ) -> dict[str, Any]:
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            raise GazeTrainError("epoch 必须是 >=1 的整数")
        if isinstance(patience, bool) or not isinstance(patience, int) or patience < 1:
            raise GazeTrainError("早停耐心必须是 >=1 的整数")
        values = (float(positive_mae), float(negative_misedit_rate))
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
            raise GazeTrainError("验证集指标必须是 [0, 1] 内的有限值")
        # 质量门槛先约束负例误改率 ≤5%，再在可行 checkpoint 中最小化正例 MAE。
        # 旧口径直接相加会把“几乎不编辑、误改为0但 MAE 变差”的保守模型选为最优。
        feasible = values[1] <= NEGATIVE_MISEDIT_LIMIT + 1e-12
        score = values[0] if feasible else 1.0 + values[0] + values[1]
        improved = score < self.best_score
        if improved:
            self.best_epoch = epoch
            self.best_score = score
            self.best_metrics = {
                "positive_mae": values[0],
                "negative_misedit_rate": values[1],
                "score": score,
                "negative_limit": NEGATIVE_MISEDIT_LIMIT,
            }
            self.early_stop_count = 0
        else:
            self.early_stop_count += 1
        return {
            "improved": improved,
            "should_stop": self.early_stop_count >= patience,
            "score": score,
            "best_epoch": self.best_epoch,
            "best_score": self.best_score,
            "early_stop_count": self.early_stop_count,
        }


def resume_next_epoch(completed_epoch: int, max_epochs: int) -> int:
    """Return the next full epoch after a validated checkpoint cursor."""
    if (
        isinstance(completed_epoch, bool)
        or not isinstance(completed_epoch, int)
        or completed_epoch < 1
    ):
        raise GazeTrainError("检查点轮次必须是 >=1 的整数")
    if isinstance(max_epochs, bool) or not isinstance(max_epochs, int) or max_epochs < 1:
        raise GazeTrainError("max_epochs 必须是 >=1 的整数")
    if completed_epoch >= max_epochs:
        raise GazeTrainError(
            f"检查点已完成最大轮次 {completed_epoch}/{max_epochs}，没有下一完整轮可恢复"
        )
    return completed_epoch + 1


def _draw_from_pool(
    pool: np.ndarray, bag: list[int], needed: int, rng: np.random.Generator
) -> list[int]:
    if len(bag) < needed:
        bag.clear()
        bag.extend(int(value) for value in rng.permutation(pool))
    chosen = bag[:needed]
    del bag[:needed]
    return chosen


def make_balanced_batches(
    positive_indices: list[int],
    negative_indices: list[int],
    batch_size: int,
    rng: np.random.Generator,
) -> list[list[int]]:
    """Deterministic balanced eye batches (half positive, half negative)."""
    if not positive_indices or not negative_indices:
        raise GazeTrainError("平衡采样需要同时存在正例和负例眼睛样本")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 2:
        raise GazeTrainError("训练 batch_size 至少为 2，且需同时容纳正负样本")
    if not isinstance(rng, np.random.Generator):
        raise GazeTrainError("make_balanced_batches 需要 numpy Generator")
    pos_pool = np.asarray(positive_indices, dtype=np.int64)
    neg_pool = np.asarray(negative_indices, dtype=np.int64)
    per_class = min(batch_size // 2, len(pos_pool), len(neg_pool))
    if per_class < 1:
        raise GazeTrainError("正负样本不足以组成平衡批次")
    n_batches = max(
        int(math.ceil(len(pos_pool) / per_class)),
        int(math.ceil(len(neg_pool) / per_class)),
    )
    pos_bag: list[int] = []
    neg_bag: list[int] = []
    batches: list[list[int]] = []
    for _ in range(n_batches):
        positives = _draw_from_pool(pos_pool, pos_bag, per_class, rng)
        negatives = _draw_from_pool(neg_pool, neg_bag, per_class, rng)
        combined = positives + negatives
        order = rng.permutation(len(combined))
        batches.append([combined[int(index)] for index in order])
    return batches


def checkpoint_expected(
    config: dict[str, Any], *, run_id: str, manifest_digest: str
) -> dict[str, Any]:
    if not isinstance(manifest_digest, str) or len(manifest_digest) != 64:
        raise GazeTrainError("数据清单摘要格式非法")
    return {
        "checkpoint_schema": CHECKPOINT_SCHEMA,
        "model_version": MODEL_VERSION,
        "preprocess_version": PREPROCESS_VERSION,
        "network_config": network_config_from_config(config),
        "data_digest": manifest_digest,
        "seed": int(config["seed"]),
        "run_id": run_id,
    }


def check_checkpoint_compatibility(
    state: Any, expected: dict[str, Any], *, require_epoch: bool = True
) -> None:
    """Reject incompatible checkpoints before touching any run file/state."""
    if not isinstance(state, dict):
        raise GazeTrainError("检查点根节点必须是字典")
    missing = sorted(CHECKPOINT_REQUIRED_KEYS - set(state))
    if missing:
        raise GazeTrainError(f"检查点缺少字段: {', '.join(missing)}")
    for field_name in (
        "checkpoint_schema",
        "model_version",
        "preprocess_version",
        "network_config",
        "data_digest",
        "seed",
        "run_id",
    ):
        if state[field_name] != expected[field_name]:
            raise GazeTrainError(
                f"检查点不匹配（{field_name}）：期望 {expected[field_name]!r}，"
                f"实际 {state[field_name]!r}；拒绝恢复或评测"
            )
    epoch = state["epoch"]
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise GazeTrainError("检查点 epoch 类型或取值非法")
    if require_epoch and epoch < 1:
        raise GazeTrainError("检查点 epoch 必须 >=1")
    best_epoch = state["best_epoch"]
    if isinstance(best_epoch, bool) or not isinstance(best_epoch, int) or best_epoch < 0:
        raise GazeTrainError("检查点 best_epoch 类型或取值非法")
    best_score = state["best_score"]
    if (
        isinstance(best_score, bool)
        or not isinstance(best_score, (int, float))
        or not math.isfinite(float(best_score))
    ):
        raise GazeTrainError("检查点 best_score 必须是有限数值")
    early_stop = state["early_stop_count"]
    if isinstance(early_stop, bool) or not isinstance(early_stop, int) or early_stop < 0:
        raise GazeTrainError("检查点 early_stop_count 类型或取值非法")
    if not isinstance(state["best_metrics"], dict):
        raise GazeTrainError("检查点 best_metrics 必须是字典")
    if not isinstance(state["model_state"], dict) or not state["model_state"]:
        raise GazeTrainError("检查点 model_state 必须是非空字典")
    if not isinstance(state["optimizer_state"], dict):
        raise GazeTrainError("检查点 optimizer_state 必须是字典")
    if state["torch_rng_state"] is None or not isinstance(state["sampler_rng_state"], str):
        raise GazeTrainError("检查点随机状态字段非法")


def load_checkpoint_file(torch_module: Any, path: Path) -> dict[str, Any]:
    """Load only local trusted tensors/basic types with weights_only=True."""
    try:
        state = torch_module.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - explain strict safe loading failure
        raise GazeTrainError(
            f"检查点无法安全加载（要求 weights_only=True 的本地自有文件）: {exc}"
        ) from exc
    if not isinstance(state, dict):
        raise GazeTrainError("检查点内容必须是字典")
    return state


def save_checkpoint_atomic(
    torch_module: Any, state: dict[str, Any], path: Path
) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch_module.save(state, tmp)
        os.replace(tmp, path)
    except Exception as exc:  # noqa: BLE001 - surface checkpoint write failures
        raise GazeTrainError(f"保存检查点失败（{path.name}）: {exc}") from exc
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def copy_state_to_cpu(torch_module: Any, value: Any) -> Any:
    """Recursively clone tensors to CPU so checkpoints hold only tensors/basics."""
    if torch_module.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {
            key: copy_state_to_cpu(torch_module, item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [copy_state_to_cpu(torch_module, item) for item in value]
    if isinstance(value, tuple):
        return tuple(copy_state_to_cpu(torch_module, item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise GazeTrainError(f"检查点包含不支持的类型: {type(value).__name__}")


def copy_state_to_device(torch_module: Any, value: Any, device: Any) -> Any:
    if torch_module.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {
            key: copy_state_to_device(torch_module, item, device)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [copy_state_to_device(torch_module, item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(copy_state_to_device(torch_module, item, device) for item in value)
    return value


def runs_root() -> Path:
    return (REPO_ROOT / "local" / "gaze" / "runs").resolve()


def run_dir_for(run_id: str) -> Path:
    if not isinstance(run_id, str) or not RUN_ID_RE.match(run_id):
        raise GazeTrainError(
            "run_id 只允许字母、数字、点、下划线和连字符（1~64 字符），禁止路径分隔符"
        )
    root = runs_root()
    directory = (root / run_id).resolve()
    try:
        directory.relative_to(root)
    except ValueError as exc:
        raise GazeTrainError("run_id 解析后逃逸出本地运行目录") from exc
    return directory


def augment_roi_arrays(
    source_roi: np.ndarray,
    candidate_roi: np.ndarray,
    target_roi: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Paired train-only flip + colour augmentation applied identically to S/G/T."""
    flip = bool(rng.integers(0, 2))
    if flip:
        source_roi = source_roi[:, ::-1, :]
        candidate_roi = candidate_roi[:, ::-1, :]
        target_roi = target_roi[:, ::-1, :]
        mask = mask[:, ::-1]
    contrast = float(rng.uniform(0.9, 1.1))
    offset = float(rng.uniform(-0.03, 0.03))

    def _apply(array: np.ndarray) -> np.ndarray:
        return np.clip((array - 0.5) * contrast + 0.5 + offset, 0.0, 1.0).astype(np.float32)

    return (
        np.ascontiguousarray(_apply(source_roi)),
        np.ascontiguousarray(_apply(candidate_roi)),
        np.ascontiguousarray(_apply(target_roi)),
        np.ascontiguousarray(mask, dtype=np.float32),
    )


def collate_samples(
    samples: list[Any],
    config: dict[str, Any],
    torch_module: Any,
    device: Any,
    *,
    augment_rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Turn eye samples into device tensors (and optionally paired augment)."""
    sources: list[np.ndarray] = []
    candidates: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    edits: list[float] = []
    moved: list[bool] = []
    for sample in samples:
        if not sample.valid or sample.source_roi is None or sample.candidate_roi is None or sample.target_roi is None or sample.mask is None:
            raise GazeTrainError("训练批次包含无效眼睛样本")
        source = sample.source_roi
        candidate = sample.candidate_roi
        target = sample.target_roi
        mask = sample.mask
        if augment_rng is not None:
            source, candidate, target, mask = augment_roi_arrays(
                source, candidate, target, mask, augment_rng
            )
        sources.append(np.transpose(source, (2, 0, 1)))
        candidates.append(np.transpose(candidate, (2, 0, 1)))
        targets.append(np.transpose(target, (2, 0, 1)))
        masks.append(mask[None, :, :])
        edits.append(float(sample.edit))
        moved.append(bool(sample.moved))
    source_arr = np.ascontiguousarray(np.stack(sources, axis=0), dtype=np.float32)
    candidate_arr = np.ascontiguousarray(np.stack(candidates, axis=0), dtype=np.float32)
    target_arr = np.ascontiguousarray(np.stack(targets, axis=0), dtype=np.float32)
    mask_arr = np.ascontiguousarray(np.stack(masks, axis=0), dtype=np.float32)
    input_arr = np.ascontiguousarray(
        np.concatenate([source_arr, candidate_arr, mask_arr], axis=1), dtype=np.float32
    )
    edit_arr = np.asarray(edits, dtype=np.float32)
    moved_arr = np.asarray(moved, dtype=bool)
    batch = {
        "source": torch_module.from_numpy(source_arr).to(device),
        "candidate": torch_module.from_numpy(candidate_arr).to(device),
        "target": torch_module.from_numpy(target_arr).to(device),
        "mask": torch_module.from_numpy(mask_arr).to(device),
        "edit": torch_module.from_numpy(edit_arr).to(device),
        "inputs": torch_module.from_numpy(input_arr).to(device),
    }
    for name, tensor in batch.items():
        device_mod.assert_tensor_on_device(
            torch_module, tensor, device, f"批次张量 {name}"
        )
    batch["moved"] = torch_module.tensor(moved_arr.tolist(), dtype=torch_module.bool, device=device)
    device_mod.assert_tensor_on_device(
        torch_module, batch["moved"], device, "批次张量 moved"
    )
    return batch


def _assert_finite(torch_module: Any, tensor: Any, what: str) -> None:
    if not bool(torch_module.isfinite(tensor).all().item()):
        raise GazeTrainError(f"{what} 出现非有限值，拒绝继续")


def _select_dry_run_samples(
    pairs_path: str | Path, config: dict[str, Any]
) -> tuple[dict[str, Any], list[Any]]:
    dataset = load_manifest(pairs_path, splits=["train", "val"])
    samples, _ = build_dataset_samples(
        dataset, config, splits={"train", "val"}
    )
    usable = [
        sample
        for sample in samples
        if sample.usable_for_network()
        and sample.source_roi is not None
        and sample.candidate_roi is not None
        and sample.target_roi is not None
        and sample.mask is not None
        and sample.region is not None
    ]
    positives = [sample for sample in usable if sample.edit == 1 and sample.moved]
    negatives = [sample for sample in usable if sample.edit == 0]
    if not positives or not negatives:
        raise GazeTrainError(
            "dry-run 需要至少一个可用正例眼（几何已移动）和一个可用负例眼；"
            f"当前正例={len(positives)}，负例={len(negatives)}"
        )
    batch_size = int(config["train"]["batch_size"])
    per_class = min(batch_size // 2, len(positives), len(negatives))
    if per_class < 1:
        raise GazeTrainError("dry-run 的 batch_size 至少为 2 且需同时包含正负样本")
    selected = positives[:per_class] + negatives[:per_class]
    return dataset, selected


def _check_parameters_unchanged(
    torch_module: Any, model: Any, snapshot: list[tuple[str, Any]]
) -> None:
    current = {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
    }
    current_buffers = {
        name: buffer.detach().cpu() for name, buffer in model.named_buffers()
    }
    if len(current) + len(current_buffers) != len(snapshot):
        raise GazeTrainError("dry-run 前后参数/缓冲数量变化")
    missing = [name for name, _ in snapshot if name not in current and name not in current_buffers]
    if missing:
        raise GazeTrainError(f"dry-run 后缺少参数/缓冲: {', '.join(missing)}")
    for name, before in snapshot:
        after = current[name] if name in current else current_buffers[name]
        if not bool(torch_module.equal(before, after)):
            raise GazeTrainError(f"dry-run 检测到参数/缓冲被修改: {name}")


def run_dry_run(
    pairs_path: str | Path,
    config: dict[str, Any],
    device_spec: str,
    *,
    torch_module: Any | None = None,
) -> dict[str, Any]:
    """XPU no-update preflight: eval+inference_mode forward on one valid batch."""
    torch_mod = torch_module if torch_module is not None else device_mod.load_torch()
    selection = device_mod.check_xpu(torch_mod, device_spec)
    dataset, selected = _select_dry_run_samples(pairs_path, config)
    from . import network as network_mod

    model = network_mod.build_model(config)
    try:
        model.to(selection.device)
        model.eval()
        device_mod.assert_model_on_device(torch_mod, model, selection.device, "dry-run 模型")
        snapshot = [
            (name, parameter.detach().cpu().clone())
            for name, parameter in model.named_parameters()
        ] + [
            (name, buffer.detach().cpu().clone())
            for name, buffer in model.named_buffers()
        ]
        batch = collate_samples(selected, config, torch_mod, selection.device)
    except GazeTrainError:
        raise
    except Exception as exc:  # noqa: BLE001 - never fall back to CPU
        raise device_mod.DeviceError(
            device_mod.xpu_failure_message("dry-run 模型迁移/批次搬运", exc)
        ) from exc
    threshold = float(config["model"]["gate_threshold"])
    scale = float(config["model"]["residual_scale"])
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with torch_mod.inference_mode():
                outputs = model(batch["inputs"])
                logit = outputs["logit"]
                residual = outputs["residual"]
                if logit.ndim != 1 or logit.shape[0] != len(selected):
                    raise GazeTrainError("每只眼必须输出一个编辑 logit")
                expected_residual = (
                    len(selected),
                    3,
                    batch["inputs"].shape[2],
                    batch["inputs"].shape[3],
                )
                if tuple(residual.shape) != expected_residual:
                    raise GazeTrainError(
                        f"残差输出形状应为 {expected_residual}，实际 {tuple(residual.shape)}"
                    )
                device_mod.assert_tensor_on_device(torch_mod, logit, selection.device, "dry-run logit")
                device_mod.assert_tensor_on_device(torch_mod, residual, selection.device, "dry-run 残差")
                _assert_finite(torch_mod, logit, "dry-run gate logit")
                _assert_finite(torch_mod, residual, "dry-run 残差")
                loss, terms = network_mod.compute_loss(outputs, batch, config)
                device_mod.assert_tensor_on_device(torch_mod, loss, selection.device, "dry-run 损失")
                _assert_finite(torch_mod, loss, "dry-run 损失")
                composed = network_mod.compose_candidate(batch["candidate"], residual, scale)
                hard_output, pass_flags = network_mod.hard_composite(
                    batch["source"],
                    composed,
                    batch["mask"],
                    logit,
                    batch["moved"],
                    threshold,
                )
                device_mod.assert_tensor_on_device(torch_mod, hard_output, selection.device, "dry-run 硬门控输出")
                device_mod.assert_tensor_on_device(torch_mod, pass_flags, selection.device, "dry-run 门控决策")
                _assert_finite(torch_mod, hard_output, "dry-run 硬门控输出")
                pass_list = [bool(value) for value in pass_flags.detach().cpu().tolist()]
                for index, passed in enumerate(pass_list):
                    if not passed and not bool(
                        torch_mod.equal(hard_output[index], batch["source"][index])
                    ):
                        raise GazeTrainError("硬拒修分支未逐像素返回原图 S")
                composed_cpu = composed.detach().cpu().numpy()
        device_mod.check_operator_fallback_warnings("dry-run 前向", caught)
    except GazeTrainError:
        raise
    except Exception as exc:  # noqa: BLE001 - never retry on CPU
        raise device_mod.DeviceError(
            device_mod.xpu_failure_message("dry-run 的 XPU 前向", exc)
        ) from exc
    _check_parameters_unchanged(torch_mod, model, snapshot)
    entry_by_pair = {
        entry["record"]["pair_id"]: entry for entry in dataset["records"]
    }
    source_cache: dict[str, np.ndarray] = {}
    output_cache: dict[str, np.ndarray] = {}
    used_regions: dict[str, list[Any]] = {}
    roi_cfg = config["roi"]
    for index, sample in enumerate(selected):
        if not pass_list[index]:
            continue
        pair_id = sample.pair_id
        if pair_id not in source_cache:
            source_rgb = load_rgb(
                entry_by_pair[pair_id]["source_path"], f"{pair_id} 原图"
            )
            source_cache[pair_id] = source_rgb
            output_cache[pair_id] = source_rgb.copy()
            used_regions[pair_id] = []
        candidate_roi = np.transpose(composed_cpu[index], (1, 2, 0)).astype(np.float32)
        output_cache[pair_id] = paste_roi(
            output_cache[pair_id],
            candidate_roi,
            sample.region,
            width=int(roi_cfg["width"]),
            height=int(roi_cfg["height"]),
            context=float(roi_cfg["context"]),
            edge_fade=float(roi_cfg["edge_fade"]),
        )
        used_regions[pair_id].append(sample.region)
    outside_pixels = 0
    for pair_id, output_rgb in output_cache.items():
        outside_pixels += evaluate_mod.count_changed_outside_mask(
            source_cache[pair_id],
            output_rgb,
            used_regions[pair_id],
            edge_fade=float(roi_cfg["edge_fade"]),
        )
    if outside_pixels != 0:
        raise GazeTrainError(f"dry-run 在编辑掩膜外检测到 {outside_pixels} 个变化像素")
    return {
        "mode": "dry-run",
        "updates": 0,
        "optimizer_created": False,
        "run_dir_created": False,
        "device": selection.spec,
        "device_index": selection.index,
        "device_name": selection.name,
        "torch_version": selection.torch_version,
        "xpu_build": selection.xpu_build,
        "batch_size": len(selected),
        "input_shape": list(batch["inputs"].shape),
        "residual_shape": list(residual.shape),
        "logit_shape": list(logit.shape),
        "logits_finite": True,
        "loss": float(loss.detach().cpu().item()),
        "loss_terms": {
            key: float(value.detach().cpu().item()) for key, value in terms.items()
        },
        "loss_finite": True,
        "all_tensors_on_device": True,
        "parameters_unchanged": True,
        "hard_gate_refusal_unchanged": True,
        "refused_eyes": int(sum(1 for passed in pass_list if not passed)),
        "accepted_eyes": int(sum(1 for passed in pass_list if passed)),
        "outside_mask_changed_pixels": outside_pixels,
    }


def _build_validation_cache(
    dataset: dict[str, Any], config: dict[str, Any]
) -> list[dict[str, Any]]:
    from .regions import BuiltinBackend
    from eye_contact.contracts import CorrectionRequest, Frame

    baseline = config["baseline"]
    backend = BuiltinBackend(
        options={
            "min_confidence": float(baseline["min_confidence"]),
            "max_shift_ratio": float(baseline["max_shift_ratio"]),
        }
    )
    request = CorrectionRequest(strength=float(baseline["strength"]))
    backend.load()
    entries: list[dict[str, Any]] = []
    try:
        for entry in dataset["records"]:
            record = entry["record"]
            if record["split"] != "val":
                continue
            source_rgb = load_rgb(entry["source_path"], f"{record['pair_id']} 原图")
            target_rgb = load_rgb(entry["target_path"], f"{record['pair_id']} 目标")
            geometry_result = backend.process(Frame(source_rgb), request)
            geometry_rgb = geometry_result.frame.rgb
            if geometry_rgb.shape != source_rgb.shape:
                raise GazeTrainError("几何候选返回了不同尺寸的图像")
            samples = build_eye_samples(
                record, source_rgb, target_rgb, config, backend=backend
            )
            entries.append(
                {
                    "record": record,
                    "source_rgb": source_rgb,
                    "target_rgb": target_rgb,
                    "geometry_rgb": geometry_rgb,
                    "samples": samples,
                }
            )
    finally:
        backend.close()
    return entries


def _run_validation(
    *,
    torch_module: Any,
    model: Any,
    network_module: Any,
    config: dict[str, Any],
    device: Any,
    selection: Any,
    val_entries: list[dict[str, Any]],
    threshold: float,
) -> dict[str, float]:
    model.eval()
    roi_cfg = config["roi"]
    edge_fade = float(roi_cfg["edge_fade"])
    positive_maes: list[float] = []
    negative_total = 0
    negative_changed = 0
    with torch_module.inference_mode():
        for entry in val_entries:
            record = entry["record"]
            source_rgb = entry["source_rgb"]
            target_rgb = entry["target_rgb"]
            samples = entry["samples"]
            if record.get("eye_boxes") is None:
                continue
            pass_flags, deltas = evaluate_mod.model_outputs_for_pair(
                torch_module=torch_module,
                model=model,
                model_config=config,
                network_module=network_module,
                device=device,
                samples=samples,
                threshold=threshold,
            )
            valid_samples = [
                sample
                for sample in samples
                if sample.valid and sample.region is not None
            ]
            model_rgb = source_rgb.copy()
            for sample, passed, delta_roi in zip(
                valid_samples, pass_flags, deltas
            ):
                if not passed:
                    continue
                if delta_roi is None:
                    raise GazeTrainError("验证推理通过门控但缺少残差增量 ROI")
                model_rgb = paste_roi_residual(
                    model_rgb,
                    entry["geometry_rgb"],
                    delta_roi,
                    sample.region,
                    width=int(roi_cfg["width"]),
                    height=int(roi_cfg["height"]),
                    context=float(roi_cfg["context"]),
                    edge_fade=edge_fade,
                )
            valid_regions = [sample.region for sample in valid_samples]
            outside = evaluate_mod.count_changed_outside_mask(
                source_rgb, model_rgb, valid_regions, edge_fade=edge_fade
            )
            if outside != 0:
                raise GazeTrainError(
                    f"验证推理在编辑掩膜外产生 {outside} 个变化像素"
                )
            if int(record["edit"]) == 1:
                boxes = record.get("eye_boxes")
                if not isinstance(boxes, list):
                    continue
                for box in boxes:
                    region = reference_region_from_box(box)
                    mask = (
                        full_ellipse_mask(region, source_rgb.shape[:2], hard=True)
                        > 0.0
                    )
                    if not mask.any():
                        raise GazeTrainError("验证集参考眼框没有有效像素")
                    positive_maes.append(
                        evaluate_mod.masked_rgb_mae(model_rgb, target_rgb, mask)
                    )
            else:
                negative_total += 1
                if not np.array_equal(model_rgb, source_rgb):
                    negative_changed += 1
    if not positive_maes or negative_total == 0:
        raise GazeTrainError(
            "验证集缺少带独立眼框标注的正例或负例，无法按 MAE+误改率选优"
        )
    return {
        "positive_mae": float(np.mean(positive_maes)),
        "negative_misedit_rate": float(negative_changed / negative_total),
    }


def _checkpoint_state(
    *,
    torch_module: Any,
    model: Any,
    optimizer: Any,
    config: dict[str, Any],
    manifest_digest: str,
    run_id: str,
    epoch: int,
    selection: SelectionState,
    sampler_rng: np.random.Generator,
) -> dict[str, Any]:
    return {
        "checkpoint_schema": CHECKPOINT_SCHEMA,
        "model_version": MODEL_VERSION,
        "preprocess_version": PREPROCESS_VERSION,
        "network_config": network_config_from_config(config),
        "data_digest": manifest_digest,
        "seed": int(config["seed"]),
        "run_id": run_id,
        "epoch": int(epoch),
        "best_epoch": int(selection.best_epoch),
        "best_score": float(selection.best_score),
        "best_metrics": {
            key: float(value) for key, value in selection.best_metrics.items()
        },
        "early_stop_count": int(selection.early_stop_count),
        "model_state": copy_state_to_cpu(torch_module, model.state_dict()),
        "optimizer_state": copy_state_to_cpu(torch_module, optimizer.state_dict()),
        "torch_rng_state": torch_module.get_rng_state().detach().cpu().clone(),
        "sampler_rng_state": json.dumps(
            sampler_rng.bit_generator.state, sort_keys=True
        ),
    }


def run_train(
    pairs_path: str | Path,
    run_id: str,
    config: dict[str, Any],
    device_spec: str,
    *,
    resume: str | Path | None = None,
    confirm_train: bool = False,
    torch_module: Any | None = None,
) -> dict[str, Any]:
    """Explicit confirmed training loop (only reachable via ``train --confirm-train``)."""
    if confirm_train is not True:
        raise GazeTrainError(
            "run_train 需要显式 confirm_train=True（只能由 train --confirm-train 到达）；"
            "未初始化设备、数据或运行目录"
        )
    created_run_dir = {"value": False}
    try:
        return _run_train_confirmed(
            pairs_path,
            run_id,
            config,
            device_spec,
            resume=resume,
            torch_module=torch_module,
            created_run_dir=created_run_dir,
        )
    except BaseException:
        if created_run_dir["value"]:
            try:
                run_dir = run_dir_for(run_id)
            except GazeTrainError:
                run_dir = None
            if run_dir is not None and run_dir.is_dir():
                has_checkpoint = (run_dir / "last.pt").exists() or (
                    run_dir / "best.pt"
                ).exists()
                if not has_checkpoint:
                    shutil.rmtree(run_dir, ignore_errors=True)
        raise


def _run_train_confirmed(
    pairs_path: str | Path,
    run_id: str,
    config: dict[str, Any],
    device_spec: str,
    *,
    resume: str | Path | None = None,
    torch_module: Any | None = None,
    created_run_dir: dict[str, bool],
) -> dict[str, Any]:
    torch_mod = torch_module if torch_module is not None else device_mod.load_torch()
    selection = device_mod.check_xpu(torch_mod, device_spec)
    run_dir = run_dir_for(run_id)
    resume_state: dict[str, Any] | None = None
    if resume is not None:
        if not run_dir.is_dir():
            raise GazeTrainError(f"恢复失败：运行目录不存在 {run_id}")
        resume_path = Path(resume)
        if not resume_path.is_file():
            raise GazeTrainError(f"指定的 --resume 检查点不存在: {resume}")
        resolved_resume = resume_path.resolve()
        if resolved_resume.parent != run_dir or resolved_resume.suffix != ".pt":
            raise GazeTrainError(
                "--resume 仅信任当前运行目录 local/gaze/runs/<run_id>/ 下的 .pt 文件"
            )
        resume_state = load_checkpoint_file(torch_mod, resolved_resume)
    elif run_dir.exists():
        raise GazeTrainError(
            f"运行目录已存在，拒绝覆盖: local/gaze/runs/{run_id}"
        )

    dataset = load_manifest(pairs_path, splits=["train", "val"])
    manifest_digest = dataset["manifest_digest"]
    train_samples, stats_train = build_dataset_samples(
        dataset, config, splits={"train"}
    )
    train_usable = [sample for sample in train_samples if sample.usable_for_network()]
    train_pos = [sample for sample in train_usable if sample.edit == 1 and sample.moved]
    train_neg = [sample for sample in train_usable if sample.edit == 0]
    if not train_pos:
        raise GazeTrainError(
            "训练集没有可用正例眼（需几何已移动且定位有效）；"
            f"可学习计数={sum(entry['learnable'] for entry in stats_train['train'].values())}"
        )
    if not train_neg:
        raise GazeTrainError(
            "训练集没有可用负例眼（需定位有效）；"
            f"拒修计数={sum(entry['reject'] for entry in stats_train['train'].values())}"
        )
    val_cache = _build_validation_cache(dataset, config)
    val_selection_entries = [
        entry for entry in val_cache if entry["record"].get("eye_boxes") is not None
    ]
    val_pos_count = sum(
        1 for entry in val_selection_entries if int(entry["record"]["edit"]) == 1
    )
    val_neg_count = sum(
        1 for entry in val_selection_entries if int(entry["record"]["edit"]) == 0
    )
    if val_pos_count == 0 or val_neg_count == 0:
        raise GazeTrainError(
            "验证集缺少带独立眼框标注的正例或负例，无法选优（"
            f"正例={val_pos_count}，负例={val_neg_count}）"
        )
    all_val_samples = [
        sample for entry in val_cache for sample in entry["samples"]
    ]
    from .regions import summarize_samples

    stats_val = summarize_samples(all_val_samples)

    expected = checkpoint_expected(
        config, run_id=run_id, manifest_digest=manifest_digest
    )
    if resume_state is not None:
        check_checkpoint_compatibility(resume_state, expected, require_epoch=True)
        max_epochs = int(config["train"]["max_epochs"])
        start_epoch = resume_next_epoch(int(resume_state["epoch"]), max_epochs)
        if int(resume_state["best_epoch"]) > int(resume_state["epoch"]):
            raise GazeTrainError("检查点 best_epoch 大于已完成轮次，拒绝恢复")
    else:
        start_epoch = 1

    from . import network as network_mod

    seed = int(config["seed"])
    torch_mod.manual_seed(seed)
    xpu_module = getattr(torch_mod, "xpu", None)
    if xpu_module is not None and hasattr(xpu_module, "manual_seed_all"):
        xpu_module.manual_seed_all(seed)
    train_cfg = config["train"]
    model = network_mod.build_model(config)
    if resume_state is not None:
        try:
            model.load_state_dict(resume_state["model_state"], strict=True)
        except Exception as exc:  # noqa: BLE001 - surface strict mismatch
            raise GazeTrainError(f"检查点模型权重与网络不匹配: {exc}") from exc
    try:
        model.to(selection.device)
        device_mod.assert_model_on_device(torch_mod, model, selection.device, "训练模型")
        for name, parameter in model.named_parameters():
            _assert_finite(torch_mod, parameter, f"初始模型参数 {name}")
        optimizer = torch_mod.optim.AdamW(
            model.parameters(),
            lr=float(train_cfg["learning_rate"]),
            weight_decay=float(train_cfg["weight_decay"]),
            foreach=bool(train_cfg["adam_foreach"]),
            fused=bool(train_cfg["adam_fused"]),
        )
    except GazeTrainError:
        raise
    except Exception as exc:  # noqa: BLE001 - never fall back to CPU
        raise device_mod.DeviceError(
            device_mod.xpu_failure_message("训练模型迁移/优化器创建", exc)
        ) from exc
    sampler_rng = np.random.default_rng(seed)
    if resume_state is not None:
        try:
            moved_optimizer = copy_state_to_device(
                torch_mod, resume_state["optimizer_state"], selection.device
            )
        except GazeTrainError:
            raise
        except Exception as exc:  # noqa: BLE001 - never fall back to CPU
            raise device_mod.DeviceError(
                device_mod.xpu_failure_message("恢复优化器状态搬运", exc)
            ) from exc
        try:
            optimizer.load_state_dict(moved_optimizer)
        except Exception as exc:  # noqa: BLE001 - surface optimizer mismatch
            raise GazeTrainError(f"检查点优化器状态不兼容: {exc}") from exc
        try:
            device_mod.assert_optimizer_on_device(
                torch_mod, optimizer, selection.device, require_state=True
            )
            for state_entry in optimizer.state.values():
                for key, value in state_entry.items():
                    if torch_mod.is_tensor(value):
                        _assert_finite(torch_mod, value, f"恢复优化器状态 {key}")
        except GazeTrainError:
            raise
        except Exception as exc:  # noqa: BLE001 - never fall back to CPU
            raise device_mod.DeviceError(
                device_mod.xpu_failure_message("恢复优化器状态设备检查", exc)
            ) from exc
        try:
            torch_mod.set_rng_state(
                resume_state["torch_rng_state"].detach().cpu()
            )
            sampler_rng.bit_generator.state = json.loads(
                resume_state["sampler_rng_state"]
            )
        except Exception as exc:  # noqa: BLE001 - surface RNG state mismatch
            raise GazeTrainError(f"检查点随机状态无法恢复: {exc}") from exc
        selection_state = SelectionState(
            best_epoch=int(resume_state["best_epoch"]),
            best_score=float(resume_state["best_score"]),
            best_metrics=dict(resume_state["best_metrics"]),
            early_stop_count=int(resume_state["early_stop_count"]),
        )
    else:
        selection_state = SelectionState()

    if resume_state is None:
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            raise GazeTrainError(f"无法创建运行目录: {exc}") from exc
        created_run_dir["value"] = True
        environment = {
            "run_id": run_id,
            "python": platform.python_version(),
            "torch_version": selection.torch_version,
            "xpu_build": selection.xpu_build,
            "device": selection.spec,
            "device_index": selection.index,
            "device_name": selection.name,
            "device_count": selection.device_count,
            "model_version": MODEL_VERSION,
            "preprocess_version": PREPROCESS_VERSION,
            "seed": seed,
            "manifest_digest": manifest_digest,
            "candidate_stats": {"train": stats_train["train"], "val": stats_val["val"]},
            "validation_annotated_pairs": len(val_selection_entries),
            "validation_total_pairs": len(val_cache),
        }
        try:
            (run_dir / "config.json").write_text(
                json.dumps(config, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
            (run_dir / "run.json").write_text(
                json.dumps(environment, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
            (run_dir / "metrics.jsonl").write_text("", encoding="utf-8")
        except OSError as exc:
            raise GazeTrainError(f"无法写入运行目录文件: {exc}") from exc
    metrics_path = run_dir / "metrics.jsonl"
    try:
        if not metrics_path.exists():
            metrics_path.write_text("", encoding="utf-8")
    except OSError as exc:
        raise GazeTrainError(f"无法准备指标文件: {exc}") from exc

    train_pool = train_pos + train_neg
    pos_indices = list(range(len(train_pos)))
    neg_indices = list(range(len(train_pos), len(train_pool)))
    batch_size = int(train_cfg["batch_size"])
    patience = int(train_cfg["early_stop_patience"])
    max_epochs = int(train_cfg["max_epochs"])
    threshold = float(config["model"]["gate_threshold"])
    last_epoch = start_epoch - 1
    early_stopped = False
    with metrics_path.open("a", encoding="utf-8") as metrics_handle:
        for epoch in range(start_epoch, max_epochs + 1):
            model.train()
            batches = make_balanced_batches(
                pos_indices, neg_indices, batch_size, sampler_rng
            )
            augment_rng = np.random.default_rng(
                np.random.SeedSequence([seed, epoch])
            )
            epoch_loss = 0.0
            term_sums: dict[str, float] = {}
            for batch_indices in batches:
                batch_samples = [train_pool[index] for index in batch_indices]
                try:
                    batch = collate_samples(
                        batch_samples,
                        config,
                        torch_mod,
                        selection.device,
                        augment_rng=augment_rng,
                    )
                except GazeTrainError:
                    raise
                except Exception as exc:  # noqa: BLE001 - never fall back to CPU
                    raise device_mod.DeviceError(
                        device_mod.xpu_failure_message("训练批次张量搬运", exc)
                    ) from exc
                try:
                    optimizer.zero_grad(set_to_none=True)
                except GazeTrainError:
                    raise
                except Exception as exc:  # noqa: BLE001 - never fall back to CPU
                    raise device_mod.DeviceError(
                        device_mod.xpu_failure_message("优化器清梯度", exc)
                    ) from exc
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        outputs = model(batch["inputs"])
                        logit = outputs["logit"]
                        residual = outputs["residual"]
                        if logit.ndim != 1 or logit.shape[0] != len(batch_samples):
                            raise GazeTrainError("每只眼必须输出一个编辑 logit")
                        if tuple(residual.shape) != (
                            len(batch_samples),
                            3,
                            batch["inputs"].shape[2],
                            batch["inputs"].shape[3],
                        ):
                            raise GazeTrainError("模型残差输出形状不符合 N×3×H×W")
                        device_mod.assert_tensor_on_device(
                            torch_mod, logit, selection.device, "训练 gate logit"
                        )
                        device_mod.assert_tensor_on_device(
                            torch_mod, residual, selection.device, "训练残差输出"
                        )
                        _assert_finite(torch_mod, logit, "训练 gate logit")
                        _assert_finite(torch_mod, residual, "训练残差输出")
                        loss, terms = network_mod.compute_loss(
                            outputs, batch, config
                        )
                        device_mod.assert_tensor_on_device(
                            torch_mod, loss, selection.device, "训练损失"
                        )
                        _assert_finite(torch_mod, loss, "训练损失")
                        loss.backward()
                    device_mod.check_operator_fallback_warnings("训练前向/反向", caught)
                except GazeTrainError:
                    raise
                except Exception as exc:  # noqa: BLE001 - never fall back to CPU
                    raise device_mod.DeviceError(
                        device_mod.xpu_failure_message("训练前向/反向", exc)
                    ) from exc
                grad_count = 0
                for name, parameter in model.named_parameters():
                    if parameter.grad is None:
                        continue
                    device_mod.assert_tensor_on_device(
                        torch_mod, parameter.grad, selection.device, f"梯度 {name}"
                    )
                    _assert_finite(torch_mod, parameter.grad, f"梯度 {name}")
                    grad_count += 1
                if grad_count == 0:
                    raise GazeTrainError("没有非空梯度，拒绝更新")
                device_mod.assert_model_on_device(
                    torch_mod, model, selection.device, "更新前模型"
                )
                try:
                    with warnings.catch_warnings(record=True) as opt_caught:
                        warnings.simplefilter("always")
                        optimizer.step()
                    device_mod.check_operator_fallback_warnings("优化器更新", opt_caught)
                except GazeTrainError:
                    raise
                except Exception as exc:  # noqa: BLE001 - never fall back to CPU
                    raise device_mod.DeviceError(
                        device_mod.xpu_failure_message("优化器更新", exc)
                    ) from exc
                device_mod.assert_model_on_device(
                    torch_mod, model, selection.device, "更新后模型"
                )
                for name, parameter in model.named_parameters():
                    _assert_finite(torch_mod, parameter, f"更新后参数 {name}")
                device_mod.assert_optimizer_on_device(
                    torch_mod, optimizer, selection.device, require_state=True
                )
                for state_entry in optimizer.state.values():
                    for key, value in state_entry.items():
                        if torch_mod.is_tensor(value):
                            _assert_finite(torch_mod, value, f"优化器状态 {key}")
                loss_value = float(loss.detach().cpu().item())
                epoch_loss += loss_value
                for key, value in terms.items():
                    term_sums[key] = term_sums.get(key, 0.0) + float(
                        value.detach().cpu().item()
                    )
            n_batches = max(1, len(batches))
            val_metrics = _run_validation(
                torch_module=torch_mod,
                model=model,
                network_module=network_mod,
                config=config,
                device=selection.device,
                selection=selection,
                val_entries=val_selection_entries,
                threshold=threshold,
            )
            update = selection_state.update(
                epoch,
                val_metrics["positive_mae"],
                val_metrics["negative_misedit_rate"],
                patience,
            )
            try:
                state_payload = _checkpoint_state(
                    torch_module=torch_mod,
                    model=model,
                    optimizer=optimizer,
                    config=config,
                    manifest_digest=manifest_digest,
                    run_id=run_id,
                    epoch=epoch,
                    selection=selection_state,
                    sampler_rng=sampler_rng,
                )
            except GazeTrainError:
                raise
            except Exception as exc:  # noqa: BLE001 - never fall back to CPU
                raise device_mod.DeviceError(
                    device_mod.xpu_failure_message("检查点状态收集", exc)
                ) from exc
            save_checkpoint_atomic(torch_mod, state_payload, run_dir / "last.pt")
            if update["improved"]:
                save_checkpoint_atomic(torch_mod, state_payload, run_dir / "best.pt")
            metrics_record = {
                "epoch": epoch,
                "train_loss": epoch_loss / n_batches,
                "train_loss_terms": {
                    key: value / n_batches for key, value in term_sums.items()
                },
                "val_positive_mae": val_metrics["positive_mae"],
                "val_negative_misedit_rate": val_metrics["negative_misedit_rate"],
                "val_score": update["score"],
                "best_epoch": selection_state.best_epoch,
                "best_score": selection_state.best_score,
                "early_stop_count": selection_state.early_stop_count,
                "improved": bool(update["improved"]),
                "should_stop": bool(update["should_stop"]),
            }
            try:
                metrics_handle.write(
                    json.dumps(metrics_record, ensure_ascii=False, sort_keys=True) + "\n"
                )
                metrics_handle.flush()
            except OSError as exc:
                raise GazeTrainError(f"写入训练指标失败: {exc}") from exc
            last_epoch = epoch
            if update["should_stop"]:
                early_stopped = True
                break
    return {
        "run_id": run_id,
        "model_version": MODEL_VERSION,
        "preprocess_version": PREPROCESS_VERSION,
        "manifest_digest": manifest_digest,
        "device": selection.spec,
        "device_name": selection.name,
        "start_epoch": start_epoch,
        "last_epoch": last_epoch,
        "best_epoch": selection_state.best_epoch,
        "best_score": selection_state.best_score,
        "best_metrics": selection_state.best_metrics,
        "early_stopped": early_stopped,
        "checkpoints": {
            "last": "last.pt",
            "best": "best.pt" if selection_state.best_epoch > 0 else None,
        },
    }
