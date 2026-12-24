"""Offline evaluation of original, geometric candidate and gated-repair outputs.

Pure NumPy helpers (metrics and report aggregation) are importable without
torch; the CLI inference path imports torch/network lazily after device checks.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from . import (
    EVAL_SCHEMA,
    GazeTrainError,
    KINDS,
    MODEL_VERSION,
    PREPROCESS_VERSION,
    REPO_ROOT,
)
from .pairs import load_manifest, load_rgb, pixel_digest
from .regions import (
    ROI_CONTEXT,
    ROI_EDGE_FADE,
    ROI_SIZE,
    Region,
    build_eye_samples,
    full_ellipse_mask,
    paste_roi_residual,
    reference_region_from_box,
    sample_input,
)

_SRC = REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from eye_contact.backends.builtin import BuiltinBackend  # noqa: E402
from eye_contact.contracts import CorrectionRequest, Frame  # noqa: E402
from eye_contact.geometry import estimate_iris  # noqa: E402


def masked_rgb_mae(
    output_rgb: np.ndarray, target_rgb: np.ndarray, mask: np.ndarray
) -> float:
    """[0,1] RGB MAE inside a boolean mask (all pixels, both eyes if union)."""
    if output_rgb.shape != target_rgb.shape:
        raise GazeTrainError("masked_rgb_mae 需要同尺寸图像")
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2 or binary.shape != output_rgb.shape[:2]:
        raise GazeTrainError("mask 形状必须为 HxW")
    if not binary.any():
        raise GazeTrainError("空参考眼区：无法计算 MAE")
    diff = np.abs(
        output_rgb.astype(np.float32) / 255.0 - target_rgb.astype(np.float32) / 255.0
    )
    return float(diff[binary].mean())


def allowed_edit_mask(
    regions: list[Region], image_shape: tuple[int, int], *, edge_fade: float = ROI_EDGE_FADE
) -> np.ndarray:
    """Union of full-resolution edit ellipses (hard interior) for all valid eyes."""
    height, width = image_shape[:2]
    allowed = np.zeros((height, width), dtype=bool)
    for region in regions:
        if region.in_bounds(width, height):
            allowed |= full_ellipse_mask(region, (height, width), hard=True) > 0.0
    return allowed


def count_changed_outside_mask(
    source_rgb: np.ndarray,
    output_rgb: np.ndarray,
    regions: list[Region],
    *,
    edge_fade: float = ROI_EDGE_FADE,
) -> int:
    """Count pixels changed outside every valid edit ellipse (must be 0)."""
    if source_rgb.shape != output_rgb.shape:
        raise GazeTrainError("比较输出时尺寸不一致")
    if not regions:
        allowed = np.zeros(source_rgb.shape[:2], dtype=bool)
    else:
        allowed = allowed_edit_mask(regions, source_rgb.shape[:2], edge_fade=edge_fade)
    changed = np.any(source_rgb != output_rgb, axis=2)
    return int(np.count_nonzero(changed & ~allowed))


def normalized_center_error(
    rgb: np.ndarray, region: Region, target_xy: list[float] | tuple[float, float]
) -> float | None:
    """Blind iris-centre distance to annotated target divided by reference eye width."""
    estimate, _, _ = estimate_iris(
        rgb,
        center=region.center,
        semi_axes=region.semi_axes,
        min_confidence=0.35,
    )
    if estimate is None:
        return None
    eye_width = 2.0 * float(region.semi_axes[0])
    if eye_width <= 0.0:
        return None
    distance = math.hypot(
        float(estimate.center[0]) - float(target_xy[0]),
        float(estimate.center[1]) - float(target_xy[1]),
    )
    return float(distance / eye_width)


def _finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _section_macro_mae(
    pair_results: list[dict[str, Any]], output_key: str
) -> float | None:
    by_subject: dict[str, list[float]] = {}
    for result in pair_results:
        if int(result["edit"]) != 1:
            continue
        positive = result.get("positive") or {}
        if not positive.get("annotated"):
            continue
        subject = str(result["subject_id"])
        for eye in positive.get("reference_eyes", []):
            value = _finite_or_none(eye["mae"][output_key])
            if value is not None:
                by_subject.setdefault(subject, []).append(value)
    if not by_subject:
        return None
    subject_means = [float(np.mean(values)) for values in by_subject.values()]
    return float(np.mean(subject_means))


def _section_center_error(
    pair_results: list[dict[str, Any]], output_key: str
) -> tuple[float | None, int, int]:
    by_subject: dict[str, list[float]] = {}
    measured = 0
    annotated = 0
    for result in pair_results:
        if int(result["edit"]) != 1:
            continue
        positive = result.get("positive") or {}
        if not positive.get("annotated"):
            continue
        subject = str(result["subject_id"])
        for eye in positive.get("reference_eyes", []):
            if not eye.get("has_center_target"):
                continue
            annotated += 1
            value = _finite_or_none(eye.get("center_error", {}).get(output_key))
            if value is not None:
                measured += 1
                by_subject.setdefault(subject, []).append(value)
    if not by_subject:
        return None, measured, annotated
    subject_means = [float(np.mean(values)) for values in by_subject.values()]
    return float(statistics.median(subject_means)), measured, annotated


def summarize_pair_results(pair_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-pair evaluation records into subject-macro group metrics."""
    pairs = len(pair_results)
    subjects = sorted({str(item["subject_id"]) for item in pair_results})
    positive_results = [item for item in pair_results if int(item["edit"]) == 1]
    negative_results = [item for item in pair_results if int(item["edit"]) == 0]
    reasons: list[str] = []
    if pairs == 0:
        reasons.append("empty_group")

    positive_pairs = len(positive_results)
    annotated_pairs = sum(
        1
        for item in positive_results
        if (item.get("positive") or {}).get("annotated")
    )
    reference_eyes = positive_pairs * 2
    covered_pairs = sum(
        1 for item in positive_results if (item.get("positive") or {}).get("candidate_covered")
    )
    covered_eyes = sum(
        int((item.get("positive") or {}).get("candidate_covered_eyes", 0))
        for item in positive_results
    )
    refused_eyes = sum(
        int((item.get("positive") or {}).get("model_refused_candidate_eyes", 0))
        for item in positive_results
    )
    edited_once = sum(
        1
        for item in positive_results
        if int((item.get("positive") or {}).get("model_edited_eyes", 0)) == 1
    )
    positive_reasons: list[str] = []
    if positive_pairs == 0:
        positive_reasons.append("no_positive_pairs")
    if positive_pairs > 0 and annotated_pairs < positive_pairs:
        positive_reasons.append("missing_annotations")
    maes = {
        key: _section_macro_mae(positive_results, key)
        for key in ("original", "geometry", "model")
    }
    positive_evaluable = (
        positive_pairs > 0
        and annotated_pairs == positive_pairs
        and all(value is not None for value in maes.values())
    )
    if positive_pairs > 0 and annotated_pairs == positive_pairs and not positive_evaluable:
        positive_reasons.append("missing_metrics")
    center_medians: dict[str, float | None] = {}
    center_coverage: dict[str, float | None] = {}
    for key in ("original", "geometry", "model"):
        median_value, measured, annotated = _section_center_error(positive_results, key)
        center_medians[key] = median_value
        center_coverage[key] = (measured / annotated) if annotated > 0 else None
    positive = {
        "evaluable": bool(positive_evaluable),
        "reasons": positive_reasons,
        "pairs": positive_pairs,
        "annotated_pairs": annotated_pairs,
        "annotation_coverage": (annotated_pairs / positive_pairs) if positive_pairs else None,
        "candidate_covered_pairs": covered_pairs,
        "candidate_covered_eyes": covered_eyes,
        "candidate_pair_coverage": (covered_pairs / positive_pairs) if positive_pairs else None,
        "candidate_eye_coverage": (covered_eyes / reference_eyes) if reference_eyes else None,
        "candidate_eye_refusal_rate": (refused_eyes / covered_eyes) if covered_eyes else None,
        "single_eye_edit_rate": (edited_once / positive_pairs) if positive_pairs else None,
        "mae_original": maes["original"],
        "mae_geometry": maes["geometry"],
        "mae_model": maes["model"],
        "normalized_center_error_median": center_medians,
        "center_measurement_coverage": center_coverage,
    }

    negative_pairs = len(negative_results)
    mis_edits = sum(
        1 for item in negative_results if (item.get("negative") or {}).get("changed")
    )
    negative_by_subject: dict[str, list[bool]] = {}
    for item in negative_results:
        negative_by_subject.setdefault(str(item["subject_id"]), []).append(
            bool((item.get("negative") or {}).get("changed"))
        )
    subject_negative_rates = [
        sum(1 for changed in values if changed) / len(values)
        for values in negative_by_subject.values()
    ]
    refused_negatives = sum(
        1 for item in negative_results if (item.get("negative") or {}).get("refused")
    )
    refusal_violations = sum(
        1
        for item in negative_results
        if (item.get("negative") or {}).get("refusal_violation")
    )
    outside_pixels = sum(
        int((item.get("negative") or {}).get("outside_changed_pixels", 0))
        for item in negative_results
    )
    positive_outside = sum(
        int((item.get("positive") or {}).get("outside_changed_pixels", 0))
        for item in positive_results
    )
    negative_reasons: list[str] = []
    if negative_pairs == 0:
        negative_reasons.append("no_negative_pairs")
    negative_evaluable = negative_pairs > 0
    negative = {
        "evaluable": bool(negative_evaluable),
        "reasons": negative_reasons,
        "pairs": negative_pairs,
        "mis_edit_frames": mis_edits,
        "mis_edit_rate": (
            float(np.mean(subject_negative_rates))
            if subject_negative_rates
            else None
        ),
        "mis_edit_frame_rate": (mis_edits / negative_pairs) if negative_pairs else None,
        "refused_pairs": refused_negatives,
        "refusal_violations": refusal_violations,
        "outside_mask_changed_pixels": outside_pixels,
    }
    if pairs > 0:
        reasons.extend(positive_reasons)
        reasons.extend(negative_reasons)
    return {
        "pairs": pairs,
        "subjects": len(subjects),
        "evaluable": bool(pairs > 0 and positive_evaluable and negative_evaluable),
        "evaluable_requires": "正例有完整独立眼框标注且正负两组均非空",
        "reasons": sorted(set(reasons)),
        "aggregation": "subject_macro",
        "positive": positive,
        "negative": negative,
        "positive_outside_mask_changed_pixels": positive_outside,
    }


def _group_pair_results(
    pair_results: list[dict[str, Any]], field: str
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in pair_results:
        grouped.setdefault(str(item[field]), []).append(item)
    return {
        key: summarize_pair_results(grouped[key])
        for key in sorted(grouped)
    }


def build_evaluation_report(
    pair_results: list[dict[str, Any]],
    *,
    split: str,
    checkpoint_info: dict[str, Any],
) -> dict[str, Any]:
    """Build the grouped JSON report (overall/origin/kind/subject macros)."""
    overall = summarize_pair_results(pair_results)
    origins = sorted({str(item["origin"]) for item in pair_results})
    kinds = sorted({str(item["kind"]) for item in pair_results})
    report = {
        "schema": EVAL_SCHEMA,
        "split": split,
        "checkpoint": checkpoint_info,
        "origin_counts": {
            origin: sum(1 for item in pair_results if item["origin"] == origin)
            for origin in origins
        },
        "kind_counts": {
            kind: sum(1 for item in pair_results if item["kind"] == kind)
            for kind in kinds
        },
        "evaluable": overall["evaluable"],
        "overall": overall,
        "by_origin": _group_pair_results(pair_results, "origin"),
        "by_kind": _group_pair_results(pair_results, "kind"),
        "by_subject": _group_pair_results(pair_results, "subject_id"),
        "notes": [],
    }
    if origins == ["synthetic"]:
        report["notes"].append(
            "报告仅包含自绘合成样本，只能作为工程基线，不能作为正式效果验收依据"
        )
    if not overall["evaluable"]:
        report["notes"].append("评测组不完整或缺少独立眼框标注，指标不可作为正式结论")
    return report


def _trusted_checkpoint_path(checkpoint_path: str | Path) -> Path:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise GazeTrainError(f"指定的 checkpoint 不存在: {checkpoint_path}")
    resolved = path.resolve()
    runs_root = (REPO_ROOT / "local" / "gaze" / "runs").resolve()
    try:
        relative = resolved.relative_to(runs_root)
    except ValueError as exc:
        raise GazeTrainError(
            "evaluate 只接受本机受信任运行目录 local/gaze/runs/<run_id>/ 下的 .pt 检查点，"
            "不自动寻找或下载其他权重"
        ) from exc
    if len(relative.parts) != 2 or resolved.suffix != ".pt":
        raise GazeTrainError(
            "checkpoint 必须位于 local/gaze/runs/<run_id>/<name>.pt（单一运行目录内）"
        )
    return resolved


def _write_report_atomic(path: Path, report: dict[str, Any]) -> None:
    text = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        raise GazeTrainError(f"无法写入评测报告 {path.name}: {exc}") from exc
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _reference_centers(
    target_iris: Any, eye_index: int
) -> list[float] | None:
    if not isinstance(target_iris, list) or eye_index >= len(target_iris):
        return None
    point = target_iris[eye_index]
    if point is None:
        return None
    return [float(point[0]), float(point[1])]


def model_outputs_for_pair(
    *,
    torch_module: Any,
    model: Any,
    model_config: dict[str, Any],
    network_module: Any,
    device: Any,
    samples: list[Any],
    threshold: float,
) -> tuple[list[bool], list[np.ndarray | None]]:
    """Return gate decisions and per-eye residual deltas relative to geometry.

    Deltas are kept in ROI space so callers can upsample only the correction and
    add it to the full-resolution geometric candidate without round-tripping G.
    """
    pass_flags: list[bool] = []
    deltas: list[np.ndarray | None] = []
    valid_samples = [sample for sample in samples if sample.valid and sample.region is not None]
    if not valid_samples:
        return [], []
    batch_size = int(model_config["train"]["batch_size"])
    scale = float(model_config["model"]["residual_scale"])
    from . import device as device_mod

    for start in range(0, len(valid_samples), batch_size):
        chunk = valid_samples[start : start + batch_size]
        try:
            inputs_np = np.stack([sample_input(sample) for sample in chunk], axis=0)
            inputs = torch_module.from_numpy(inputs_np).to(device)
            device_mod.assert_tensor_on_device(torch_module, inputs, device, "评测输入")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with torch_module.inference_mode():
                    outputs = model(inputs)
                    logit = outputs["logit"]
                    residual = outputs["residual"]
                    if logit.ndim != 1 or logit.shape[0] != len(chunk):
                        raise GazeTrainError("每只眼必须输出一个编辑 logit")
                    if residual.shape != (len(chunk), 3, inputs.shape[2], inputs.shape[3]):
                        raise GazeTrainError("模型残差输出形状不符合 N×3×H×W")
                    device_mod.assert_tensor_on_device(
                        torch_module, logit, device, "评测 gate logit"
                    )
                    device_mod.assert_tensor_on_device(
                        torch_module, residual, device, "评测残差输出"
                    )
                    if not bool(torch_module.isfinite(logit).all().item()):
                        raise GazeTrainError("gate logit 出现非有限值")
                    if not bool(torch_module.isfinite(residual).all().item()):
                        raise GazeTrainError("残差输出出现非有限值")
                    candidate_roi = inputs[:, 3:6, :, :]
                    composed = network_module.compose_candidate(candidate_roi, residual, scale)
                    device_mod.assert_tensor_on_device(
                        torch_module, composed, device, "候选修复 ROI"
                    )
                    moved = torch_module.tensor(
                        [bool(sample.moved) for sample in chunk],
                        dtype=torch_module.bool,
                        device=device,
                    )
                    pass_gate = (torch_module.sigmoid(logit) >= threshold) & moved
                    device_mod.assert_tensor_on_device(
                        torch_module, pass_gate, device, "评测硬门控决策"
                    )
                    pass_flags.extend(
                        [bool(value) for value in pass_gate.detach().cpu().tolist()]
                    )
                    delta = composed - candidate_roi
                    delta_np = delta.detach().cpu().numpy()
                    deltas.extend(
                        np.transpose(delta_np[index], (1, 2, 0)).astype(np.float32)
                        for index in range(len(chunk))
                    )
            device_mod.check_operator_fallback_warnings("evaluate 的 XPU 前向", caught)
        except GazeTrainError:
            raise
        except Exception as exc:  # noqa: BLE001 - never fall back to CPU
            raise device_mod.DeviceError(
                device_mod.xpu_failure_message("evaluate 的 XPU 前向", exc)
            ) from exc
    return pass_flags, deltas


def run_evaluate(
    pairs_path: str | Path,
    checkpoint_path: str | Path,
    split: str,
    config: dict[str, Any],
    device_spec: str,
    *,
    torch_module: Any | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a trusted local checkpoint on a frozen split (val/test)."""
    if split not in ("val", "test"):
        raise GazeTrainError("evaluate 只支持 --split val 或 test；正式结论只使用冻结的 test 集")
    from . import device as device_mod

    torch_mod = torch_module if torch_module is not None else device_mod.load_torch()
    selection = device_mod.check_xpu(torch_mod, device_spec)

    checkpoint = _trusted_checkpoint_path(checkpoint_path)
    from . import engine as engine_mod

    state = engine_mod.load_checkpoint_file(torch_mod, checkpoint)
    dataset = load_manifest(pairs_path, splits=[split])
    if not dataset["records"]:
        raise GazeTrainError(f"{split} 集为空，无法评测")
    run_id = checkpoint.parent.name
    expected = engine_mod.checkpoint_expected(
        config, run_id=run_id, manifest_digest=dataset["manifest_digest"]
    )
    engine_mod.check_checkpoint_compatibility(state, expected, require_epoch=True)

    from . import network as network_mod

    model = network_mod.build_model(config)
    try:
        model.load_state_dict(state["model_state"], strict=True)
    except Exception as exc:  # noqa: BLE001 - surface mismatch cleanly
        raise GazeTrainError(f"检查点模型权重与当前网络不匹配: {exc}") from exc
    try:
        model.to(selection.device)
        model.eval()
        device_mod.assert_model_on_device(torch_mod, model, selection.device, "评测模型")
    except GazeTrainError:
        raise
    except Exception as exc:  # noqa: BLE001 - never fall back to CPU
        raise device_mod.DeviceError(
            device_mod.xpu_failure_message("评测模型迁移", exc)
        ) from exc

    baseline = config["baseline"]
    options = {
        "min_confidence": float(baseline["min_confidence"]),
        "max_shift_ratio": float(baseline["max_shift_ratio"]),
    }
    request = CorrectionRequest(strength=float(baseline["strength"]))
    backend = BuiltinBackend(options=options)
    backend.load()
    roi_cfg = config["roi"]
    edge_fade = float(roi_cfg["edge_fade"])
    threshold = float(config["model"]["gate_threshold"])
    pair_results: list[dict[str, Any]] = []
    try:
        for entry in dataset["records"]:
            record = entry["record"]
            source_rgb = load_rgb(entry["source_path"], f"{record['pair_id']} 原图")
            target_rgb = load_rgb(entry["target_path"], f"{record['pair_id']} 目标")
            geometry_result = backend.process(Frame(source_rgb), request)
            geometry_rgb = geometry_result.frame.rgb
            samples = build_eye_samples(
                record, source_rgb, target_rgb, config, backend=backend
            )
            pass_flags, deltas = model_outputs_for_pair(
                torch_module=torch_mod,
                model=model,
                model_config=config,
                network_module=network_mod,
                device=selection.device,
                samples=samples,
                threshold=threshold,
            )
            valid_samples = [
                sample for sample in samples if sample.valid and sample.region is not None
            ]
            pass_by_sample = {
                (sample.pair_id, sample.eye_index): bool(passed)
                for sample, passed in zip(valid_samples, pass_flags)
            }
            delta_by_sample = {
                (sample.pair_id, sample.eye_index): delta
                for sample, delta in zip(valid_samples, deltas)
            }
            model_rgb = source_rgb.copy()
            edited_eyes = 0
            refused_candidates = 0
            for sample in valid_samples:
                key = (sample.pair_id, sample.eye_index)
                if pass_by_sample.get(key):
                    delta_roi = delta_by_sample[key]
                    if delta_roi is None:
                        raise GazeTrainError("模型通过门控但缺少残差增量 ROI")
                    model_rgb = paste_roi_residual(
                        model_rgb,
                        geometry_rgb,
                        delta_roi,
                        sample.region,
                        width=int(roi_cfg["width"]),
                        height=int(roi_cfg["height"]),
                        context=float(roi_cfg["context"]),
                        edge_fade=edge_fade,
                    )
                    edited_eyes += 1
                elif sample.moved:
                    refused_candidates += 1
            valid_regions = [sample.region for sample in valid_samples]
            outside_changed = count_changed_outside_mask(
                source_rgb, model_rgb, valid_regions, edge_fade=edge_fade
            )
            pair_result: dict[str, Any] = {
                "pair_id": record["pair_id"],
                "subject_id": record["subject_id"],
                "origin": record["origin"],
                "kind": record["kind"],
                "edit": int(record["edit"]),
                "outside_changed_pixels": outside_changed,
            }
            if int(record["edit"]) == 1:
                boxes = record.get("eye_boxes")
                target_iris = record.get("target_iris_xy")
                reference_eyes: list[dict[str, Any]] = []
                if isinstance(boxes, list):
                    for eye_index, box in enumerate(boxes):
                        region = reference_region_from_box(box)
                        mask = (
                            full_ellipse_mask(
                                region, source_rgb.shape[:2], hard=True
                            )
                            > 0.0
                        )
                        if not mask.any():
                            reference_eyes = []
                            break
                        target_xy = _reference_centers(target_iris, eye_index)
                        reference_eyes.append(
                            {
                                "mae": {
                                    "original": masked_rgb_mae(source_rgb, target_rgb, mask),
                                    "geometry": masked_rgb_mae(geometry_rgb, target_rgb, mask),
                                    "model": masked_rgb_mae(model_rgb, target_rgb, mask),
                                },
                                "center_error": {
                                    "original": normalized_center_error(
                                        source_rgb, region, target_xy
                                    )
                                    if target_xy is not None
                                    else None,
                                    "geometry": normalized_center_error(
                                        geometry_rgb, region, target_xy
                                    )
                                    if target_xy is not None
                                    else None,
                                    "model": normalized_center_error(
                                        model_rgb, region, target_xy
                                    )
                                    if target_xy is not None
                                    else None,
                                },
                                "has_center_target": target_xy is not None,
                            }
                        )
                annotated = (
                    isinstance(boxes, list)
                    and len(boxes) == 2
                    and len(reference_eyes) == 2
                )
                moved_samples = [sample for sample in valid_samples if sample.moved]
                pair_result["positive"] = {
                    "annotated": annotated,
                    "reference_eyes": reference_eyes if annotated else [],
                    "candidate_covered_eyes": len(moved_samples),
                    "candidate_covered": bool(moved_samples),
                    "model_refused_candidate_eyes": refused_candidates,
                    "model_edited_eyes": edited_eyes,
                    "outside_changed_pixels": outside_changed,
                }
            else:
                any_pass = any(pass_by_sample.values())
                refused = not any_pass
                changed = not np.array_equal(model_rgb, source_rgb)
                pair_result["negative"] = {
                    "changed": bool(changed),
                    "refused": bool(refused),
                    "refusal_violation": bool(refused and changed),
                    "outside_changed_pixels": outside_changed,
                }
            pair_results.append(pair_result)
    finally:
        backend.close()
    checkpoint_info = {
        "filename": checkpoint.name,
        "run_id": run_id,
        "epoch": int(state["epoch"]),
        "best_epoch": int(state["best_epoch"]),
        "device": selection.spec,
        "model_version": MODEL_VERSION,
        "preprocess_version": PREPROCESS_VERSION,
        "manifest_digest": dataset["manifest_digest"],
    }
    report = build_evaluation_report(
        pair_results, split=split, checkpoint_info=checkpoint_info
    )
    output_path = (
        Path(report_path)
        if report_path is not None
        else checkpoint.parent / f"evaluate_{split}.json"
    )
    _write_report_atomic(output_path, report)
    report["report_path"] = output_path.name
    return report
