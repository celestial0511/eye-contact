"""Frozen geometry candidate, eye-region validity, ROI crop and paste-back (roi-v1).

The same crop/normalise/paste functions are used by data preparation, training
validation, dry-run and evaluation. Only NumPy/Pillow and the base package are
imported here; torch is never imported.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import GazeTrainError, KINDS, REPO_ROOT, SPLITS
from .pairs import load_rgb

_SRC = REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from eye_contact.backends.builtin import BuiltinBackend  # noqa: E402
from eye_contact.contracts import CorrectionRequest, Frame  # noqa: E402
from eye_contact.detector import canonical_eye_centers, detect  # noqa: E402

ROI_SIZE = (96, 48)  # (width, height) for roi-v1
ROI_CONTEXT = 0.25
ROI_EDGE_FADE = 0.08
MATCH_TOLERANCE = 0.5


@dataclass(frozen=True)
class Region:
    """Full-frame eye ellipse in pixel-centre coordinates."""

    center: tuple[float, float]
    semi_axes: tuple[float, float]

    def in_bounds(self, width: int, height: int) -> bool:
        cx, cy = self.center
        rx, ry = self.semi_axes
        values = (cx, cy, rx, ry)
        if not all(np.isfinite(value) for value in values):
            return False
        if rx <= 0.0 or ry <= 0.0:
            return False
        epsilon = 1e-6
        return (
            cx - rx >= -epsilon
            and cx + rx <= width - 1 + epsilon
            and cy - ry >= -epsilon
            and cy + ry <= height - 1 + epsilon
        )

    def bbox_overlaps(self, other: "Region") -> bool:
        cx1, cy1 = self.center
        rx1, ry1 = self.semi_axes
        cx2, cy2 = other.center
        rx2, ry2 = other.semi_axes
        return (
            min(cx1 + rx1, cx2 + rx2) > max(cx1 - rx1, cx2 - rx2)
            and min(cy1 + ry1, cy2 + ry2) > max(cy1 - ry1, cy2 - ry2)
        )


@dataclass
class EyeSample:
    pair_id: str
    subject_id: str
    split: str
    kind: str
    edit: int
    eye_index: int
    valid: bool
    reason: str | None
    moved: bool = False
    region: Region | None = None
    source_roi: np.ndarray | None = None
    candidate_roi: np.ndarray | None = None
    target_roi: np.ndarray | None = None
    mask: np.ndarray | None = None

    def usable_for_network(self) -> bool:
        if not self.valid or self.region is None:
            return False
        if self.edit == 0:
            return True
        return bool(self.moved)


def _bilinear_sample(image: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    ax = np.clip(xs.astype(np.float32), 0.0, width - 1.0)
    ay = np.clip(ys.astype(np.float32), 0.0, height - 1.0)
    x0 = np.floor(ax).astype(np.int64)
    y0 = np.floor(ay).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = (ax - x0).astype(np.float32)
    wy = (ay - y0).astype(np.float32)
    if image.ndim == 3:
        wx = wx[None, :, None]
        wy = wy[:, None, None]
        top = image[y0[:, None], x0[None, :]] * (1.0 - wx) + image[y0[:, None], x1[None, :]] * wx
        bottom = image[y1[:, None], x0[None, :]] * (1.0 - wx) + image[y1[:, None], x1[None, :]] * wx
        return (top * (1.0 - wy) + bottom * wy).astype(np.float32)
    wx = wx[None, :]
    wy = wy[:, None]
    top = image[y0[:, None], x0[None, :]] * (1.0 - wx) + image[y0[:, None], x1[None, :]] * wx
    bottom = image[y1[:, None], x0[None, :]] * (1.0 - wx) + image[y1[:, None], x1[None, :]] * wx
    return (top * (1.0 - wy) + bottom * wy).astype(np.float32)


def _roi_full_axes(
    region: Region, width: int, height: int, context: float
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy = region.center
    rx, ry = region.semi_axes
    half_x = rx * (1.0 + context)
    half_y = ry * (1.0 + context)
    xs = cx - half_x + (np.arange(width, dtype=np.float32) + 0.5) * (2.0 * half_x / width)
    ys = cy - half_y + (np.arange(height, dtype=np.float32) + 0.5) * (2.0 * half_y / height)
    return xs, ys


def crop_roi(
    rgb: np.ndarray,
    region: Region,
    *,
    width: int = ROI_SIZE[0],
    height: int = ROI_SIZE[1],
    context: float = ROI_CONTEXT,
) -> np.ndarray:
    """Crop the eye ellipse with context and normalise RGB to [0,1] float32."""
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise GazeTrainError("crop_roi 需要 HxWx3 RGB 数组")
    if rgb.dtype != np.uint8:
        raise GazeTrainError("crop_roi 需要 uint8 RGB")
    xs, ys = _roi_full_axes(region, width, height, context)
    sampled = _bilinear_sample(rgb.astype(np.float32) / 255.0, xs, ys)
    return np.clip(sampled, 0.0, 1.0).astype(np.float32)


def roi_mask(
    region: Region,
    *,
    width: int = ROI_SIZE[0],
    height: int = ROI_SIZE[1],
    context: float = ROI_CONTEXT,
    edge_fade: float = ROI_EDGE_FADE,
) -> np.ndarray:
    """Mask on the ROI grid: faded inside the original ellipse, exactly 0 outside."""
    if edge_fade <= 0.0:
        raise GazeTrainError("edge_fade 必须为正数")
    xs, ys = _roi_full_axes(region, width, height, context)
    cx, cy = region.center
    rx, ry = region.semi_axes
    dx = (xs[None, :] - cx) / rx
    dy = (ys[:, None] - cy) / ry
    distance = np.sqrt(dx * dx + dy * dy)
    alpha = np.clip((1.0 - distance) / edge_fade, 0.0, 1.0)
    alpha = np.where(distance <= 1.0, alpha, 0.0)
    return alpha.astype(np.float32)


def full_ellipse_mask(
    region: Region,
    image_shape: tuple[int, int],
    *,
    edge_fade: float = ROI_EDGE_FADE,
    hard: bool = False,
) -> np.ndarray:
    """Full-resolution ellipse mask; strictly 0 outside the ellipse."""
    if edge_fade <= 0.0:
        raise GazeTrainError("edge_fade 必须为正数")
    height, width = image_shape[:2]
    cx, cy = region.center
    rx, ry = region.semi_axes
    y0, y1, x0, x1 = _mask_bbox(region, height, width)
    mask = np.zeros((height, width), dtype=np.float32)
    if y1 <= y0 or x1 <= x0:
        return mask
    ys = np.arange(y0, y1, dtype=np.float32)[:, None]
    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    distance = np.sqrt(((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2)
    if hard:
        local = (distance <= 1.0).astype(np.float32)
    else:
        local = np.clip((1.0 - distance) / edge_fade, 0.0, 1.0)
        local = np.where(distance <= 1.0, local, 0.0).astype(np.float32)
    mask[y0:y1, x0:x1] = local
    return mask


def _mask_bbox(region: Region, height: int, width: int) -> tuple[int, int, int, int]:
    cx, cy = region.center
    rx, ry = region.semi_axes
    x0 = max(0, int(np.floor(cx - rx)) - 1)
    x1 = min(width, int(np.ceil(cx + rx)) + 2)
    y0 = max(0, int(np.floor(cy - ry)) - 1)
    y1 = min(height, int(np.ceil(cy + ry)) + 2)
    return y0, y1, x0, x1


def paste_roi(
    base_rgb: np.ndarray,
    updated_roi: np.ndarray,
    region: Region,
    *,
    width: int = ROI_SIZE[0],
    height: int = ROI_SIZE[1],
    context: float = ROI_CONTEXT,
    edge_fade: float = ROI_EDGE_FADE,
) -> np.ndarray:
    """Paste an ROI-space candidate back only inside the original ellipse."""
    if base_rgb.dtype != np.uint8 or base_rgb.ndim != 3 or base_rgb.shape[2] != 3:
        raise GazeTrainError("paste_roi 需要 uint8 HxWx3 底图")
    expected_shape = (height, width, 3)
    if updated_roi.shape != expected_shape:
        raise GazeTrainError(f"updated_roi 形状应为 {expected_shape}，实际 {updated_roi.shape}")
    output = base_rgb.copy()
    image_height, image_width = base_rgb.shape[:2]
    y0, y1, x0, x1 = _mask_bbox(region, image_height, image_width)
    if y1 <= y0 or x1 <= x0:
        return output
    cx, cy = region.center
    rx, ry = region.semi_axes
    half_x = rx * (1.0 + context)
    half_y = ry * (1.0 + context)
    if half_x <= 0.0 or half_y <= 0.0:
        raise GazeTrainError("眼睛区域半轴必须为正")
    ys_full = np.arange(y0, y1, dtype=np.float32)[:, None]
    xs_full = np.arange(x0, x1, dtype=np.float32)[None, :]
    distance = np.sqrt(((xs_full - cx) / rx) ** 2 + ((ys_full - cy) / ry) ** 2)
    alpha = np.where(
        distance <= 1.0,
        np.clip((1.0 - distance) / edge_fade, 0.0, 1.0),
        0.0,
    ).astype(np.float32)
    if not np.any(alpha > 0.0):
        return output
    roi_x = (xs_full[0] - (cx - half_x)) * (width / (2.0 * half_x)) - 0.5
    roi_y = (ys_full[:, 0] - (cy - half_y)) * (height / (2.0 * half_y)) - 0.5
    sampled = np.clip(_bilinear_sample(updated_roi.astype(np.float32), roi_x, roi_y), 0.0, 1.0)
    base_patch = base_rgb[y0:y1, x0:x1].astype(np.float32) / 255.0
    blended = np.clip(base_patch + alpha[..., None] * (sampled - base_patch), 0.0, 1.0)
    rounded = np.clip(np.rint(blended * 255.0), 0.0, 255.0).astype(np.uint8)
    inside = alpha > 0.0
    output[y0:y1, x0:x1] = np.where(inside[..., None], rounded, base_rgb[y0:y1, x0:x1])
    return output


def paste_roi_residual(
    base_rgb: np.ndarray,
    geometry_rgb: np.ndarray,
    delta_roi: np.ndarray,
    region: Region,
    *,
    width: int = ROI_SIZE[0],
    height: int = ROI_SIZE[1],
    context: float = ROI_CONTEXT,
    edge_fade: float = ROI_EDGE_FADE,
) -> np.ndarray:
    """Apply a learned ROI-space residual on top of the full-resolution geometry.

    ``paste_roi`` reconstructs the whole candidate from the low-resolution ROI,
    which discards geometry detail even when the residual is zero. Here only
    the residual delta is upsampled and added to ``geometry_rgb``; the geometric
    candidate's full-resolution pixels remain the base.
    """
    if base_rgb.dtype != np.uint8 or base_rgb.ndim != 3 or base_rgb.shape[2] != 3:
        raise GazeTrainError("paste_roi_residual 需要 uint8 HxWx3 底图")
    if geometry_rgb.shape != base_rgb.shape or geometry_rgb.dtype != np.uint8:
        raise GazeTrainError("geometry_rgb 必须与底图同尺寸且为 uint8 RGB")
    expected_shape = (height, width, 3)
    if delta_roi.shape != expected_shape:
        raise GazeTrainError(f"delta_roi 形状应为 {expected_shape}，实际 {delta_roi.shape}")
    output = base_rgb.copy()
    image_height, image_width = base_rgb.shape[:2]
    y0, y1, x0, x1 = _mask_bbox(region, image_height, image_width)
    if y1 <= y0 or x1 <= x0:
        return output
    cx, cy = region.center
    rx, ry = region.semi_axes
    half_x = rx * (1.0 + context)
    half_y = ry * (1.0 + context)
    if half_x <= 0.0 or half_y <= 0.0:
        raise GazeTrainError("眼睛区域半轴必须为正")
    ys_full = np.arange(y0, y1, dtype=np.float32)[:, None]
    xs_full = np.arange(x0, x1, dtype=np.float32)[None, :]
    distance = np.sqrt(((xs_full - cx) / rx) ** 2 + ((ys_full - cy) / ry) ** 2)
    alpha = np.where(
        distance <= 1.0,
        np.clip((1.0 - distance) / edge_fade, 0.0, 1.0),
        0.0,
    ).astype(np.float32)
    if not np.any(alpha > 0.0):
        return output
    roi_x = (xs_full[0] - (cx - half_x)) * (width / (2.0 * half_x)) - 0.5
    roi_y = (ys_full[:, 0] - (cy - half_y)) * (height / (2.0 * half_y)) - 0.5
    sampled_delta = _bilinear_sample(delta_roi.astype(np.float32), roi_x, roi_y)
    geometry_patch = geometry_rgb[y0:y1, x0:x1].astype(np.float32) / 255.0
    updated_patch = np.clip(
        geometry_patch + alpha[..., None] * sampled_delta, 0.0, 1.0
    )
    rounded = np.clip(np.rint(updated_patch * 255.0), 0.0, 255.0).astype(np.uint8)
    inside = alpha > 0.0
    output[y0:y1, x0:x1] = np.where(inside[..., None], rounded, base_rgb[y0:y1, x0:x1])
    return output


def reference_region_from_box(box: list[float]) -> Region:
    """Inscribe the reference eye ellipse in a ``[x0,y0,x1,y1]`` annotation box."""
    x0, y0, x1, y1 = (float(value) for value in box)
    return Region(
        center=((x0 + x1) / 2.0, (y0 + y1) / 2.0),
        semi_axes=((x1 - x0) / 2.0, (y1 - y0) / 2.0),
    )


def sample_input(sample: EyeSample) -> np.ndarray:
    """Build the N×7×H×W single-sample input ``concat(S, G, M)`` in [0,1]."""
    if (
        not sample.valid
        or sample.source_roi is None
        or sample.candidate_roi is None
        or sample.mask is None
    ):
        raise GazeTrainError("无效的眼睛样本不能构造网络输入")
    source = np.transpose(sample.source_roi, (2, 0, 1))
    candidate = np.transpose(sample.candidate_roi, (2, 0, 1))
    mask = sample.mask[None, :, :]
    return np.concatenate([source, candidate, mask], axis=0).astype(np.float32)


def mirror_region(region: Region, image_width: int) -> Region:
    cx, cy = region.center
    return Region(center=((image_width - 1) - cx, cy), semi_axes=region.semi_axes)


def mirror_regions(regions: list[Region], image_width: int) -> list[Region]:
    """Mirror eye coordinates horizontally and swap the left/right order."""
    return [mirror_region(region, image_width) for region in reversed(regions)]


def _invalid_sample(
    record: dict[str, Any], eye_index: int, reason: str
) -> EyeSample:
    return EyeSample(
        pair_id=record["pair_id"],
        subject_id=record["subject_id"],
        split=record["split"],
        kind=record["kind"],
        edit=int(record["edit"]),
        eye_index=eye_index,
        valid=False,
        reason=reason,
    )


def _point_distance(first: Any, second: Any) -> float:
    return float(
        np.hypot(float(first[0]) - float(second[0]), float(first[1]) - float(second[1]))
    )


def _finite_point(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    first, second = value[0], value[1]
    if (
        isinstance(first, bool)
        or isinstance(second, bool)
        or not isinstance(first, (int, float))
        or not isinstance(second, (int, float))
    ):
        return None
    if not (np.isfinite(first) and np.isfinite(second)):
        return None
    return (float(first), float(second))


def build_eye_samples(
    record: dict[str, Any],
    source_rgb: np.ndarray,
    target_rgb: np.ndarray,
    config: dict[str, Any],
    *,
    backend: BuiltinBackend | None = None,
) -> list[EyeSample]:
    """Run the frozen heuristic backend on ``S`` and build both eye samples."""
    if source_rgb.shape != target_rgb.shape:
        raise GazeTrainError("build_eye_samples 需要同尺寸原图与目标")
    width, height = int(source_rgb.shape[1]), int(source_rgb.shape[0])
    baseline = config["baseline"]
    options = {
        "min_confidence": float(baseline["min_confidence"]),
        "max_shift_ratio": float(baseline["max_shift_ratio"]),
    }
    request = CorrectionRequest(strength=float(baseline["strength"]))
    owned_backend = None
    if backend is None:
        owned_backend = BuiltinBackend(options=options)
        owned_backend.load()
        backend = owned_backend
    try:
        result = backend.process(Frame(source_rgb), request)
    finally:
        if owned_backend is not None:
            owned_backend.close()
    candidate_rgb = result.frame.rgb
    if candidate_rgb.shape != source_rgb.shape:
        raise GazeTrainError("内置后端返回了不同尺寸的候选图像")
    detection = detect(source_rgb)
    if detection.face is None or not detection.eyes:
        reason = detection.reason or ("no_face" if detection.face is None else "no_eyes")
        return [_invalid_sample(record, 0, reason), _invalid_sample(record, 1, reason)]
    metadata_eyes = result.metadata.get("eyes") if isinstance(result.metadata, dict) else None
    if not isinstance(metadata_eyes, list) or not metadata_eyes:
        reason = result.reason or "metadata_missing"
        return [_invalid_sample(record, 0, reason), _invalid_sample(record, 1, reason)]
    targets = canonical_eye_centers(detection.face)
    slots: dict[int, dict[str, Any]] = {}
    used_detection: set[int] = set()
    conflict: str | None = None
    for info in metadata_eyes:
        if not isinstance(info, dict):
            conflict = "metadata_malformed"
            break
        iris_before = _finite_point(info.get("iris_before"))
        region_center = _finite_point(info.get("region_center"))
        if iris_before is None or region_center is None:
            conflict = "localization_mismatch"
            break
        distances = [
            _point_distance(iris_before, eye.iris_center) for eye in detection.eyes
        ]
        best_index = int(np.argmin(distances))
        if distances[best_index] > MATCH_TOLERANCE:
            conflict = "localization_mismatch"
            break
        if best_index in used_detection:
            conflict = "duplicate_eye"
            break
        target_distances = [
            _point_distance(region_center, target) for target in targets
        ]
        side = 0 if target_distances[0] <= target_distances[1] else 1
        if min(target_distances) > MATCH_TOLERANCE:
            conflict = "localization_mismatch"
            break
        if side in slots:
            conflict = "duplicate_eye"
            break
        used_detection.add(best_index)
        slots[side] = {
            "detection_eye": detection.eyes[best_index],
            "iris_before": iris_before,
            "region_center": region_center,
            "corrected": bool(info.get("corrected")),
        }
    if conflict is not None:
        return [_invalid_sample(record, 0, conflict), _invalid_sample(record, 1, conflict)]
    provisional: dict[int, dict[str, Any]] = {}
    final: list[EyeSample | None] = [None, None]
    for side in (0, 1):
        slot = slots.get(side)
        if slot is None:
            final[side] = _invalid_sample(record, side, "no_eyes")
            continue
        det_eye = slot["detection_eye"]
        radius = float(det_eye.iris_radius)
        if not np.isfinite(radius) or radius <= 0.0:
            final[side] = _invalid_sample(record, side, "invalid_radius")
            continue
        region = Region(
            center=slot["region_center"],
            semi_axes=(max(4.0, radius * 2.2), max(2.5, radius * 1.25)),
        )
        if not region.in_bounds(width, height):
            final[side] = _invalid_sample(record, side, "out_of_bounds")
            continue
        provisional[side] = {"region": region, "slot": slot}
    if 0 in provisional and 1 in provisional:
        if provisional[0]["region"].bbox_overlaps(provisional[1]["region"]):
            provisional.clear()
            final[0] = _invalid_sample(record, 0, "overlap")
            final[1] = _invalid_sample(record, 1, "overlap")
    for side, item in provisional.items():
        region: Region = item["region"]
        slot = item["slot"]
        roi = config["roi"]
        roi_width = int(roi["width"])
        roi_height = int(roi["height"])
        roi_context = float(roi["context"])
        roi_edge_fade = float(roi["edge_fade"])
        hard_mask = full_ellipse_mask(region, source_rgb.shape[:2], hard=True) > 0.0
        changed_inside = hard_mask & np.any(candidate_rgb != source_rgb, axis=2)
        moved = bool(slot["corrected"]) and bool(np.any(changed_inside))
        final[side] = EyeSample(
            pair_id=record["pair_id"],
            subject_id=record["subject_id"],
            split=record["split"],
            kind=record["kind"],
            edit=int(record["edit"]),
            eye_index=side,
            valid=True,
            reason=None,
            moved=moved,
            region=region,
            source_roi=crop_roi(
                source_rgb,
                region,
                width=roi_width,
                height=roi_height,
                context=roi_context,
            ),
            candidate_roi=crop_roi(
                candidate_rgb,
                region,
                width=roi_width,
                height=roi_height,
                context=roi_context,
            ),
            target_roi=crop_roi(
                target_rgb,
                region,
                width=roi_width,
                height=roi_height,
                context=roi_context,
            ),
            mask=roi_mask(
                region,
                width=roi_width,
                height=roi_height,
                context=roi_context,
                edge_fade=roi_edge_fade,
            ),
        )
    return [final[0], final[1]]  # type: ignore[list-item]


def _empty_stats() -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for split in SPLITS:
        stats[split] = {}
        for kind in KINDS:
            stats[split][kind] = {
                "pairs": 0,
                "eyes": 0,
                "edit": KINDS[kind],
                "detection_failed": 0,
                "not_edited": 0,
                "learnable": 0,
                "reject": 0,
                "usable_for_network": 0,
                "reasons": {},
            }
    return stats


def _accumulate_stats(stats: dict[str, Any], samples: list[EyeSample]) -> None:
    seen_pairs: set[str] = set()
    for sample in samples:
        entry = stats[sample.split][sample.kind]
        if sample.pair_id not in seen_pairs:
            seen_pairs.add(sample.pair_id)
            entry["pairs"] += 1
        entry["eyes"] += 1
        if not sample.valid:
            entry["detection_failed"] += 1
            reason = sample.reason or "unknown"
            entry["reasons"][reason] = entry["reasons"].get(reason, 0) + 1
            continue
        if not sample.moved:
            entry["not_edited"] += 1
        if sample.edit == 1 and sample.moved:
            entry["learnable"] += 1
        if sample.edit == 0:
            entry["reject"] += 1
        if sample.usable_for_network():
            entry["usable_for_network"] += 1


def summarize_samples(samples: list[EyeSample]) -> dict[str, Any]:
    stats = _empty_stats()
    _accumulate_stats(stats, samples)
    return stats


def build_dataset_samples(
    dataset: dict[str, Any],
    config: dict[str, Any],
    *,
    splits: set[str] | None = None,
) -> tuple[list[EyeSample], dict[str, Any]]:
    """Build eye samples for all records in a verified manifest selection."""
    baseline = config["baseline"]
    backend = BuiltinBackend(
        options={
            "min_confidence": float(baseline["min_confidence"]),
            "max_shift_ratio": float(baseline["max_shift_ratio"]),
        }
    )
    backend.load()
    samples: list[EyeSample] = []
    try:
        for entry in dataset["records"]:
            record = entry["record"]
            if splits is not None and record["split"] not in splits:
                continue
            source_rgb = load_rgb(entry["source_path"], f"{record['pair_id']} 原图")
            target_rgb = load_rgb(entry["target_path"], f"{record['pair_id']} 目标")
            samples.extend(
                build_eye_samples(record, source_rgb, target_rgb, config, backend=backend)
            )
    finally:
        backend.close()
    stats = summarize_samples(samples)
    return samples, stats
