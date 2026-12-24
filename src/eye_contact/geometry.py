"""Iris estimation and geometric eye-contact correction.

This is a lightweight heuristic model: it estimates the dark iris/pupil blob
inside an eye ellipse, removes it, and re-composites it closer to the eye
center (or an explicit target point). It is intentionally simple and not a
trained generative gaze model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import ContractError


@dataclass(frozen=True)
class IrisEstimate:
    center: tuple[float, float]
    radius: float
    confidence: float


@dataclass(frozen=True)
class EyeCorrection:
    rgb: np.ndarray
    corrected: bool
    reason: str | None
    iris_before: IrisEstimate | None
    iris_after_center: tuple[float, float] | None
    confidence: float


def _luma(rgb: np.ndarray) -> np.ndarray:
    arr = rgb.astype(np.float32)
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]


def _otsu_threshold(values: np.ndarray) -> float:
    clipped = np.clip(values, 0.0, 255.0)
    hist, _ = np.histogram(clipped, bins=256, range=(0.0, 255.0))
    hist = hist.astype(np.float64)
    total = float(hist.sum())
    if total <= 0:
        return 127.5
    sum_all = float(np.dot(np.arange(256, dtype=np.float64), hist))
    weight_bg = 0.0
    sum_bg = 0.0
    best_threshold = 127.5
    best_variance = -1.0
    for threshold in range(255):
        weight_bg += hist[threshold]
        sum_bg += threshold * hist[threshold]
        weight_fg = total - weight_bg
        if weight_bg == 0.0 or weight_fg == 0.0:
            continue
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_all - sum_bg) / weight_fg
        variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if variance > best_variance:
            best_variance = variance
            best_threshold = threshold + 0.5
    return best_threshold


def _patch_bounds(
    width: int, height: int, cx: float, cy: float, rx: float, ry: float
) -> tuple[int, int, int, int]:
    x0 = max(0, int(np.floor(cx - rx - 1.0)))
    x1 = min(width, int(np.ceil(cx + rx + 1.0)))
    y0 = max(0, int(np.floor(cy - ry - 1.0)))
    y1 = min(height, int(np.ceil(cy + ry + 1.0)))
    return x0, y0, x1, y1


def estimate_iris(
    rgb: np.ndarray,
    *,
    center: tuple[float, float],
    semi_axes: tuple[float, float],
    min_confidence: float = 0.35,
) -> tuple[IrisEstimate | None, str | None, float]:
    """Estimate a dark iris blob inside an eye ellipse.

    Returns ``(estimate, reason, threshold)``. ``estimate`` is None when the
    eye is closed, too dark/low-contrast, or otherwise skipped.
    """
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ContractError("rgb must be an array of shape (H, W, 3)")
    height, width = rgb.shape[:2]
    cx, cy = float(center[0]), float(center[1])
    rx, ry = float(semi_axes[0]), float(semi_axes[1])
    if not (np.isfinite(cx) and np.isfinite(cy) and np.isfinite(rx) and np.isfinite(ry)):
        raise ContractError("eye center and semi-axes must be finite")
    if rx < 2.0 or ry < 1.5:
        return None, "eye_region_too_small", 127.5
    x0, y0, x1, y1 = _patch_bounds(width, height, cx, cy, rx, ry)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None, "eye_region_too_small", 127.5
    ys, xs = np.mgrid[y0:y1, x0:x1]
    dx = (xs - cx) / rx
    dy = (ys - cy) / ry
    distance = np.sqrt(dx * dx + dy * dy)
    inside = distance <= 1.0
    inside_count = int(inside.sum())
    if inside_count < 20:
        return None, "eye_region_too_small", 127.5
    luma = _luma(rgb[y0:y1, x0:x1])
    values = luma[inside]
    threshold = _otsu_threshold(values)
    dark = inside & (luma < threshold)
    bright = inside & (luma >= threshold)
    dark_count = int(dark.sum())
    bright_count = int(bright.sum())
    if dark_count < 5 or bright_count < 5:
        return None, "low_confidence", threshold
    contrast = float(luma[bright].mean() - luma[dark].mean())
    if contrast < 30.0:
        return None, "low_confidence", threshold
    dark_ys, dark_xs = np.nonzero(dark)
    if dark_xs.size == 0:
        return None, "low_confidence", threshold
    box_w = int(dark_xs.max() - dark_xs.min() + 1)
    box_h = int(dark_ys.max() - dark_ys.min() + 1)
    fill = dark_count / float(box_w * box_h)
    aspect = box_w / float(box_h)
    if aspect > 2.8:
        return None, "closed_eye", threshold
    if fill < 0.35:
        return None, "closed_eye" if aspect > 1.5 else "low_confidence", threshold
    confidence = min(1.0, contrast / 90.0) * max(
        0.0, 1.0 - abs(fill - 0.785) / 0.6
    )
    if confidence < min_confidence:
        return None, "low_confidence", threshold
    mean_x = float(dark_xs.mean()) + x0
    mean_y = float(dark_ys.mean()) + y0
    radius = max(1.0, float(np.sqrt(dark_count / np.pi)))
    return (
        IrisEstimate(
            center=(mean_x, mean_y),
            radius=radius,
            confidence=float(confidence),
        ),
        None,
        threshold,
    )


def correct_eye_region(
    rgb: np.ndarray,
    *,
    center: tuple[float, float],
    semi_axes: tuple[float, float],
    strength: float = 1.0,
    target: tuple[float, float] | None = None,
    iris: IrisEstimate | None = None,
    min_confidence: float = 0.35,
    max_shift_ratio: float = 0.5,
) -> EyeCorrection:
    """Shift an iris toward ``target`` (default: eye ellipse center).

    Only pixels inside the eye ellipse are modified; pixels outside the
    ellipse (``normalized distance > 1``) are returned bit-identical.
    """
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ContractError("rgb must be an array of shape (H, W, 3)")
    if rgb.dtype != np.uint8:
        raise ContractError("rgb dtype must be uint8")
    if isinstance(strength, bool) or not isinstance(strength, (int, float)):
        raise ContractError("strength must be a number")
    strength = float(strength)
    if not np.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ContractError("strength must be within [0, 1]")
    if not (0.0 < max_shift_ratio <= 0.9):
        raise ContractError("max_shift_ratio must be within (0, 0.9]")
    if not (0.0 <= min_confidence <= 1.0):
        raise ContractError("min_confidence must be within [0, 1]")

    cx, cy = float(center[0]), float(center[1])
    rx, ry = float(semi_axes[0]), float(semi_axes[1])
    if not (np.isfinite(cx) and np.isfinite(cy) and np.isfinite(rx) and np.isfinite(ry)):
        raise ContractError("eye center and semi-axes must be finite")
    if rx < 2.0 or ry < 1.5:
        return EyeCorrection(rgb.copy(), False, "eye_region_too_small", iris, None, 0.0)

    if strength == 0.0:
        return EyeCorrection(
            rgb.copy(),
            False,
            "zero-strength",
            iris,
            iris.center if iris is not None else None,
            iris.confidence if iris is not None else 0.0,
        )

    if iris is None:
        iris, reason, threshold = estimate_iris(
            rgb,
            center=(cx, cy),
            semi_axes=(rx, ry),
            min_confidence=min_confidence,
        )
        if iris is None:
            return EyeCorrection(
                rgb.copy(), False, reason or "low_confidence", None, None, 0.0
            )
    else:
        if not isinstance(iris, IrisEstimate):
            raise ContractError("iris must be an IrisEstimate or None")
        if iris.radius <= 0.0 or not np.isfinite(iris.radius):
            raise ContractError("iris.radius must be positive")
        if iris.confidence < min_confidence:
            return EyeCorrection(
                rgb.copy(), False, "low_confidence", iris, None, iris.confidence
            )
        threshold = None

    height, width = rgb.shape[:2]
    iris_cx, iris_cy = float(iris.center[0]), float(iris.center[1])
    desired_x, desired_y = (
        (float(target[0]), float(target[1]))
        if target is not None
        else (cx, cy)
    )
    if not (np.isfinite(desired_x) and np.isfinite(desired_y)):
        raise ContractError("target must be finite")
    delta_x = desired_x - iris_cx
    delta_y = desired_y - iris_cy
    delta_length = float(np.hypot(delta_x, delta_y))
    max_shift = max_shift_ratio * rx
    if delta_length > max_shift and delta_length > 0.0:
        scale = max_shift / delta_length
        delta_x *= scale
        delta_y *= scale
    move_x = delta_x * strength
    move_y = delta_y * strength
    move_length = float(np.hypot(move_x, move_y))
    if move_length < 0.25:
        return EyeCorrection(
            rgb.copy(),
            False,
            "already_centered",
            iris,
            iris.center,
            iris.confidence,
        )
    new_cx = iris_cx + move_x
    new_cy = iris_cy + move_y
    # Keep the moved iris center inside the ellipse.
    norm = float(np.hypot((new_cx - cx) / rx, (new_cy - cy) / ry))
    if norm > 0.9:
        factor = 0.9 / norm
        new_cx = cx + (new_cx - cx) * factor
        new_cy = cy + (new_cy - cy) * factor
        move_x = new_cx - iris_cx
        move_y = new_cy - iris_cy
        if float(np.hypot(move_x, move_y)) < 0.25:
            return EyeCorrection(
                rgb.copy(),
                False,
                "already_centered",
                iris,
                iris.center,
                iris.confidence,
            )

    x0, y0, x1, y1 = _patch_bounds(width, height, cx, cy, rx, ry)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return EyeCorrection(rgb.copy(), False, "eye_region_too_small", iris, None, 0.0)
    patch = rgb[y0:y1, x0:x1]
    ys, xs = np.mgrid[y0:y1, x0:x1]
    eye_distance = np.sqrt(((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2)
    eye_alpha = np.clip((1.0 - eye_distance) / 0.08, 0.0, 1.0)

    original = patch.astype(np.float32)
    luma = _luma(patch)
    if threshold is None:
        inside = eye_distance <= 0.98
        if not inside.any():
            return EyeCorrection(rgb.copy(), False, "eye_region_too_small", iris, None, 0.0)
        threshold = _otsu_threshold(luma[inside])

    old_distance = np.sqrt((xs - iris_cx) ** 2 + (ys - iris_cy) ** 2)
    inside = eye_distance <= 0.95
    outside_old = inside & (old_distance > iris.radius * 1.15)
    sclera_mask = outside_old & (luma > threshold)
    if int(sclera_mask.sum()) < 5:
        sclera_mask = outside_old
    if int(sclera_mask.sum()) < 5:
        return EyeCorrection(rgb.copy(), False, "low_confidence", iris, None, iris.confidence)
    sclera_color = np.median(original[sclera_mask], axis=0)

    output = original.copy()
    old_disk_alpha = np.clip(
        (iris.radius + 1.5 - old_distance) / 1.5, 0.0, 1.0
    )
    remove_alpha = old_disk_alpha * eye_alpha
    output = output * (1.0 - remove_alpha[..., None]) + sclera_color[None, None, :] * remove_alpha[..., None]

    new_distance = np.sqrt((xs - new_cx) ** 2 + (ys - new_cy) ** 2)
    dest_alpha = (
        np.clip((iris.radius + 1.5 - new_distance) / 1.5, 0.0, 1.0) * eye_alpha
    )
    sample_x = xs.astype(np.float32) - float(move_x) - x0
    sample_y = ys.astype(np.float32) - float(move_y) - y0
    patch_h, patch_w = original.shape[:2]
    sx = np.clip(sample_x, 0.0, patch_w - 1.0)
    sy = np.clip(sample_y, 0.0, patch_h - 1.0)
    x_floor = np.floor(sx).astype(np.int32)
    y_floor = np.floor(sy).astype(np.int32)
    x_next = np.minimum(x_floor + 1, patch_w - 1)
    y_next = np.minimum(y_floor + 1, patch_h - 1)
    wx = (sx - x_floor)[..., None]
    wy = (sy - y_floor)[..., None]
    sampled = (
        original[y_floor, x_floor] * (1.0 - wx) * (1.0 - wy)
        + original[y_floor, x_next] * wx * (1.0 - wy)
        + original[y_next, x_floor] * (1.0 - wx) * wy
        + original[y_next, x_next] * wx * wy
    )
    output = output * (1.0 - dest_alpha[..., None]) + sampled * dest_alpha[..., None]

    result = rgb.copy()
    result[y0:y1, x0:x1] = np.clip(np.rint(output), 0, 255).astype(np.uint8)
    return EyeCorrection(
        rgb=result,
        corrected=True,
        reason=None,
        iris_before=iris,
        iris_after_center=(float(new_cx), float(new_cy)),
        confidence=iris.confidence,
    )
