"""A deliberately small heuristic face/eye-pair detector (no external weights).

The detector uses broad skin-color segmentation for the face region and finds
a symmetric pair of dark, round iris blobs in the upper face band. It works
best on frontal, unobstructed, reasonably lit faces and is intentionally
documented as a lightweight baseline, not a production face landmark model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .contracts import ContractError

DETECTION_MAX_SIDE = 320


@dataclass(frozen=True)
class Box:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def center(self) -> tuple[float, float]:
        return (
            self.left + self.width / 2.0,
            self.top + self.height / 2.0,
        )


@dataclass(frozen=True)
class EyeDetection:
    iris_center: tuple[float, float]
    iris_radius: float
    confidence: float


@dataclass(frozen=True)
class Detection:
    face: Box | None
    eyes: tuple[EyeDetection, ...]
    reason: str | None = None


@dataclass
class _Component:
    area: int
    left: int
    top: int
    right: int
    bottom: int
    cx: float
    cy: float

    @property
    def width(self) -> int:
        return self.right - self.left + 1

    @property
    def height(self) -> int:
        return self.bottom - self.top + 1


def _luma(rgb: np.ndarray) -> np.ndarray:
    arr = rgb.astype(np.float32)
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]


def _components(mask: np.ndarray) -> list[_Component]:
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components: list[_Component] = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = True
        pixels: list[tuple[int, int]] = []
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            if y > 0 and mask[y - 1, x] and not visited[y - 1, x]:
                visited[y - 1, x] = True
                stack.append((y - 1, x))
            if y + 1 < height and mask[y + 1, x] and not visited[y + 1, x]:
                visited[y + 1, x] = True
                stack.append((y + 1, x))
            if x > 0 and mask[y, x - 1] and not visited[y, x - 1]:
                visited[y, x - 1] = True
                stack.append((y, x - 1))
            if x + 1 < width and mask[y, x + 1] and not visited[y, x + 1]:
                visited[y, x + 1] = True
                stack.append((y, x + 1))
        py = [p[0] for p in pixels]
        px = [p[1] for p in pixels]
        components.append(
            _Component(
                area=len(pixels),
                left=min(px),
                top=min(py),
                right=max(px),
                bottom=max(py),
                cx=float(sum(px)) / len(px),
                cy=float(sum(py)) / len(py),
            )
        )
    return components


def _skin_mask(rgb: np.ndarray) -> np.ndarray:
    arr = rgb.astype(np.float32)
    r = arr[..., 0]
    g = arr[..., 1]
    b = arr[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return (y > 50.0) & (cb >= 77.0) & (cb <= 135.0) & (cr >= 133.0) & (cr <= 180.0)


def canonical_eye_centers(face: Box) -> tuple[tuple[float, float], tuple[float, float]]:
    """Canonical frontal eye centers derived from a face box."""
    center_x, _ = face.center
    center_y = face.top + 0.40 * face.height
    half = 0.17 * face.width
    return ((center_x - half, center_y), (center_x + half, center_y))


def detect(rgb: np.ndarray) -> Detection:
    """Return a face box and a symmetric iris pair when found."""
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ContractError("rgb must be an array of shape (H, W, 3)")
    height, width = rgb.shape[:2]
    if width < 16 or height < 16:
        return Detection(None, (), "image_too_small")

    scale = min(1.0, DETECTION_MAX_SIDE / float(max(width, height)))
    det_w = max(1, int(round(width * scale)))
    det_h = max(1, int(round(height * scale)))
    if det_w == width and det_h == height:
        small = rgb
    else:
        small = np.asarray(
            Image.fromarray(rgb).resize((det_w, det_h), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
    sx = width / float(det_w)
    sy = height / float(det_h)

    skin = _skin_mask(small)
    skin_components = _components(skin)
    total = det_w * det_h
    face_comp: _Component | None = None
    for comp in sorted(skin_components, key=lambda c: c.area, reverse=True):
        if comp.area < 0.02 * total:
            continue
        if comp.width < 0.12 * det_w or comp.height < 0.12 * det_h:
            continue
        face_comp = comp
        break
    if face_comp is None:
        return Detection(None, (), "no_face")

    face_box = Box(
        left=max(0, int(round(face_comp.left * sx))),
        top=max(0, int(round(face_comp.top * sy))),
        right=min(width, int(round((face_comp.right + 1) * sx))),
        bottom=min(height, int(round((face_comp.bottom + 1) * sy))),
    )
    fw, fh = face_box.width, face_box.height
    if fw < 8 or fh < 8:
        return Detection(face_box, (), "no_eyes")

    # Search the upper-middle band of the face in detection coordinates.
    l = int(np.floor(face_comp.left + 0.05 * face_comp.width))
    r = int(np.ceil(face_comp.right - 0.05 * face_comp.width))
    t = int(np.floor(face_comp.top + 0.18 * face_comp.height))
    b = int(np.ceil(face_comp.top + 0.62 * face_comp.height))
    l = max(0, min(det_w - 1, l))
    r = max(l + 1, min(det_w, r))
    t = max(0, min(det_h - 1, t))
    b = max(t + 1, min(det_h, b))
    band = np.zeros((det_h, det_w), dtype=bool)
    band[t:b, l:r] = True

    luma = _luma(small)
    skin_luma = luma[skin & (np.indices((det_h, det_w))[0] >= t) & (np.indices((det_h, det_w))[0] < b)]
    median_skin = float(np.median(skin_luma)) if skin_luma.size else 180.0
    threshold = max(35.0, 0.52 * median_skin)
    dark_mask = band & (luma < threshold)
    dark_components = _components(dark_mask)
    if not dark_components:
        return Detection(face_box, (), "no_eyes")

    face_area_det = max(1, face_comp.width * face_comp.height)
    min_area = max(3, int(round(0.0004 * face_area_det)))
    max_area = max(min_area + 1, int(round(0.05 * face_area_det)))
    candidates: list[tuple[EyeDetection, float]] = []
    closed_flag = False
    near_dark = dark_mask.astype(np.float32)
    for comp in dark_components:
        if comp.area < min_area or comp.area > max_area:
            continue
        aspect = comp.width / float(comp.height)
        fill = comp.area / float(comp.width * comp.height)
        if aspect > 2.8:
            closed_flag = True
            continue
        if aspect < 0.45 or aspect > 1.8 or fill < 0.35:
            if aspect > 1.8:
                closed_flag = True
            continue
        # Local contrast against the surrounding band region.
        pad = max(2, int(round(max(comp.width, comp.height) * 0.8)))
        ry0 = max(t, comp.top - pad)
        ry1 = min(b, comp.bottom + pad + 1)
        rx0 = max(l, comp.left - pad)
        rx1 = min(r, comp.right + pad + 1)
        local = luma[ry0:ry1, rx0:rx1]
        blob_luma = float(
            luma[comp.top : comp.bottom + 1, comp.left : comp.right + 1][
                dark_mask[comp.top : comp.bottom + 1, comp.left : comp.right + 1]
            ].mean()
        )
        contrast = float(local.mean() - blob_luma)
        if contrast < 18.0:
            continue
        confidence = min(1.0, contrast / 100.0) * max(
            0.0, 1.0 - abs(fill - 0.785) / 0.5
        )
        confidence = max(0.0, min(1.0, confidence))
        center_full = (comp.cx * sx, comp.cy * sy)
        radius_full = float(np.sqrt(comp.area / np.pi)) * (sx + sy) / 2.0
        candidates.append(
            (
                EyeDetection(
                    iris_center=center_full,
                    iris_radius=max(1.0, radius_full),
                    confidence=confidence,
                ),
                confidence,
            )
        )

    if len(candidates) < 2:
        if not candidates and closed_flag:
            return Detection(face_box, (), "closed_eye")
        return Detection(face_box, (), "no_eyes")

    face_cx = face_box.left + fw / 2.0
    expected_y = face_box.top + 0.40 * fh
    best_pair: tuple[EyeDetection, EyeDetection] | None = None
    best_score = -1e9
    for i in range(len(candidates)):
        first = candidates[i][0]
        for j in range(i + 1, len(candidates)):
            second = candidates[j][0]
            if first.iris_center[0] <= second.iris_center[0]:
                left_eye, right_eye = first, second
            else:
                left_eye, right_eye = second, first
            xl, yl = left_eye.iris_center
            xr, yr = right_eye.iris_center
            dx = xr - xl
            if not (0.18 * fw <= dx <= 0.55 * fw):
                continue
            if abs(yl - yr) > 0.12 * fw:
                continue
            ratio = max(left_eye.iris_radius, right_eye.iris_radius) / max(
                1e-6, min(left_eye.iris_radius, right_eye.iris_radius)
            )
            if ratio > 2.2:
                continue
            mid_x = (xl + xr) / 2.0
            mid_y = (yl + yr) / 2.0
            score = (
                left_eye.confidence
                + right_eye.confidence
                - 0.8 * abs(mid_x - face_cx) / fw
                - 0.8 * abs(mid_y - expected_y) / fh
                - 0.4 * abs(yl - yr) / fw
                - 0.2 * (ratio - 1.0)
            )
            if score > best_score:
                best_score = score
                best_pair = (left_eye, right_eye)
    if best_pair is None:
        return Detection(face_box, (), "closed_eye" if closed_flag else "no_eyes")
    return Detection(face_box, best_pair, None)
