"""Shared test helpers: synthetic images, fake backends, measurement."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for entry in (str(SRC), str(ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from eye_contact.contracts import (  # noqa: E402
    Backend,
    BackendResult,
    CorrectionRequest,
    Frame,
)


class RecordingBackend(Backend):
    name = "recording"

    def __init__(self, *, resource_dir=None, options=None) -> None:
        super().__init__(resource_dir=resource_dir, options=options)
        self.events: list[str] = []
        self.process_calls = 0
        self.seen_request: CorrectionRequest | None = None
        self.result_factory = None
        self.close_called = False

    def _load(self) -> None:
        self.events.append("load")

    def _process(self, frame: Frame, request: CorrectionRequest) -> BackendResult:
        self.process_calls += 1
        self.seen_request = request
        if self.result_factory is not None:
            return self.result_factory(frame, request)
        return BackendResult(
            frame=frame.copy(),
            status="corrected",
            confidence=0.5,
            metadata={"fake": True},
        )

    def _close(self) -> None:
        self.close_called = True
        self.events.append("close")


class NotABackend:
    def __init__(self, *, resource_dir=None, options=None) -> None:
        self.resource_dir = resource_dir
        self.options = options


class FailingLoadBackend(Backend):
    name = "failing-load"
    closed = False

    def _load(self) -> None:
        self.closed = False
        raise RuntimeError("load boom")

    def _process(self, frame: Frame, request: CorrectionRequest) -> BackendResult:
        return BackendResult(frame=frame.copy(), status="skipped")

    def _close(self) -> None:
        FailingLoadBackend.closed = True


def solid_frame(width: int = 64, height: int = 48, color=(120, 130, 140)) -> Frame:
    array = np.empty((height, width, 3), dtype=np.uint8)
    array[:, :] = color
    return Frame(array)


def make_eye_patch(
    *,
    size: tuple[int, int] = (160, 100),
    center: tuple[float, float] = (80.0, 50.0),
    eye_axes: tuple[float, float] = (45.0, 22.0),
    iris_center: tuple[float, float] = (60.0, 50.0),
    iris_radius: float = 11.0,
    iris_color: tuple[int, int, int] = (40, 32, 28),
    closed: bool = False,
) -> np.ndarray:
    width, height = size
    image = Image.new("RGB", (width, height), (224, 172, 140))
    draw = ImageDraw.Draw(image)
    cx, cy = center
    rx, ry = eye_axes
    draw.ellipse(
        (
            int(round(cx - rx)),
            int(round(cy - ry)),
            int(round(cx + rx)),
            int(round(cy + ry)),
        ),
        fill=(247, 247, 242),
    )
    if closed:
        draw.ellipse(
            (
                int(round(cx - 16)),
                int(round(cy - 2)),
                int(round(cx + 16)),
                int(round(cy + 2)),
            ),
            fill=iris_color,
        )
    else:
        ix, iy = iris_center
        draw.ellipse(
            (
                int(round(ix - iris_radius)),
                int(round(iy - iris_radius)),
                int(round(ix + iris_radius)),
                int(round(iy + iris_radius)),
            ),
            fill=iris_color,
        )
    return np.asarray(image, dtype=np.uint8).copy()


def ellipse_mask(
    shape: tuple[int, int],
    center: tuple[float, float],
    semi_axes: tuple[float, float],
) -> np.ndarray:
    height, width = shape
    ys, xs = np.mgrid[0:height, 0:width]
    cx, cy = center
    rx, ry = semi_axes
    return ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2 <= 1.0


def dark_centroid(
    rgb: np.ndarray,
    center: tuple[float, float],
    semi_axes: tuple[float, float],
    *,
    luma_threshold: float = 110.0,
) -> tuple[float, float, int]:
    """Centroid of dark pixels inside an eye ellipse (test measurement)."""
    mask = ellipse_mask(rgb.shape[:2], center, semi_axes)
    arr = rgb.astype(np.float32)
    luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    dark = mask & (luma < luma_threshold)
    ys, xs = np.nonzero(dark)
    if xs.size == 0:
        return (float("nan"), float("nan"), 0)
    return (float(xs.mean()), float(ys.mean()), int(xs.size))
