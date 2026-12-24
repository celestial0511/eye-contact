"""Synthetic portrait generator for local demos and tests (no personal data)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .contracts import Frame


def make_synthetic_portrait(
    width: int = 320,
    height: int = 400,
    gaze_offset: int = -10,
) -> Frame:
    """Draw a simple synthetic frontal face with off-center irises.

    ``gaze_offset`` shifts both irises horizontally in pixels (negative means
    looking to the viewer's left). The output is a purely synthetic drawing,
    not a photograph, suitable for smoke-testing the default backend.
    """
    if width < 160 or height < 200:
        raise ValueError("synthetic portrait requires at least 160x200")
    scale_x = width / 320.0
    scale_y = height / 400.0
    image = Image.new("RGB", (width, height), (190, 205, 225))
    draw = ImageDraw.Draw(image)

    def sx(value: float) -> float:
        return value * scale_x

    def sy(value: float) -> float:
        return value * scale_y

    face_bbox = (
        int(round(sx(65))),
        int(round(sy(65))),
        int(round(sx(255))),
        int(round(sy(315))),
    )
    draw.ellipse(face_bbox, fill=(224, 172, 140))

    face_left, face_top = face_bbox[0], face_bbox[1]
    face_right = face_bbox[2] + 1
    face_bottom = face_bbox[3] + 1
    face_width = face_right - face_left
    face_height = face_bottom - face_top
    eye_y = face_top + 0.40 * face_height
    center_x = face_left + 0.5 * face_width
    half_sep = 0.17 * face_width
    eye_radius_x = max(8.0, 24.0 * scale_x)
    eye_radius_y = max(4.0, 12.0 * scale_y)
    iris_radius = max(3.0, 9.0 * min(scale_x, scale_y))
    pupil_radius = max(1.5, 4.0 * min(scale_x, scale_y))
    offset = float(gaze_offset) * scale_x
    inner_limit = max(0.0, eye_radius_x - iris_radius - 1.0)
    offset = max(-inner_limit, min(inner_limit, offset))

    for eye_center_x in (center_x - half_sep, center_x + half_sep):
        draw.ellipse(
            (
                int(round(eye_center_x - eye_radius_x)),
                int(round(eye_y - eye_radius_y)),
                int(round(eye_center_x + eye_radius_x)),
                int(round(eye_y + eye_radius_y)),
            ),
            fill=(247, 247, 242),
        )
        iris_x = eye_center_x + offset
        draw.ellipse(
            (
                int(round(iris_x - iris_radius)),
                int(round(eye_y - iris_radius)),
                int(round(iris_x + iris_radius)),
                int(round(eye_y + iris_radius)),
            ),
            fill=(42, 34, 30),
        )
        draw.ellipse(
            (
                int(round(iris_x - pupil_radius)),
                int(round(eye_y - pupil_radius)),
                int(round(iris_x + pupil_radius)),
                int(round(eye_y + pupil_radius)),
            ),
            fill=(14, 12, 12),
        )

    mouth_y = face_top + 0.74 * face_height
    draw.ellipse(
        (
            int(round(center_x - 0.13 * face_width)),
            int(round(mouth_y - 0.025 * face_height)),
            int(round(center_x + 0.13 * face_width)),
            int(round(mouth_y + 0.025 * face_height)),
        ),
        fill=(168, 108, 102),
    )
    return Frame(np.asarray(image, dtype=np.uint8).copy())
