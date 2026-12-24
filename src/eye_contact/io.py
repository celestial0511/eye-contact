"""Image decode/encode helpers."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError

from .contracts import Frame, InvalidImageError

MAX_IMAGE_SIDE = 8192
MAX_IMAGE_PIXELS = 20_000_000


def decode_image(data: bytes) -> Frame:
    """Decode encoded image bytes into an RGB ``Frame``."""
    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise InvalidImageError("image data is empty")
    try:
        with Image.open(BytesIO(bytes(data))) as image:
            width, height = image.size
            if width < 1 or height < 1:
                raise InvalidImageError("image dimensions are invalid")
            if width > MAX_IMAGE_SIDE or height > MAX_IMAGE_SIDE:
                raise InvalidImageError(
                    f"image side exceeds limit ({MAX_IMAGE_SIDE}px)"
                )
            if width * height > MAX_IMAGE_PIXELS:
                raise InvalidImageError(
                    f"image pixel count exceeds limit ({MAX_IMAGE_PIXELS})"
                )
            converted = image.convert("RGB")
            array = np.asarray(converted, dtype=np.uint8).copy()
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImageError(f"cannot decode image: {exc}") from exc
    return Frame(array)


def encode_png(frame: Frame) -> bytes:
    """Encode a ``Frame`` as PNG bytes."""
    if not isinstance(frame, Frame):
        raise TypeError("frame must be a Frame")
    buffer = BytesIO()
    Image.fromarray(frame.rgb).save(buffer, format="PNG")
    return buffer.getvalue()
