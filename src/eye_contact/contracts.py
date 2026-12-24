"""Public contracts shared by the pipeline, service, CLI and backends.

Coordinate system: origin is the top-left corner of the image, x grows to the
right and y grows downwards. ``TargetPoint`` and ``strength`` are normalized to
the ranges described below; images are always single RGB uint8 frames of shape
``(height, width, 3)``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ALLOWED_STATUSES = ("corrected", "skipped", "passthrough")


class EyeContactError(Exception):
    """Base class for all project-specific errors."""


class ContractError(EyeContactError, ValueError):
    """Raised when data violates the public contract."""


class InvalidImageError(EyeContactError, ValueError):
    """Raised when image bytes cannot be decoded or exceed safety limits."""


class BackendNotFoundError(EyeContactError, LookupError):
    """Raised when a configured backend name is not registered."""


class BackendUnavailableError(EyeContactError, RuntimeError):
    """Raised when a backend cannot be loaded or is not ready."""


class BackendExecutionError(EyeContactError, RuntimeError):
    """Raised when a backend fails or returns an invalid result."""


@dataclass(frozen=True)
class TargetPoint:
    """Normalized image-space point (origin top-left, x right, y down)."""

    x: float
    y: float

    def __post_init__(self) -> None:
        for axis in ("x", "y"):
            value = getattr(self, axis)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ContractError(f"target.{axis} must be a number")
            number = float(value)
            if not np.isfinite(number):
                raise ContractError(f"target.{axis} must be finite")
            if not 0.0 <= number <= 1.0:
                raise ContractError(f"target.{axis} must be within [0, 1]")
            object.__setattr__(self, axis, number)


@dataclass(frozen=True)
class Frame:
    """A single RGB image frame: uint8 array of shape (H, W, 3)."""

    rgb: np.ndarray

    def __post_init__(self) -> None:
        array = self.rgb
        if not isinstance(array, np.ndarray):
            raise ContractError("frame.rgb must be a numpy.ndarray")
        if array.dtype != np.uint8:
            raise ContractError("frame.rgb dtype must be uint8")
        if array.ndim != 3 or array.shape[2] != 3:
            raise ContractError("frame.rgb must have shape (H, W, 3)")
        if array.shape[0] < 1 or array.shape[1] < 1:
            raise ContractError("frame.rgb must be non-empty")

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    def copy(self) -> "Frame":
        return Frame(self.rgb.copy())

    @classmethod
    def from_array(cls, array: np.ndarray, *, copy: bool = True) -> "Frame":
        return cls(array.copy() if copy else array)


@dataclass(frozen=True)
class CorrectionRequest:
    """Parameters for one correction call.

    ``strength`` is in [0, 1] and defaults to 1.0. ``target`` is an optional
    normalized image point; when omitted a backend uses its own default target.
    """

    strength: float = 1.0
    target: TargetPoint | None = None

    def __post_init__(self) -> None:
        strength = self.strength
        if isinstance(strength, bool) or not isinstance(strength, (int, float)):
            raise ContractError("strength must be a number")
        number = float(strength)
        if not np.isfinite(number):
            raise ContractError("strength must be finite")
        if not 0.0 <= number <= 1.0:
            raise ContractError("strength must be within [0, 1]")
        object.__setattr__(self, "strength", number)
        if self.target is not None and not isinstance(self.target, TargetPoint):
            raise ContractError("target must be a TargetPoint or None")


@dataclass(frozen=True)
class BackendResult:
    """Output of a backend call.

    The output frame must have the same width and height as the input frame;
    the pipeline checks this. Status is one of ``corrected``, ``skipped`` or
    ``passthrough``. For skipped/passthrough results the output pixels must be
    identical to the input pixels.
    """

    frame: Frame
    status: str = "corrected"
    reason: str | None = None
    confidence: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.frame, Frame):
            raise ContractError("result.frame must be a Frame")
        if self.status not in ALLOWED_STATUSES:
            raise ContractError(
                f"result.status must be one of {', '.join(ALLOWED_STATUSES)}"
            )
        if self.reason is not None and not isinstance(self.reason, str):
            raise ContractError("result.reason must be a string or None")
        if self.confidence is not None:
            confidence = self.confidence
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
                raise ContractError("result.confidence must be a number or None")
            number = float(confidence)
            if not np.isfinite(number) or not 0.0 <= number <= 1.0:
                raise ContractError("result.confidence must be within [0, 1]")
            object.__setattr__(self, "confidence", number)
        if not isinstance(self.metadata, Mapping):
            raise ContractError("result.metadata must be a mapping")
        object.__setattr__(self, "metadata", dict(self.metadata))


class Backend(ABC):
    """Base class for inference backends.

    Subclasses implement ``_load``, ``_process`` and optionally ``_close``.
    Factories must accept keyword arguments ``resource_dir`` and ``options``.
    Backends must not mutate the input frame in place.
    """

    name = "backend"

    def __init__(
        self,
        *,
        resource_dir: Path | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> None:
        self.resource_dir = Path(resource_dir) if resource_dir is not None else None
        self.options = dict(options or {})
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        """Load resources once. Idempotent."""
        if self._loaded:
            return
        try:
            self._load()
        except Exception:
            try:
                self._close()
            except Exception:  # noqa: BLE001 - preserve original load error
                pass
            raise
        self._loaded = True

    def _load(self) -> None:
        """Hook for loading resources. May be overridden by subclasses."""

    def process(self, frame: Frame, request: CorrectionRequest) -> BackendResult:
        """Validate inputs, call ``_process`` and normalize failures."""
        if not isinstance(frame, Frame):
            raise ContractError("frame must be a Frame")
        if not isinstance(request, CorrectionRequest):
            raise ContractError("request must be a CorrectionRequest")
        if not self._loaded:
            raise BackendUnavailableError(
                f"backend {self.name!r} has not been loaded"
            )
        try:
            result = self._process(frame, request)
        except EyeContactError:
            raise
        except Exception as exc:  # noqa: BLE001 - contract boundary
            raise BackendExecutionError(
                f"backend {self.name!r} failed: {exc}"
            ) from exc
        if not isinstance(result, BackendResult):
            raise BackendExecutionError(
                f"backend {self.name!r} returned {type(result).__name__}, "
                "expected BackendResult"
            )
        return result

    @abstractmethod
    def _process(self, frame: Frame, request: CorrectionRequest) -> BackendResult:
        """Implement one frame of inference. Never mutate ``frame.rgb``."""

    def close(self) -> None:
        """Release resources. Idempotent."""
        if not self._loaded:
            return
        try:
            self._close()
        finally:
            self._loaded = False

    def _close(self) -> None:
        """Hook for releasing resources. May be overridden by subclasses."""

    def __enter__(self) -> "Backend":
        self.load()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        self.close()
        return False
