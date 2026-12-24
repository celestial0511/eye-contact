"""Shared processing pipeline used by CLI and service."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import (
    Backend,
    BackendExecutionError,
    BackendResult,
    ContractError,
    CorrectionRequest,
    EyeContactError,
    Frame,
    TargetPoint,
)
from .io import decode_image, encode_png


@dataclass(frozen=True)
class Pipeline:
    backend: Backend
    default_strength: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.backend, Backend):
            raise ContractError("pipeline backend must be a Backend instance")
        CorrectionRequest(strength=self.default_strength)

    def run(
        self, frame: Frame, request: CorrectionRequest | None = None
    ) -> BackendResult:
        if not isinstance(frame, Frame):
            raise ContractError("frame must be a Frame")
        req = (
            request
            if request is not None
            else CorrectionRequest(strength=self.default_strength)
        )
        if not isinstance(req, CorrectionRequest):
            raise ContractError("request must be a CorrectionRequest")
        if req.strength == 0.0:
            return BackendResult(
                frame=frame.copy(),
                status="passthrough",
                reason="zero-strength",
                metadata={"backend": self.backend.name},
            )
        try:
            result = self.backend.process(frame, req)
        except EyeContactError:
            raise
        except Exception as exc:  # noqa: BLE001 - contract boundary
            raise BackendExecutionError(
                f"backend {self.backend.name!r} failed: {exc}"
            ) from exc
        if not isinstance(result, BackendResult):
            raise BackendExecutionError(
                f"backend {self.backend.name!r} returned an invalid result"
            )
        if (
            result.frame.width != frame.width
            or result.frame.height != frame.height
        ):
            raise BackendExecutionError(
                f"backend returned {result.frame.width}x{result.frame.height}, "
                f"expected {frame.width}x{frame.height}"
            )
        if result.status in ("skipped", "passthrough") and not np.array_equal(
            result.frame.rgb, frame.rgb
        ):
            raise BackendExecutionError(
                f"backend returned status={result.status!r} but changed pixels; "
                "skipped/passthrough output must be identical to the input"
            )
        return result

    def run_bytes(
        self,
        data: bytes,
        *,
        strength: float | None = None,
        target: TargetPoint | None = None,
    ) -> tuple[bytes, BackendResult]:
        frame = decode_image(data)
        request = CorrectionRequest(
            strength=self.default_strength if strength is None else strength,
            target=target,
        )
        result = self.run(frame, request)
        return encode_png(result.frame), result
