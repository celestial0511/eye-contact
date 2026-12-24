"""Example replaceable backend that leaves an identifiable marker pixel.

It exists only to show the startup-only registration contract. Replace the
body of ``_process`` with your own licensed inference implementation.
"""

from __future__ import annotations

from typing import Any, Mapping

from eye_contact.contracts import (
    Backend,
    BackendResult,
    ContractError,
    CorrectionRequest,
    Frame,
)


class MarkerBackend(Backend):
    name = "marker"

    def __init__(
        self,
        *,
        resource_dir=None,
        options: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(resource_dir=resource_dir, options=options)
        color = self.options.get("marker_color", [255, 0, 255])
        if (
            not isinstance(color, (list, tuple))
            or len(color) != 3
            or any(
                isinstance(channel, bool)
                or not isinstance(channel, int)
                or not 0 <= channel <= 255
                for channel in color
            )
        ):
            raise ContractError("marker_color must be three integers in 0..255")
        self._marker_color = tuple(color)
        self._marker_size = int(self.options.get("marker_size", 4))
        if self._marker_size < 1:
            raise ContractError("marker_size must be positive")

    def _process(self, frame: Frame, request: CorrectionRequest) -> BackendResult:
        if request.strength == 0.0:
            return BackendResult(
                frame=frame.copy(),
                status="passthrough",
                reason="zero-strength",
                metadata={"backend": "marker"},
            )
        output = frame.rgb.copy()
        size = min(self._marker_size, frame.width, frame.height)
        output[:size, :size] = self._marker_color
        return BackendResult(
            frame=Frame(output),
            status="corrected",
            reason=None,
            confidence=1.0,
            metadata={
                "backend": "marker",
                "strength": request.strength,
                "marker_color": list(self._marker_color),
            },
        )
