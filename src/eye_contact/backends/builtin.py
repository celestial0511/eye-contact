"""Built-in lightweight eye-contact backend (heuristic, no external weights)."""

from __future__ import annotations

from typing import Any, Mapping

from ..contracts import (
    Backend,
    BackendResult,
    BackendUnavailableError,
    ContractError,
    CorrectionRequest,
    Frame,
)
from ..detector import canonical_eye_centers, detect
from ..geometry import IrisEstimate, correct_eye_region


class BuiltinBackend(Backend):
    """A small heuristic backend backed by skin-color and iris-blob detection."""

    name = "builtin"

    def __init__(
        self,
        *,
        resource_dir=None,
        options: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(resource_dir=resource_dir, options=options)
        try:
            self._min_confidence = float(self.options.get("min_confidence", 0.35))
            self._max_shift_ratio = float(self.options.get("max_shift_ratio", 0.5))
        except (TypeError, ValueError) as exc:
            raise ContractError(f"invalid builtin backend options: {exc}") from exc
        if not 0.0 <= self._min_confidence <= 1.0:
            raise ContractError("builtin option min_confidence must be within [0, 1]")
        if not 0.0 < self._max_shift_ratio <= 0.9:
            raise ContractError("builtin option max_shift_ratio must be within (0, 0.9]")

    def _load(self) -> None:
        if self.resource_dir is not None and not self.resource_dir.is_dir():
            raise BackendUnavailableError(
                f"builtin resource_dir does not exist: {self.resource_dir}"
            )

    def _process(self, frame: Frame, request: CorrectionRequest) -> BackendResult:
        if request.strength == 0.0:
            return BackendResult(
                frame=frame.copy(),
                status="passthrough",
                reason="zero-strength",
                metadata={"mode": "heuristic"},
            )
        detection = detect(frame.rgb)
        if detection.face is None or not detection.eyes:
            reason = detection.reason or ("no_face" if detection.face is None else "no_eyes")
            return BackendResult(
                frame=frame.copy(),
                status="skipped",
                reason=reason,
                metadata={
                    "mode": "heuristic",
                    "face_detected": detection.face is not None,
                },
            )
        targets = canonical_eye_centers(detection.face)
        eyes = sorted(detection.eyes, key=lambda eye: eye.iris_center[0])
        working = frame.rgb.copy()
        eye_infos: list[dict[str, Any]] = []
        corrected_any = False
        confidences: list[float] = []
        for index, eye in enumerate(eyes):
            if len(eyes) == 2:
                region_center = targets[index]
            else:
                region_center = min(
                    targets,
                    key=lambda point: abs(point[0] - eye.iris_center[0]),
                )
            # The region is anchored at the detected/canonical eye position.
            # An explicit request target only changes where the iris should
            # land; it must never move the editing mask between the eyes.
            gaze_target = region_center
            if request.target is not None:
                gaze_target = (
                    request.target.x * frame.width,
                    request.target.y * frame.height,
                )
            rx = max(4.0, eye.iris_radius * 2.2)
            ry = max(2.5, eye.iris_radius * 1.25)
            result = correct_eye_region(
                working,
                center=region_center,
                semi_axes=(rx, ry),
                strength=request.strength,
                target=gaze_target,
                iris=IrisEstimate(
                    center=eye.iris_center,
                    radius=eye.iris_radius,
                    confidence=eye.confidence,
                ),
                min_confidence=self._min_confidence,
                max_shift_ratio=self._max_shift_ratio,
            )
            working = result.rgb
            eye_infos.append(
                {
                    "corrected": result.corrected,
                    "reason": result.reason,
                    "confidence": result.confidence,
                    "iris_before": list(eye.iris_center),
                    "iris_after": list(result.iris_after_center)
                    if result.iris_after_center is not None
                    else None,
                    "region_center": list(region_center),
                    "target": list(gaze_target),
                }
            )
            if result.corrected:
                corrected_any = True
                confidences.append(float(result.confidence))
        if not corrected_any:
            reasons = [info["reason"] for info in eye_infos]
            if any(reason == "closed_eye" for reason in reasons):
                reason = "closed_eye"
            elif all(reason == "already_centered" for reason in reasons):
                reason = "already_centered"
            else:
                reason = "low_confidence"
            return BackendResult(
                frame=frame.copy(),
                status="skipped",
                reason=reason,
                metadata={
                    "mode": "heuristic",
                    "face_detected": True,
                    "eyes": eye_infos,
                },
            )
        confidence = (
            float(sum(confidences) / len(confidences)) if confidences else None
        )
        return BackendResult(
            frame=Frame(working),
            status="corrected",
            reason=None,
            confidence=confidence,
            metadata={
                "mode": "heuristic",
                "face_detected": True,
                "eyes": eye_infos,
            },
        )
