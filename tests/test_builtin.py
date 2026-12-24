from __future__ import annotations

import unittest

import numpy as np
from PIL import Image, ImageDraw

from tests._support import ROOT, dark_centroid, ellipse_mask, make_eye_patch

from eye_contact.backends.builtin import BuiltinBackend
from eye_contact.contracts import (
    BackendUnavailableError,
    ContractError,
    CorrectionRequest,
    Frame,
    TargetPoint,
)
from eye_contact.demo import make_synthetic_portrait
from eye_contact.detector import canonical_eye_centers, detect
from eye_contact.geometry import correct_eye_region


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


class GeometryTests(unittest.TestCase):
    def test_iris_moves_toward_center_and_outside_unchanged(self) -> None:
        patch = make_eye_patch(
            center=(80, 50),
            eye_axes=(45, 22),
            iris_center=(60, 50),
            iris_radius=11,
        )
        before = dark_centroid(patch, (80, 50), (45, 22))
        before_dist = _distance(before[:2], (80, 50))
        self.assertGreater(before_dist, 15.0)
        result = correct_eye_region(
            patch, center=(80, 50), semi_axes=(45, 22), strength=1.0
        )
        self.assertTrue(result.corrected)
        self.assertIsNone(result.reason)
        after = dark_centroid(result.rgb, (80, 50), (45, 22))
        after_dist = _distance(after[:2], (80, 50))
        self.assertLess(after_dist, before_dist * 0.35)
        outside = ~ellipse_mask(patch.shape[:2], (80, 50), (45, 22))
        self.assertTrue(np.array_equal(result.rgb[outside], patch[outside]))
        self.assertEqual(result.rgb.shape, patch.shape)
        self.assertEqual(result.rgb.dtype, np.uint8)

    def test_strength_scales_movement(self) -> None:
        patch = make_eye_patch(
            center=(80, 50),
            eye_axes=(45, 22),
            iris_center=(58, 50),
            iris_radius=11,
        )
        center = (80.0, 50.0)
        before_dist = _distance(dark_centroid(patch, center, (45, 22))[:2], center)
        half = correct_eye_region(
            patch, center=center, semi_axes=(45, 22), strength=0.5
        )
        full = correct_eye_region(
            patch, center=center, semi_axes=(45, 22), strength=1.0
        )
        half_dist = _distance(dark_centroid(half.rgb, center, (45, 22))[:2], center)
        full_dist = _distance(dark_centroid(full.rgb, center, (45, 22))[:2], center)
        self.assertLess(half_dist, before_dist)
        self.assertLess(full_dist, half_dist)

    def test_zero_strength_returns_identical_pixels(self) -> None:
        patch = make_eye_patch()
        result = correct_eye_region(
            patch, center=(80, 50), semi_axes=(45, 22), strength=0.0
        )
        self.assertFalse(result.corrected)
        self.assertEqual(result.reason, "zero-strength")
        self.assertTrue(np.array_equal(result.rgb, patch))

    def test_closed_eye_is_skipped_unchanged(self) -> None:
        patch = make_eye_patch(closed=True)
        result = correct_eye_region(
            patch, center=(80, 50), semi_axes=(45, 22), strength=1.0
        )
        self.assertFalse(result.corrected)
        self.assertEqual(result.reason, "closed_eye")
        self.assertTrue(np.array_equal(result.rgb, patch))

    def test_low_contrast_is_skipped_unchanged(self) -> None:
        patch = make_eye_patch(
            iris_color=(228, 222, 214),
            iris_center=(62, 50),
        )
        result = correct_eye_region(
            patch, center=(80, 50), semi_axes=(45, 22), strength=1.0
        )
        self.assertFalse(result.corrected)
        self.assertEqual(result.reason, "low_confidence")
        self.assertTrue(np.array_equal(result.rgb, patch))

    def test_already_centered_is_skipped_unchanged(self) -> None:
        patch = make_eye_patch(iris_center=(80, 50))
        result = correct_eye_region(
            patch, center=(80, 50), semi_axes=(45, 22), strength=1.0
        )
        self.assertFalse(result.corrected)
        self.assertEqual(result.reason, "already_centered")
        self.assertTrue(np.array_equal(result.rgb, patch))

    def test_explicit_target_and_bounds_validation(self) -> None:
        patch = make_eye_patch(iris_center=(80, 50))
        result = correct_eye_region(
            patch,
            center=(80, 50),
            semi_axes=(45, 22),
            strength=1.0,
            target=(95, 50),
        )
        self.assertTrue(result.corrected)
        after = dark_centroid(result.rgb, (80, 50), (45, 22))
        self.assertGreater(after[0], 84.0)
        with self.assertRaises(ContractError):
            correct_eye_region(patch, center=(80, 50), semi_axes=(45, 22), strength=1.2)


class BuiltinBackendTests(unittest.TestCase):
    def _backend(self) -> BuiltinBackend:
        backend = BuiltinBackend(resource_dir=ROOT / "models")
        backend.load()
        return backend

    def test_synthetic_portrait_is_corrected_measurably(self) -> None:
        frame = make_synthetic_portrait(gaze_offset=-10)
        detection_before = detect(frame.rgb)
        self.assertIsNotNone(detection_before.face)
        self.assertEqual(len(detection_before.eyes), 2)
        targets = canonical_eye_centers(detection_before.face)
        eyes_before = sorted(
            detection_before.eyes, key=lambda eye: eye.iris_center[0]
        )
        before_distances = [
            _distance(eyes_before[i].iris_center, targets[i]) for i in range(2)
        ]
        backend = self._backend()
        try:
            result = backend.process(frame, CorrectionRequest(strength=1.0))
        finally:
            backend.close()
        self.assertEqual(result.status, "corrected")
        self.assertIsNone(result.reason)
        self.assertEqual(
            (result.frame.width, result.frame.height),
            (frame.width, frame.height),
        )
        detection_after = detect(result.frame.rgb)
        self.assertEqual(len(detection_after.eyes), 2)
        eyes_after = sorted(detection_after.eyes, key=lambda eye: eye.iris_center[0])
        after_distances = [
            _distance(eyes_after[i].iris_center, targets[i]) for i in range(2)
        ]
        for before, after in zip(before_distances, after_distances):
            self.assertGreater(before, 6.0)
            self.assertLess(after, before * 0.5)
        self.assertEqual(result.metadata.get("mode"), "heuristic")

    def test_explicit_target_moves_iris_inside_detected_eye_regions(self) -> None:
        frame = make_synthetic_portrait(gaze_offset=-10)
        detection = detect(frame.rgb)
        self.assertIsNotNone(detection.face)
        self.assertEqual(len(detection.eyes), 2)
        centers = canonical_eye_centers(detection.face)
        before_eyes = sorted(detection.eyes, key=lambda eye: eye.iris_center[0])
        backend = self._backend()
        try:
            result = backend.process(
                frame,
                CorrectionRequest(strength=1.0, target=TargetPoint(0.5, 0.45)),
            )
        finally:
            backend.close()
        self.assertEqual(result.status, "corrected")
        eyes = result.metadata["eyes"]
        self.assertEqual(len(eyes), 2)
        for info, center in zip(eyes, centers):
            self.assertEqual(tuple(info["region_center"]), center)
            self.assertEqual(tuple(info["target"]), (160.0, 180.0))
            self.assertTrue(info["corrected"])
            self.assertIsNotNone(info["iris_after"])
        changed = np.any(result.frame.rgb != frame.rgb, axis=2)
        self.assertGreater(int(changed.sum()), 0)
        yy, xx = np.mgrid[0 : frame.height, 0 : frame.width]
        covered = np.zeros(changed.shape, dtype=bool)
        for eye, center in zip(before_eyes, centers):
            rx = max(4.0, eye.iris_radius * 2.2)
            ry = max(2.5, eye.iris_radius * 1.25)
            inside = ((xx - center[0]) / rx) ** 2 + ((yy - center[1]) / ry) ** 2 <= 1.0
            self.assertGreater(int((changed & inside).sum()), 0)
            covered |= inside
        self.assertTrue(
            np.array_equal(changed & ~covered, np.zeros_like(changed)),
            "explicit target changed pixels outside the detected eye ellipses",
        )
        # The original defect edited only the bridge of the nose between both
        # eyes. With the corrected region anchor, each eye itself must change.
        after = detect(result.frame.rgb)
        self.assertEqual(len(after.eyes), 2)
        after_eyes = sorted(after.eyes, key=lambda eye: eye.iris_center[0])
        for old, new, center in zip(before_eyes, after_eyes, centers):
            requested = (frame.width * 0.5, frame.height * 0.45)
            self.assertLess(
                _distance(new.iris_center, requested),
                _distance(old.iris_center, requested),
            )

    def test_blank_image_is_skipped_as_no_face(self) -> None:
        frame = Frame(np.full((120, 100, 3), 210, dtype=np.uint8))
        backend = self._backend()
        try:
            result = backend.process(frame, CorrectionRequest(strength=1.0))
        finally:
            backend.close()
        self.assertEqual(result.status, "skipped")
        self.assertEqual(result.reason, "no_face")
        self.assertTrue(np.array_equal(result.frame.rgb, frame.rgb))

    def test_face_without_eyes_is_skipped_unchanged(self) -> None:
        image = Image.new("RGB", (320, 400), (190, 205, 225))
        draw = ImageDraw.Draw(image)
        draw.ellipse((65, 65, 255, 315), fill=(224, 172, 140))
        frame = Frame(np.asarray(image, dtype=np.uint8).copy())
        backend = self._backend()
        try:
            result = backend.process(frame, CorrectionRequest(strength=1.0))
        finally:
            backend.close()
        self.assertEqual(result.status, "skipped")
        self.assertEqual(result.reason, "no_eyes")
        self.assertTrue(np.array_equal(result.frame.rgb, frame.rgb))

    def test_process_before_load_and_missing_resource_dir(self) -> None:
        backend = BuiltinBackend(resource_dir=ROOT / "models")
        with self.assertRaises(BackendUnavailableError):
            backend.process(
                make_synthetic_portrait(), CorrectionRequest(strength=1.0)
            )
        missing = BuiltinBackend(resource_dir=ROOT / "models" / "does-not-exist")
        with self.assertRaises(BackendUnavailableError):
            missing.load()

    def test_option_validation(self) -> None:
        with self.assertRaises(ContractError):
            BuiltinBackend(options={"min_confidence": 2})
        with self.assertRaises(ContractError):
            BuiltinBackend(options={"max_shift_ratio": 0})

    def test_strength_zero_in_backend_is_passthrough(self) -> None:
        frame = make_synthetic_portrait()
        backend = self._backend()
        try:
            result = backend.process(frame, CorrectionRequest(strength=0.0))
        finally:
            backend.close()
        self.assertEqual(result.status, "passthrough")
        self.assertTrue(np.array_equal(result.frame.rgb, frame.rgb))


if __name__ == "__main__":
    unittest.main()
