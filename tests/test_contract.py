from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests._support import RecordingBackend, make_eye_patch, solid_frame

from eye_contact.contracts import (
    BackendExecutionError,
    BackendResult,
    BackendUnavailableError,
    ContractError,
    CorrectionRequest,
    Frame,
    InvalidImageError,
    TargetPoint,
)
from eye_contact.io import decode_image, encode_png
from eye_contact.pipeline import Pipeline


class ContractTests(unittest.TestCase):
    def test_frame_validation(self) -> None:
        valid = np.zeros((4, 5, 3), dtype=np.uint8)
        frame = Frame(valid)
        self.assertEqual((frame.width, frame.height), (5, 4))
        with self.assertRaises(ContractError):
            Frame(valid.astype(np.float32))
        with self.assertRaises(ContractError):
            Frame(np.zeros((4, 5), dtype=np.uint8))
        with self.assertRaises(ContractError):
            Frame(np.zeros((4, 5, 4), dtype=np.uint8))
        with self.assertRaises(ContractError):
            Frame(np.zeros((0, 5, 3), dtype=np.uint8))
        with self.assertRaises(ContractError):
            Frame([[1, 2, 3]])  # type: ignore[arg-type]
        copied = Frame.from_array(valid)
        valid[0, 0, 0] = 9
        self.assertEqual(int(copied.rgb[0, 0, 0]), 0)

    def test_target_point_validation(self) -> None:
        point = TargetPoint(0.25, 1)
        self.assertEqual((point.x, point.y), (0.25, 1.0))
        for bad in [(-0.01, 0.5), (0.5, 1.01), (float("nan"), 0.5), (True, 0.5)]:
            with self.assertRaises(ContractError):
                TargetPoint(*bad)  # type: ignore[arg-type]

    def test_request_validation(self) -> None:
        request = CorrectionRequest(strength=0.5, target=TargetPoint(0.5, 0.4))
        self.assertEqual(request.strength, 0.5)
        self.assertEqual(CorrectionRequest().strength, 1.0)
        for bad in [-0.1, 1.1, float("inf"), True]:
            with self.assertRaises(ContractError):
                CorrectionRequest(strength=bad)  # type: ignore[arg-type]
        with self.assertRaises(ContractError):
            CorrectionRequest(target=(0.5, 0.5))  # type: ignore[arg-type]

    def test_backend_result_validation_and_metadata_copy(self) -> None:
        frame = solid_frame()
        meta = {"k": 1}
        result = BackendResult(frame=frame, status="skipped", reason="no_face", metadata=meta)
        meta["k"] = 2
        self.assertEqual(result.metadata["k"], 1)
        with self.assertRaises(ContractError):
            BackendResult(frame=frame, status="done")
        with self.assertRaises(ContractError):
            BackendResult(frame=frame, confidence=1.5)
        with self.assertRaises(ContractError):
            BackendResult(frame="bad")  # type: ignore[arg-type]
        with self.assertRaises(ContractError):
            BackendResult(frame=frame, metadata=[1, 2])  # type: ignore[arg-type]

    def test_backend_lifecycle_and_parameter_passing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            backend = RecordingBackend(resource_dir=Path(tmp), options={"alpha": 2})
            self.assertIsNotNone(backend.resource_dir)
            self.assertEqual(str(backend.resource_dir), str(Path(tmp)))
            self.assertEqual(backend.options, {"alpha": 2})
            self.assertFalse(backend.loaded)
            with self.assertRaises(BackendUnavailableError):
                backend.process(solid_frame(), CorrectionRequest())
            backend.load()
            backend.load()  # idempotent
            self.assertEqual(backend.events, ["load"])
            frame = solid_frame()
            request = CorrectionRequest(strength=0.7, target=TargetPoint(0.5, 0.5))
            result = backend.process(frame, request)
            self.assertEqual(result.status, "corrected")
            self.assertEqual(backend.seen_request, request)
            backend.close()
            backend.close()  # idempotent
            self.assertEqual(backend.events, ["load", "close"])
            self.assertTrue(backend.close_called)
            with self.assertRaises(BackendUnavailableError):
                backend.process(frame, request)

    def test_backend_error_wrapping(self) -> None:
        backend = RecordingBackend()
        backend.load()

        def boom(frame, request):
            raise RuntimeError("boom")

        backend.result_factory = boom
        with self.assertRaises(BackendExecutionError):
            backend.process(solid_frame(), CorrectionRequest())

        backend.result_factory = lambda frame, request: "not a result"
        with self.assertRaises(BackendExecutionError):
            backend.process(solid_frame(), CorrectionRequest())
        backend.close()

    def test_pipeline_zero_strength_is_exact_passthrough(self) -> None:
        backend = RecordingBackend()
        backend.load()
        pipeline = Pipeline(backend, default_strength=0.8)
        frame = solid_frame()
        original = frame.rgb.copy()
        result = pipeline.run(frame, CorrectionRequest(strength=0.0))
        self.assertEqual(result.status, "passthrough")
        self.assertEqual(result.reason, "zero-strength")
        self.assertEqual(backend.process_calls, 0)
        self.assertTrue(np.array_equal(result.frame.rgb, original))
        with self.assertRaises(ContractError):
            pipeline.run(frame, CorrectionRequest(strength=1.5))
        backend.close()

    def test_pipeline_default_strength_and_request_forwarding(self) -> None:
        backend = RecordingBackend()
        backend.load()
        pipeline = Pipeline(backend, default_strength=0.8)
        frame = solid_frame()
        result = pipeline.run(frame)
        self.assertEqual(result.status, "corrected")
        self.assertEqual(backend.process_calls, 1)
        self.assertEqual(backend.seen_request.strength, 0.8)
        target = TargetPoint(0.1, 0.2)
        pipeline.run(frame, CorrectionRequest(strength=0.3, target=target))
        self.assertEqual(backend.seen_request.strength, 0.3)
        self.assertEqual(backend.seen_request.target, target)
        backend.close()

    def test_pipeline_rejects_output_size_mismatch(self) -> None:
        backend = RecordingBackend()
        backend.load()
        backend.result_factory = lambda frame, request: BackendResult(
            frame=solid_frame(32, 24)
        )
        pipeline = Pipeline(backend)
        with self.assertRaises(BackendExecutionError):
            pipeline.run(solid_frame(64, 48))
        backend.close()

    def test_pipeline_rejects_changed_pixels_for_skipped_or_passthrough(self) -> None:
        backend = RecordingBackend()
        backend.load()
        pipeline = Pipeline(backend)
        frame = solid_frame()
        for status in ("skipped", "passthrough"):
            with self.subTest(status=status):
                def changed_result(input_frame, request, result_status=status):
                    output = input_frame.rgb.copy()
                    output[0, 0, 0] = np.uint8(int(output[0, 0, 0]) ^ 1)
                    return BackendResult(frame=Frame(output), status=result_status)

                backend.result_factory = changed_result
                with self.assertRaises(BackendExecutionError):
                    pipeline.run(frame)
                backend.result_factory = lambda input_frame, request, result_status=status: BackendResult(
                    frame=input_frame.copy(), status=result_status
                )
                result = pipeline.run(frame)
                self.assertEqual(result.status, status)
                self.assertTrue(np.array_equal(result.frame.rgb, frame.rgb))
        backend.close()

    def test_pipeline_image_roundtrip_and_invalid_input(self) -> None:
        backend = RecordingBackend()
        backend.load()
        pipeline = Pipeline(backend)
        patch = make_eye_patch()
        png = encode_png(Frame(patch))
        decoded = decode_image(png)
        self.assertTrue(np.array_equal(decoded.rgb, patch))
        output, result = pipeline.run_bytes(png, strength=0.5)
        self.assertEqual(result.status, "corrected")
        self.assertTrue(np.array_equal(decode_image(output).rgb, patch))
        with self.assertRaises(InvalidImageError):
            decode_image(b"not an image")
        with self.assertRaises(InvalidImageError):
            decode_image(b"")
        with self.assertRaises(ContractError):
            pipeline.run_bytes(png, strength=2.0)
        backend.close()


if __name__ == "__main__":
    unittest.main()
