from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests._support import ROOT

from eye_contact.demo import make_synthetic_portrait
from eye_contact.io import encode_png
from tools.compat_check import run_check

DEFAULT_CONFIG = ROOT / "configs" / "default.toml"


class CompatToolTests(unittest.TestCase):
    def test_tool_runs_real_service_roundtrip_and_checks_expectation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "portrait.png"
            sample.write_bytes(encode_png(make_synthetic_portrait(gaze_offset=-10)))
            report = run_check(
                DEFAULT_CONFIG,
                sample,
                expected_status="corrected",
                min_changed_pixels=1,
            )
            self.assertTrue(report["passed"], report)
            self.assertEqual(report["failed_checks"], [])
            self.assertEqual(report["expected_backend"], "builtin")
            self.assertEqual(report["status"], "corrected")
            self.assertEqual(report["width"], 320)
            self.assertEqual(report["height"], 400)
            self.assertGreaterEqual(report["changed_pixels"], 1)
            self.assertGreaterEqual(report["changed_pixels_gt6"], 1)
            self.assertGreaterEqual(len(report["checks"]), 8)
            self.assertTrue(all(item["passed"] for item in report["checks"]))

            failed = run_check(DEFAULT_CONFIG, sample, expected_status="skipped")
            self.assertFalse(failed["passed"])
            self.assertEqual(failed["failed_checks"], ["expected_status"])

    def test_tool_rejects_negative_change_expectation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "portrait.png"
            sample.write_bytes(encode_png(make_synthetic_portrait(gaze_offset=-10)))
            report = run_check(
                DEFAULT_CONFIG,
                sample,
                expected_status="corrected",
                min_changed_pixels=10**9,
            )
            self.assertFalse(report["passed"])
            self.assertEqual(
                report["failed_checks"], ["changed_pixels_at_least_minimum"]
            )


if __name__ == "__main__":
    unittest.main()
