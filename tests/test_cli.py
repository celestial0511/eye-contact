from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests._support import ROOT

from eye_contact import cli as cli_module
from eye_contact.cli import main
from eye_contact.io import decode_image

DEFAULT_CONFIG = ROOT / "configs" / "default.toml"
EXAMPLE_CONFIG = ROOT / "examples" / "custom_backend" / "config.toml"


def run_cli(args: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(args)
    return code, stdout.getvalue(), stderr.getvalue()


class CliTests(unittest.TestCase):
    def test_demo_then_correct_and_zero_strength(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sample = tmp_path / "sample.png"
            corrected = tmp_path / "corrected.png"
            passthrough = tmp_path / "passthrough.png"

            code, out, err = run_cli(
                ["demo", "--output", str(sample), "--gaze-offset", "-10"]
            )
            self.assertEqual(code, 0, err)
            self.assertTrue(sample.is_file())
            self.assertEqual(json.loads(out)["width"], 320)

            code, out, err = run_cli(
                [
                    "correct",
                    "--config",
                    str(DEFAULT_CONFIG),
                    "--input",
                    str(sample),
                    "--output",
                    str(corrected),
                    "--strength",
                    "1.0",
                ]
            )
            self.assertEqual(code, 0, err)
            summary = json.loads(out)
            self.assertEqual(summary["status"], "corrected")
            self.assertEqual(summary["backend"], "builtin")
            original = decode_image(sample.read_bytes())
            output = decode_image(corrected.read_bytes())
            self.assertEqual((output.width, output.height), (320, 400))
            self.assertFalse(np.array_equal(output.rgb, original.rgb))

            code, out, err = run_cli(
                [
                    "correct",
                    "--config",
                    str(DEFAULT_CONFIG),
                    "--input",
                    str(sample),
                    "--output",
                    str(passthrough),
                    "--strength",
                    "0",
                ]
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["status"], "passthrough")
            zero_out = decode_image(passthrough.read_bytes())
            self.assertTrue(np.array_equal(zero_out.rgb, original.rgb))

    def test_custom_backend_config_and_target_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sample = tmp_path / "sample.png"
            marked = tmp_path / "marked.png"
            run_cli(["demo", "--output", str(sample)])
            code, out, err = run_cli(
                [
                    "correct",
                    "--config",
                    str(EXAMPLE_CONFIG),
                    "--input",
                    str(sample),
                    "--output",
                    str(marked),
                    "--strength",
                    "0.8",
                ]
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["backend"], "marker")
            image = decode_image(marked.read_bytes())
            self.assertEqual(tuple(int(v) for v in image.rgb[0, 0]), (255, 0, 255))

            code, out, err = run_cli(
                ["backends", "--config", str(EXAMPLE_CONFIG)]
            )
            self.assertEqual(code, 0, err)
            names = {item["name"] for item in json.loads(out)}
            self.assertEqual(names, {"builtin", "marker"})

            corrected = tmp_path / "target.png"
            code, out, err = run_cli(
                [
                    "correct",
                    "--config",
                    str(DEFAULT_CONFIG),
                    "--input",
                    str(sample),
                    "--output",
                    str(corrected),
                    "--strength",
                    "0.6",
                    "--target-x",
                    "0.5",
                    "--target-y",
                    "0.45",
                ]
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["status"], "corrected")
            original = decode_image(sample.read_bytes())
            targeted = decode_image(corrected.read_bytes())
            self.assertFalse(np.array_equal(original.rgb, targeted.rgb))

    def test_installed_cli_ignores_config_in_current_working_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cwd = tmp_path / "untrusted-working-directory"
            hostile = cwd / "configs" / "default.toml"
            hostile.parent.mkdir(parents=True)
            hostile.write_text(
                '[app]\nbackend = "evil"\n'
                '[backends.evil]\nfactory = "builtin:ShouldNotLoad"\n',
                encoding="utf-8",
            )
            fake_installed_cli = (
                tmp_path
                / "install"
                / "Lib"
                / "site-packages"
                / "eye_contact"
                / "cli.py"
            )
            old_cwd = Path.cwd()
            try:
                import os

                os.chdir(cwd)
                with mock.patch.object(cli_module, "__file__", str(fake_installed_cli)):
                    config = cli_module._load_config(None)
            finally:
                os.chdir(old_cwd)
        self.assertEqual(config.backend, "builtin")
        self.assertEqual(tuple(config.backends), ("builtin",))
    def test_invalid_arguments_return_exit_code_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sample = tmp_path / "sample.png"
            run_cli(["demo", "--output", str(sample)])
            cases = [
                ["correct", "-i", str(sample), "-o", str(tmp_path / "a.png"), "--strength", "1.5"],
                ["correct", "-i", str(sample), "-o", str(tmp_path / "a.png"), "--target-x", "0.5"],
                ["correct", "-i", str(tmp_path / "missing.png"), "-o", str(tmp_path / "a.png")],
            ]
            for args in cases:
                with self.subTest(args=args):
                    code, _, err = run_cli(args)
                    self.assertEqual(code, 2)
                    self.assertIn("eye-contact: error:", err)


if __name__ == "__main__":
    unittest.main()
