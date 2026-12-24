from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from tests._support import ROOT

from tools.gaze_train import GazeTrainError, load_config
from tools.gaze_train import __main__ as gaze_main
from tools.gaze_train import device, engine, evaluate


class FakeDevice:
    def __init__(self, kind: str = "xpu", index: int | None = 0) -> None:
        self.type = kind
        self.index = index

    def __repr__(self) -> str:
        return f"device(type={self.type!r}, index={self.index!r})"


class FakeTensor:
    def __init__(
        self,
        value,
        dev: FakeDevice,
        *,
        ndim: int | None = None,
        finite: bool = True,
    ) -> None:
        self.value = value
        self.device = dev
        if ndim is None:
            ndim = 0 if not isinstance(value, (list, tuple)) else 1
        self.ndim = ndim
        self.finite = finite

    def __matmul__(self, other):
        result = [
            [
                sum(self.value[i][k] * other.value[k][j] for k in range(2))
                for j in range(2)
            ]
            for i in range(2)
        ]
        return FakeTensor(result, self.device)

    def sum(self):
        if isinstance(self.value, list):
            total = 0.0
            for row in self.value:
                total += sum(row)
            return FakeTensor(total, self.device)
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def item(self):
        return self.value

    def all(self):
        return self


class FakeXpu:
    def __init__(self, fake) -> None:
        self.fake = fake
        self.synchronized: list[object] = []

    def is_available(self) -> bool:
        if self.fake.fail_with is not None:
            raise RuntimeError(self.fake.fail_with)
        return self.fake.available

    def device_count(self) -> int:
        return self.fake.count

    def get_device_name(self, index: int) -> str:
        names = self.fake.names
        return names[index] if index < len(names) else ""

    def get_device_properties(self, index: int):
        return types.SimpleNamespace(name=self.get_device_name(index))

    def synchronize(self, dev=None) -> None:
        self.synchronized.append(dev)


class FakeTorch:
    def __init__(
        self,
        *,
        torch_version: str = "2.11.0+xpu",
        version_xpu: str | None = "2.11.0+xpu",
        available: bool = True,
        count: int = 1,
        names: list[str] | None = None,
        device_result: FakeDevice | None = None,
        fail_with: str | None = None,
    ) -> None:
        self.__version__ = torch_version
        self.version = types.SimpleNamespace(xpu=version_xpu)
        self.available = available
        self.count = count
        self.names = names or ["Intel(R) Arc(TM) Graphics"]
        self.fail_with = fail_with
        self.float32 = "float32"
        self.xpu = FakeXpu(self)
        self._device_result = device_result
        self.load_calls: list[dict] = []
        self.load_result = None
        self.load_error: Exception | None = None

    def device(self, spec: str) -> FakeDevice:
        if self._device_result is not None:
            return self._device_result
        kind, index = spec.split(":")
        return FakeDevice(kind, int(index))

    def tensor(self, data, dtype=None, device=None) -> FakeTensor:
        return FakeTensor(data, device)

    def isfinite(self, tensor) -> FakeTensor:
        return FakeTensor(bool(getattr(tensor, "finite", True)), tensor.device)

    def load(self, path, **kwargs):
        self.load_calls.append({"path": path, **kwargs})
        if self.load_error is not None:
            raise self.load_error
        return self.load_result

    @staticmethod
    def is_tensor(value) -> bool:
        return isinstance(value, FakeTensor)


def fake_cpu_torch() -> FakeTorch:
    return FakeTorch(torch_version="2.11.0+cpu", version_xpu=None, available=False, count=0)


def fake_xpu_torch() -> FakeTorch:
    return FakeTorch(
        count=2,
        names=["Intel(R) Arc(TM) Graphics", "Intel(R) Arc(TM) Graphics"],
    )


class DeviceGuardTests(unittest.TestCase):
    def test_parse_device_spec_only_accepts_exact_xpu_index(self) -> None:
        self.assertEqual(device.parse_device_spec("xpu:0"), 0)
        self.assertEqual(device.parse_device_spec("xpu:12"), 12)
        for invalid in [
            "cpu",
            "cuda:0",
            "xpu",
            "xpu:",
            "xpu:-1",
            "xpu:01",
            "XPU:0",
            "xpu:a",
            "xpu:0\n",
            "xpu:0 ",
            "xpu:0\nx",
            "",
            0,
            None,
        ]:
            with self.subTest(spec=invalid):
                with self.assertRaises(device.DeviceError):
                    device.parse_device_spec(invalid)

    def test_check_xpu_rejects_cpu_build_unavailable_range_and_non_intel(self) -> None:
        with self.assertRaises(device.DeviceError) as ctx:
            device.check_xpu(fake_cpu_torch(), "xpu:0")
        self.assertIn("XPU 构建", str(ctx.exception))
        self.assertIn("requirements-xpu.txt", str(ctx.exception))
        with self.assertRaises(device.DeviceError):
            device.check_xpu(FakeTorch(available=False), "xpu:0")
        with self.assertRaises(device.DeviceError):
            device.check_xpu(FakeTorch(count=0, names=[]), "xpu:0")
        with self.assertRaises(device.DeviceError) as ctx:
            device.check_xpu(FakeTorch(count=1), "xpu:1")
        self.assertIn("越界", str(ctx.exception))
        with self.assertRaises(device.DeviceError) as ctx:
            device.check_xpu(
                FakeTorch(names=["NVIDIA GeForce RTX"]), "xpu:0"
            )
        self.assertIn("Intel", str(ctx.exception))
        with self.subTest(name="substring arc"):
            with self.assertRaises(device.DeviceError) as ctx:
                device.check_xpu(FakeTorch(names=["Search"]), "xpu:0")
            self.assertIn("Intel", str(ctx.exception))
        with self.assertRaises(device.DeviceError):
            device.check_xpu(FakeTorch(count=1, fail_with="driver boom"), "xpu:0")

    def test_check_xpu_device_mismatch_and_selection_fields(self) -> None:
        fake = fake_xpu_torch()
        selection = device.check_xpu(fake, "xpu:1")
        self.assertEqual(selection.index, 1)
        self.assertEqual(selection.device_count, 2)
        self.assertIn("Intel", selection.name)
        self.assertEqual(selection.torch_version, "2.11.0+xpu")
        with self.assertRaises(device.DeviceError):
            device.check_xpu(
                FakeTorch(device_result=FakeDevice("cpu", None)), "xpu:0"
            )
        with self.assertRaises(device.DeviceError):
            device.check_xpu(
                FakeTorch(device_result=FakeDevice("xpu", 1)), "xpu:0"
            )

    def test_probe_synchronises_and_reports_known_compute(self) -> None:
        fake = fake_xpu_torch()
        report = device.probe_device(fake, "xpu:0")
        self.assertTrue(report["sync_compute"]["passed"])
        self.assertAlmostEqual(report["sync_compute"]["actual"], 134.0)
        self.assertEqual(report["device"], "xpu:0")
        self.assertEqual(report["device_index"], 0)
        self.assertIn("Intel", report["device_name"])
        self.assertEqual(report["torch_version"], "2.11.0+xpu")
        self.assertEqual(len(fake.xpu.synchronized), 1)

    def test_tensor_model_and_optimizer_device_checks(self) -> None:
        fake = fake_xpu_torch()
        selection = device.check_xpu(fake, "xpu:0")
        good = FakeTensor(1.0, FakeDevice("xpu", 0))
        wrong_index = FakeTensor(1.0, FakeDevice("xpu", 1))
        cpu_tensor = FakeTensor(1.0, FakeDevice("cpu", None))
        device.assert_tensor_on_device(fake, good, selection.device, "good")
        for bad in (wrong_index, cpu_tensor):
            with self.assertRaises(device.DeviceError):
                device.assert_tensor_on_device(fake, bad, selection.device, "bad")

        class FakeModel:
            def named_parameters(self):
                return [("w", good)]

            def named_buffers(self):
                return [("b", good)]

        self.assertEqual(
            device.assert_model_on_device(fake, FakeModel(), selection.device), 2
        )

        class EmptyModel:
            def named_parameters(self):
                return []

            def named_buffers(self):
                return []

        with self.assertRaises(device.DeviceError):
            device.assert_model_on_device(fake, EmptyModel(), selection.device)

        class FakeOptimizer:
            def __init__(self, state):
                self.state = state

        self.assertEqual(
            device.assert_optimizer_on_device(
                fake,
                FakeOptimizer({"p": {"exp_avg": good}}),
                selection.device,
                require_state=True,
            ),
            1,
        )
        cpu_step = FakeTensor(1.0, FakeDevice("cpu", None))
        self.assertEqual(
            device.assert_optimizer_on_device(
                fake,
                FakeOptimizer({"p": {"exp_avg": good, "step": cpu_step}}),
                selection.device,
                require_state=True,
            ),
            2,
        )
        with self.assertRaises(device.DeviceError):
            device.assert_optimizer_on_device(
                fake,
                FakeOptimizer(
                    {
                        "p": {
                            "exp_avg": good,
                            "step": FakeTensor([1.0], FakeDevice("cpu", None)),
                        }
                    }
                ),
                selection.device,
                require_state=True,
            )
        with self.assertRaises(device.DeviceError):
            device.assert_optimizer_on_device(
                fake,
                FakeOptimizer({"p": {"exp_avg": good, "momentum": cpu_step}}),
                selection.device,
                require_state=True,
            )
        with self.assertRaises(device.DeviceError):
            device.assert_optimizer_on_device(
                fake,
                FakeOptimizer(
                    {
                        "p": {
                            "exp_avg": good,
                            "step": FakeTensor(
                                1.0, FakeDevice("cpu", None), finite=False
                            ),
                        }
                    }
                ),
                selection.device,
                require_state=True,
            )
        with self.assertRaises(device.DeviceError):
            device.assert_optimizer_on_device(
                fake,
                FakeOptimizer({"p": {"exp_avg": cpu_tensor}}),
                selection.device,
                require_state=True,
            )
        with self.assertRaises(device.DeviceError):
            device.assert_optimizer_on_device(
                fake, FakeOptimizer({}), selection.device, require_state=True
            )

    def test_load_torch_missing_has_actionable_error(self) -> None:
        with mock.patch.dict(sys.modules, {"torch": None}):
            with self.assertRaises(device.DeviceError) as ctx:
                device.load_torch()
        self.assertIn("requirements-xpu.txt", str(ctx.exception))

    def test_shared_guard_blocks_dry_run_train_and_evaluate_before_io(self) -> None:
        config = load_config()
        cpu = fake_cpu_torch()
        with tempfile.TemporaryDirectory() as tmp:
            missing_pairs = Path(tmp) / "missing.jsonl"
            with self.assertRaises(device.DeviceError):
                engine.run_dry_run(
                    missing_pairs, config, "xpu:0", torch_module=cpu
                )
            with self.assertRaises(device.DeviceError):
                engine.run_train(
                    missing_pairs,
                    "guard-should-not-create",
                    config,
                    "xpu:0",
                    confirm_train=True,
                    torch_module=cpu,
                )
            with self.assertRaises(GazeTrainError) as ctx:
                engine.run_train(
                    missing_pairs,
                    "guard-should-not-create",
                    config,
                    "xpu:0",
                    torch_module=cpu,
                )
            self.assertIn("confirm_train", str(ctx.exception))
            with self.assertRaises(device.DeviceError):
                evaluate.run_evaluate(
                    missing_pairs,
                    Path(tmp) / "best.pt",
                    "test",
                    config,
                    "xpu:0",
                    torch_module=cpu,
                )
        self.assertFalse((ROOT / "local" / "gaze" / "runs" / "guard-should-not-create").exists())


class CliGuardTests(unittest.TestCase):
    def test_requirements_xpu_pins_single_official_index(self) -> None:
        text = (
            ROOT / "tools" / "gaze_train" / "requirements-xpu.txt"
        ).read_text(encoding="utf-8")
        self.assertIn("--index-url https://download.pytorch.org/whl/xpu", text)
        self.assertNotIn("--extra-index-url", text)
        self.assertIn("torch==2.11.0+xpu", text)

    def test_help_and_prepare_never_import_torch(self) -> None:
        script = (
            "import builtins, sys\n"
            "sys.path.insert(0, 'src')\n"
            "real_import = builtins.__import__\n"
            "def guard(name, *args, **kwargs):\n"
            "    if name == 'torch' or name.startswith('torch.'):\n"
            "        raise ImportError('torch must not be imported here')\n"
            "    return real_import(name, *args, **kwargs)\n"
            "builtins.__import__ = guard\n"
            "import tools.gaze_train\n"
            "import eye_contact\n"
            "from tools.gaze_train.__main__ import main\n"
            "raise SystemExit(main(sys.argv[1:]))\n"
        )
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        help_result = subprocess.run(
            [sys.executable, "-c", script, "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
        )
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        for command in ("probe", "prepare", "dry-run", "train", "evaluate"):
            self.assertIn(command, help_result.stdout)
        empty_result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
        )
        self.assertEqual(empty_result.returncode, 0, empty_result.stderr)
        self.assertIn("usage:", empty_result.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "smoke"
            prep = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    script,
                    "prepare",
                    "--synthetic",
                    "--subjects",
                    "3",
                    "--seed",
                    "17",
                    "--out",
                    str(out),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
            )
            self.assertEqual(prep.returncode, 0, prep.stderr)
            self.assertTrue((out / "pairs.jsonl").is_file())
            self.assertIn('"pairs": 18', prep.stdout)

    def test_probe_command_rejects_cpu_build_and_bad_spec(self) -> None:
        stderr = io.StringIO()
        with mock.patch.object(device, "load_torch", return_value=fake_cpu_torch()):
            with contextlib.redirect_stderr(stderr):
                code = gaze_main.main(["probe", "--device", "xpu:0"])
        self.assertNotEqual(code, 0)
        self.assertIn("XPU 构建", stderr.getvalue())
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = gaze_main.main(["probe", "--device", "cpu"])
        self.assertNotEqual(code, 0)
        self.assertIn("xpu:N", stderr.getvalue())

    def test_invalid_device_spec_is_rejected_before_loading_torch(self) -> None:
        commands = [
            ["probe", "--device", "cpu"],
            ["dry-run", "--pairs", "missing.jsonl", "--device", "cpu"],
            [
                "train",
                "--pairs",
                "missing.jsonl",
                "--run-id",
                "invalid-device-noop",
                "--confirm-train",
                "--device",
                "cpu",
            ],
            [
                "evaluate",
                "--pairs",
                "missing.jsonl",
                "--checkpoint",
                "missing.pt",
                "--split",
                "test",
                "--device",
                "cpu",
            ],
        ]
        with mock.patch.object(
            device, "load_torch", side_effect=AssertionError("torch must not load")
        ):
            for argv in commands:
                with self.subTest(command=argv[0]):
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr):
                        code = gaze_main.main(argv)
                    self.assertNotEqual(code, 0)
                    self.assertIn("xpu:N", stderr.getvalue())

    def test_train_requires_exact_confirm_flag_and_blocks_abbreviations(self) -> None:
        called: list[bool] = []

        def sentinel(args, config):
            called.append(True)
            return 0

        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "override.toml"
            defaults_text = (
                ROOT / "tools" / "gaze_train" / "defaults.toml"
            ).read_text(encoding="utf-8")
            config_path.write_text(
                defaults_text.replace("schema = 1", "schema = 1\nconfirm_train = true"),
                encoding="utf-8",
            )
            with mock.patch.dict(gaze_main.HANDLERS, {"train": sentinel}):
                for extra in ([], ["--resume", "local/gaze/runs/demo/last.pt"]):
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr):
                        code = gaze_main.main(
                            [
                                "train",
                                "--pairs",
                                "pairs.jsonl",
                                "--run-id",
                                "demo",
                                "--config",
                                str(config_path),
                                *extra,
                            ]
                        )
                    self.assertNotEqual(code, 0)
                    self.assertIn("--confirm-train", stderr.getvalue())
                with mock.patch.dict(
                    os.environ, {"GAZE_TRAIN_CONFIRM": "1", "CONFIRM_TRAIN": "1"}
                ):
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr):
                        code = gaze_main.main(
                            [
                                "train",
                                "--pairs",
                                "pairs.jsonl",
                                "--run-id",
                                "demo",
                            ]
                        )
                self.assertNotEqual(code, 0)
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    code = gaze_main.main(
                        [
                            "train",
                            "--pairs",
                            "pairs.jsonl",
                            "--run-id",
                            "demo",
                            "--conf",
                        ]
                    )
                self.assertNotEqual(code, 0)
                self.assertEqual(called, [])
                code = gaze_main.main(
                    [
                        "train",
                        "--pairs",
                        "pairs.jsonl",
                        "--run-id",
                        "demo",
                        "--confirm-train",
                    ]
                )
                self.assertEqual(code, 0)
        self.assertEqual(called, [True])


if __name__ == "__main__":
    unittest.main()
