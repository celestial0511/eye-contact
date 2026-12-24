from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests._support import ROOT, solid_frame

from eye_contact.config import AppConfig, DEFAULT_CONFIG_MAPPING, default_config
from eye_contact.contracts import (
    BackendNotFoundError,
    BackendUnavailableError,
    ContractError,
    CorrectionRequest,
)
from eye_contact.demo import make_synthetic_portrait
from eye_contact.pipeline import Pipeline
from eye_contact.registry import BackendRegistry

EXAMPLE_CONFIG = ROOT / "examples" / "custom_backend" / "config.toml"
DEFAULT_CONFIG = ROOT / "configs" / "default.toml"


class ConfigAndRegistryTests(unittest.TestCase):
    def test_default_config_file_matches_builtin_defaults(self) -> None:
        loaded = AppConfig.from_file(DEFAULT_CONFIG)
        baseline = default_config()
        self.assertEqual(loaded.backend, baseline.backend)
        self.assertEqual(loaded.default_strength, baseline.default_strength)
        self.assertEqual(loaded.service, baseline.service)
        self.assertEqual(set(loaded.backends), set(baseline.backends))
        self.assertEqual(
            loaded.backends["builtin"].factory,
            "eye_contact.backends.builtin:BuiltinBackend",
        )
        self.assertTrue(loaded.resource_dir.is_dir())
        self.assertEqual(loaded.resource_dir, (ROOT / "models").resolve())

    def test_example_config_resolves_custom_backend_and_paths(self) -> None:
        config = AppConfig.from_file(EXAMPLE_CONFIG)
        self.assertEqual(config.backend, "marker")
        self.assertEqual(config.default_strength, 0.8)
        self.assertEqual(config.service.port, 8081)
        self.assertEqual(
            config.backends["marker"].factory,
            "examples.custom_backend.backend:MarkerBackend",
        )
        self.assertEqual(config.backends["marker"].extra_sys_path, ("../..",))
        self.assertEqual(config.resource_dir, (ROOT / "models").resolve())
        with self.assertRaises(BackendNotFoundError):
            config.with_backend("missing")

    def test_registry_creates_example_backend_and_switches_by_config_only(self) -> None:
        config = AppConfig.from_file(EXAMPLE_CONFIG)
        registry = BackendRegistry(config)
        self.assertEqual(registry.names(), ("builtin", "marker"))
        frame = solid_frame(80, 60, color=(120, 130, 140))
        marker = registry.create()
        try:
            self.assertEqual(marker.name, "marker")
            self.assertTrue(marker.loaded)
            self.assertEqual(marker.resource_dir, (ROOT / "models").resolve())
            result = Pipeline(marker, default_strength=config.default_strength).run(
                frame, CorrectionRequest(strength=0.8)
            )
        finally:
            marker.close()
        self.assertEqual(result.status, "corrected")
        self.assertEqual(tuple(int(v) for v in result.frame.rgb[0, 0]), (255, 0, 255))
        self.assertEqual(result.metadata.get("backend"), "marker")
        self.assertFalse(np.array_equal(result.frame.rgb, frame.rgb))

        builtin_config = config.with_backend("builtin")
        builtin = BackendRegistry(builtin_config).create()
        try:
            self.assertEqual(builtin.name, "builtin")
            portrait = make_synthetic_portrait(gaze_offset=-10)
            result2 = Pipeline(builtin, default_strength=builtin_config.default_strength).run(
                portrait, CorrectionRequest(strength=0.8)
            )
        finally:
            builtin.close()
        self.assertEqual(result2.status, "corrected")
        self.assertEqual(result2.metadata.get("mode"), "heuristic")
        self.assertNotEqual(
            tuple(int(v) for v in result2.frame.rgb[0, 0]), (255, 0, 255)
        )

    def test_zero_strength_short_circuits_custom_backend(self) -> None:
        config = AppConfig.from_file(EXAMPLE_CONFIG)
        backend = BackendRegistry(config).create()
        try:
            frame = solid_frame(40, 30)
            result = Pipeline(backend).run(
                frame, CorrectionRequest(strength=0.0)
            )
        finally:
            backend.close()
        self.assertEqual(result.status, "passthrough")
        self.assertTrue(np.array_equal(result.frame.rgb, frame.rgb))
        self.assertNotEqual(tuple(int(v) for v in result.frame.rgb[0, 0]), (255, 0, 255))

    def test_invalid_config_entries_are_rejected(self) -> None:
        with self.assertRaises(BackendNotFoundError):
            AppConfig.from_mapping({"app": {"backend": "missing"}})
        with self.assertRaises(ContractError):
            AppConfig.from_mapping({"app": {"default_strength": 1.5}})
        with self.assertRaises(ContractError):
            AppConfig.from_mapping(
                {
                    "backends": {
                        "broken": {"factory": "no_colon_here"},
                    }
                }
            )
        with self.assertRaises(ContractError):
            AppConfig.from_mapping({"service": {"port": 99999}})
        with self.assertRaises(ContractError):
            AppConfig.from_mapping({"service": {"max_upload_bytes": 0}})
        with self.assertRaises(ContractError):
            AppConfig.from_mapping({"backends": {"x": {"factory": "a:b", "extra_sys_path": "nope"}}})

    def test_registry_failures_are_wrapped_and_resources_released(self) -> None:
        config = AppConfig.from_mapping(
            {
                "app": {"backend": "x"},
                "backends": {"x": {"factory": "tests._support:NotABackend"}},
            }
        )
        with self.assertRaises(BackendUnavailableError):
            BackendRegistry(config).create()

        config_missing = AppConfig.from_mapping(
            {
                "app": {"backend": "x"},
                "backends": {"x": {"factory": "no_such_module_xyz:Thing"}},
            }
        )
        with self.assertRaises(BackendUnavailableError):
            BackendRegistry(config_missing).create()

        from tests._support import FailingLoadBackend

        FailingLoadBackend.closed = False
        config_fail = AppConfig.from_mapping(
            {
                "app": {"backend": "x"},
                "backends": {"x": {"factory": "tests._support:FailingLoadBackend"}},
            }
        )
        with self.assertRaises(BackendUnavailableError):
            BackendRegistry(config_fail).create()
        self.assertTrue(FailingLoadBackend.closed)

        with tempfile.TemporaryDirectory() as tmp:
            config_path = AppConfig.from_mapping(
                {
                    "app": {"backend": "x"},
                    "backends": {
                        "x": {
                            "factory": "tests._support:RecordingBackend",
                            "extra_sys_path": [str(Path(tmp) / "missing")],
                        }
                    },
                },
                config_path=Path(tmp) / "config.toml",
            )
            with self.assertRaises(BackendUnavailableError):
                BackendRegistry(config_path).create()

        with self.assertRaises(BackendNotFoundError):
            BackendRegistry(default_config()).create("missing")

    def test_registry_passes_resource_dir_and_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = AppConfig.from_mapping(
                {
                    "app": {
                        "backend": "rec",
                        "resource_dir": "res",
                    },
                    "backends": {
                        "rec": {
                            "factory": "tests._support:RecordingBackend",
                            "options": {"gamma": 3},
                        }
                    },
                },
                base_dir=Path(tmp),
            )
            backend = BackendRegistry(config).create()
            try:
                self.assertEqual(backend.resource_dir, (Path(tmp) / "res").resolve())
                self.assertEqual(backend.options, {"gamma": 3})
            finally:
                backend.close()

    def test_default_mapping_is_valid(self) -> None:
        config = AppConfig.from_mapping(DEFAULT_CONFIG_MAPPING)
        self.assertEqual(config.backend, "builtin")
        self.assertIsNone(config.resource_dir)


if __name__ == "__main__":
    unittest.main()
