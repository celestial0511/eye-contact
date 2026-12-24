from __future__ import annotations

import re
import tomllib
import unittest
from pathlib import Path

from tests._support import ROOT

IGNORED_DIRS = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".git",
    ".venv",
    ".venv-smoke",
    "venv",
    "build",
    "dist",
    "local",
    "out",
    "outputs",
    "htmlcov",
}
TEXT_SUFFIXES = {
    ".py",
    ".toml",
    ".md",
    ".txt",
    ".cfg",
    ".ini",
    ".yml",
    ".yaml",
    ".json",
    ".ps1",
    ".bat",
    ".cmd",
    ".sh",
}
FORBIDDEN_SUFFIXES = {
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".pyd",
    ".onnx",
    ".task",
    ".tflite",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".bin",
    ".pkl",
    ".npy",
    ".npz",
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".gif",
    ".webp",
    ".mp4",
    ".zip",
    ".tar",
    ".gz",
    ".7z",
    ".log",
    ".db",
    ".sqlite",
    ".env",
    ".pem",
    ".key",
}
ABSOLUTE_PATH_RE = re.compile(
    r"(?<![A-Za-z])[A-Za-z]:\\|/" + "home/|/" + "Users/"
)
SECRET_RE = re.compile(
    r"(?i)(api[_-]?key|secret|password|passwd|access[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{8,}"
)


def iter_release_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if any(part in IGNORED_DIRS for part in relative.parts):
            continue
        if any(part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.suffix == ".pyc":
            continue
        files.append(path)
    return files


class ReleaseTests(unittest.TestCase):
    def test_required_files_exist(self) -> None:
        required = [
            "pyproject.toml",
            ".gitignore",
            "README.md",
            "LICENSE",
            "THIRD_PARTY_NOTICES.md",
            "configs/default.toml",
            "models/manifest.toml",
            "docs/backend.md",
            "docs/external-backends.md",
            "docs/ai-reverse-engineering.md",
            "docs/training.md",
            "CONTRIBUTING.md",
            "SECURITY.md",
            ".gitattributes",
            "MANIFEST.in",
            "ci/github-actions.yml",
            "tools/__init__.py",
            "tools/compat_check.py",
            "tools/release_audit.py",
            "tools/live_service.py",
            "examples/__init__.py",
            "examples/custom_backend/__init__.py",
            "examples/custom_backend/backend.py",
            "examples/custom_backend/config.toml",
            "examples/custom_backend/README.md",
            "src/eye_contact/__init__.py",
            "src/eye_contact/contracts.py",
            "src/eye_contact/config.py",
            "src/eye_contact/pipeline.py",
            "src/eye_contact/geometry.py",
            "src/eye_contact/detector.py",
            "src/eye_contact/io.py",
            "src/eye_contact/registry.py",
            "src/eye_contact/service.py",
            "src/eye_contact/cli.py",
            "src/eye_contact/__main__.py",
            "src/eye_contact/demo.py",
            "src/eye_contact/backends/__init__.py",
            "src/eye_contact/backends/builtin.py",
            "src/eye_contact/live.py",
            "tests/test_contract.py",
            "tests/test_builtin.py",
            "tests/test_backends.py",
            "tests/test_service.py",
            "tests/test_cli.py",
            "tests/test_release.py",
            "tests/test_compat_tool.py",
            "tests/test_release_audit.py",
            "tests/test_live_service.py",
        ]
        for relative in required:
            with self.subTest(relative=relative):
                self.assertTrue((ROOT / relative).is_file(), relative)

    def test_no_forbidden_or_large_artifacts(self) -> None:
        for path in iter_release_files():
            relative = path.relative_to(ROOT).as_posix()
            with self.subTest(file=relative):
                self.assertNotIn(path.suffix.lower(), FORBIDDEN_SUFFIXES)
                self.assertNotEqual(path.name, ".env")
                self.assertNotIn(".local.", path.name)
                self.assertLess(path.stat().st_size, 512 * 1024, "unexpected large file")

    def test_text_files_have_no_absolute_paths_or_secrets(self) -> None:
        for path in iter_release_files():
            if path.suffix.lower() not in TEXT_SUFFIXES and path.name != ".gitignore":
                continue
            relative = path.relative_to(ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            with self.subTest(file=relative):
                self.assertIsNone(ABSOLUTE_PATH_RE.search(text), "absolute path found")
                self.assertIsNone(SECRET_RE.search(text), "secret-like value found")

    def test_readme_and_license_and_notices_content(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for phrase in [
            "pip install",
            "eye-contact correct",
            "eye-contact serve",
            "eye-contact demo",
            "docs/backend.md",
            "docs/external-backends.md",
            "docs/ai-reverse-engineering.md",
            "隐私与安全",
            "免责声明",
            "MIT License",
        ]:
            self.assertIn(phrase, readme)
        self.assertGreaterEqual(readme.count("\n## "), 6)
        license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertTrue(license_text.startswith("MIT License"))
        self.assertIn("Copyright (c) 2026 Royhu", license_text)
        self.assertNotIn("eye-contact contributors", license_text)
        notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        self.assertIn("NumPy", notices)
        self.assertIn("Pillow", notices)
        self.assertIn("pytest", notices)

    def test_toml_files_parse_and_versions_align(self) -> None:
        with (ROOT / "pyproject.toml").open("rb") as handle:
            pyproject = tomllib.load(handle)
        self.assertEqual(pyproject["project"]["name"], "eye-contact")
        self.assertEqual(pyproject["project"]["authors"], [{"name": "Royhu"}])
        self.assertEqual(
            pyproject["project"]["scripts"]["eye-contact"],
            "eye_contact.cli:main",
        )
        self.assertEqual(
            pyproject["project"]["scripts"]["eye-contact-live"],
            "eye_contact.live:main",
        )
        self.assertIn("numpy", " ".join(pyproject["project"]["dependencies"]))
        self.assertIn("Pillow", " ".join(pyproject["project"]["dependencies"]))
        self.assertTrue(
            any(item.startswith("build") for item in pyproject["project"]["optional-dependencies"]["dev"])
        )

        with (ROOT / "configs" / "default.toml").open("rb") as handle:
            default_config = tomllib.load(handle)
        self.assertEqual(default_config["app"]["backend"], "builtin")
        self.assertEqual(default_config["service"]["host"], "127.0.0.1")
        with (ROOT / "examples" / "custom_backend" / "config.toml").open("rb") as handle:
            example_config = tomllib.load(handle)
        self.assertIn("marker", example_config["backends"])
        self.assertEqual(example_config["app"]["backend"], "marker")
        with (ROOT / "models" / "manifest.toml").open("rb") as handle:
            manifest = tomllib.load(handle)
        self.assertEqual(manifest["schema"], 1)
        self.assertGreaterEqual(len(manifest["resources"]), 1)
        for resource in manifest["resources"]:
            self.assertIn("license", resource)
            self.assertIn("redistributed", resource)

        import eye_contact

        self.assertEqual(eye_contact.__version__, pyproject["project"]["version"])

    def test_expected_source_layout_not_flat_scripts(self) -> None:
        py_files = [
            path
            for path in iter_release_files()
            if path.suffix == ".py" and "src" in path.relative_to(ROOT).parts
        ]
        self.assertGreaterEqual(len(py_files), 10)
        top_level_scripts = [
            path
            for path in ROOT.iterdir()
            if path.is_file() and path.suffix == ".py"
        ]
        self.assertEqual(top_level_scripts, [])

    def test_relative_markdown_links_exist(self) -> None:
        link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
        for path in iter_release_files():
            if path.suffix.lower() != ".md":
                continue
            text = path.read_text(encoding="utf-8")
            for target in link_re.findall(text):
                target = target.strip()
                if target.startswith(("http://", "https://", "#", "mailto:")):
                    continue
                target = target.split("#", 1)[0]
                if not target:
                    continue
                resolved = (path.parent / target).resolve()
                with self.subTest(file=path.relative_to(ROOT).as_posix(), target=target):
                    self.assertTrue(resolved.exists(), f"missing link target: {target}")


if __name__ == "__main__":
    unittest.main()
