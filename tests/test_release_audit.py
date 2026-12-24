from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests._support import ROOT

from tools.release_audit import run


@unittest.skipUnless(shutil.which("git"), "git executable is required")
class ReleaseAuditTests(unittest.TestCase):
    def _git(self, root: Path, *args: str) -> None:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if completed.returncode != 0:
            raise AssertionError(completed.stderr)

    def _init_repo(self, root: Path) -> None:
        self._git(root, "init", "-q")
        self._git(root, "config", "user.name", "test")
        self._git(root, "config", "user.email", "test@example.com")
        (root / ".gitignore").write_text("local/\n", encoding="utf-8")
        (root / "README.txt").write_text("public baseline\n", encoding="utf-8")
        self._git(root, "add", "-A")
        self._git(root, "commit", "-q", "-m", "initial")

    def test_current_repository_contains_no_generic_findings(self) -> None:
        report = run(ROOT, tracked=True, history=True)
        self.assertTrue(report["ok"], report)
        self.assertGreaterEqual(report["workspace_files"], 60)
        self.assertGreaterEqual(report["history_blobs"], 1)

    def test_private_workspace_is_ignored_but_history_leak_is_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            self._init_repo(root)
            term = "private-project-" + "cobalt"
            fake_token = "ghp_" + "A" * 36
            leak = root / "notes.txt"
            leak.write_text(f"target={term}\n{fake_token}\n", encoding="utf-8")
            self._git(root, "add", "-A")
            self._git(root, "commit", "-q", "-m", "add local notes")
            leak.unlink()
            self._git(root, "add", "-A")
            self._git(root, "commit", "-q", "-m", "remove local notes")

            private_dir = root / "local"
            private_dir.mkdir()
            (private_dir / "private.txt").write_text(
                f"ignored {term}\n", encoding="utf-8"
            )
            deny_file = Path(tmp) / "deny.txt"
            deny_file.write_text(f"# terms\n{term}\n", encoding="utf-8")

            workspace = run(root, tracked=True, history=False, deny_files=[deny_file])
            self.assertTrue(workspace["ok"], workspace)
            self.assertGreaterEqual(workspace["deny_term_count"], 1)

            historical = run(root, tracked=False, history=True, deny_files=[deny_file])
            self.assertFalse(historical["ok"])
            rules = {item["rule"] for item in historical["findings"]}
            self.assertIn("deny-term#1", rules)
            self.assertIn("generic:github-token", rules)
            self.assertEqual(
                {item["path"] for item in historical["findings"]}, {"notes.txt"}
            )
            rendered = json.dumps(historical, ensure_ascii=False)
            self.assertNotIn(term, rendered)
            self.assertNotIn(fake_token, rendered)

    def test_absolute_home_path_and_forbidden_artifact_are_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            self._init_repo(root)
            (root / "notes.txt").write_text(
                "source=" + "C:" + "\\" + "Users\\private\\image.png\n",
                encoding="utf-8",
            )
            (root / "weights.pt").write_bytes(b"not really a checkpoint")
            report = run(root, tracked=True, history=False)
            self.assertFalse(report["ok"])
            rules = {item["rule"] for item in report["findings"]}
            self.assertIn("generic:windows-absolute-path", rules)
            self.assertIn("forbidden-file-type", rules)
            rendered = json.dumps(report, ensure_ascii=False)
            self.assertNotIn("private\\image", rendered)


if __name__ == "__main__":
    unittest.main()
