"""Release gate for public-source hygiene and accidental local-data leaks.

The default run audits:

* every Git-governed working-tree file (tracked files plus non-ignored
  untracked files), and
* every file blob reachable from any local Git ref, including old commits.

Checks cover credentials, absolute home paths, private-key material, binary or
model artifacts, oversized files, and optional operator-supplied deny terms.
Deny terms live outside version control (for example in an ignored file under
``local/``), so the public audit script never needs to embed private names.

Usage:

    python tools/release_audit.py
    python tools/release_audit.py --tracked --deny-file local/private-terms.txt
    python tools/release_audit.py --no-history --json

The report never echoes a matched secret or deny term. Exit code 0 means no
findings; exit code 1 means the release gate failed.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAX_BYTES = 1024 * 1024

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
    ".pickle",
    ".npy",
    ".npz",
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".gif",
    ".webp",
    ".tif",
    ".tiff",
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".wav",
    ".mp3",
    ".zip",
    ".tar",
    ".gz",
    ".tgz",
    ".7z",
    ".rar",
    ".log",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".pem",
    ".key",
    ".p12",
    ".pfx",
}
FORBIDDEN_NAMES = {".env"}
TEXT_SUFFIXES = {
    "",
    ".py",
    ".pyi",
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
    ".html",
    ".css",
    ".js",
    ".ts",
    ".svg",
}
TEXT_NAMES = {".gitignore", ".gitattributes", ".editorconfig", "LICENSE", "Dockerfile"}

# Kept as assembled strings so this scanner does not match its own source.
GENERIC_PATTERNS: dict[str, re.Pattern[str]] = {
    "private-key": re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"
    ),
    "github-token": re.compile(
        r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"
    ),
    "aws-access-key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "slack-token": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    "api-secret-token": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "credential-assignment": re.compile(
        r"(?i)\b(?:api[_-]?key|secret|password|passwd|access[_-]?token|auth[_-]?token)"
        r"\s*[:=]\s*['\"][^'\"\s]{8,}['\"]"
    ),
    "windows-absolute-path": re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]"),
    "macos-home-path": re.compile(r"/" + r"Users/[^/\s]+/"),
    "linux-home-path": re.compile(r"/" + r"home/[^/\s]+/"),
    "email-address": re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),
}
SAFE_EMAIL_DOMAINS = (
    "example.com",
    "example.org",
    "example.net",
    "users.noreply.github.com",
    "noreply.github.com",
)


@dataclass(frozen=True)
class Finding:
    scope: str
    rule: str
    path: str
    location: str
    detail: str = ""


def _git(root: Path, *args: str, input_text: str | None = None) -> str:
    completed = subprocess.run(
        ["git", "-C", str(root), "-c", "core.quotePath=false", *args],
        input=input_text,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "git command failed")
    return completed.stdout


def _decode(data: bytes) -> str | None:
    if b"\x00" in data[:4096]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _is_text_candidate(path: str) -> bool:
    name = Path(path).name
    return Path(path).suffix.lower() in TEXT_SUFFIXES or name in TEXT_NAMES


def _load_deny_terms(paths: Iterable[Path]) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for path in paths:
        for number, raw in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            term = raw.strip()
            if not term or term.startswith("#"):
                continue
            if len(term) < 3:
                raise ValueError(
                    f"{path}:{number}: deny terms must have at least 3 characters"
                )
            folded = term.casefold()
            if folded not in seen:
                seen.add(folded)
                terms.append(term)
    return sorted(terms, key=lambda value: (-len(value), value.casefold()))


def _scan_text(
    *,
    scope: str,
    path: str,
    text: str,
    deny_terms: list[tuple[int, str]],
    location: str,
) -> list[Finding]:
    findings: list[Finding] = []
    seen_rules: set[str] = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        for rule, pattern in GENERIC_PATTERNS.items():
            for match in pattern.finditer(line):
                if rule == "email-address":
                    address = match.group(0).casefold()
                    domain = address.rsplit("@", 1)[-1]
                    if any(
                        domain == allowed or domain.endswith("." + allowed)
                        for allowed in SAFE_EMAIL_DOMAINS
                    ):
                        continue
                if rule in seen_rules:
                    continue
                seen_rules.add(rule)
                findings.append(
                    Finding(
                        scope=scope,
                        rule=f"generic:{rule}",
                        path=path,
                        location=f"{location}:{line_number}",
                    )
                )
                break
        folded = line.casefold()
        for index, term in deny_terms:
            if term in folded:
                findings.append(
                    Finding(
                        scope=scope,
                        rule=f"deny-term#{index}",
                        path=path,
                        location=f"{location}:{line_number}",
                    )
                )
                break
    return findings


def _scan_path(
    *,
    scope: str,
    path: str,
    size: int,
    text: str | None,
    deny_terms: list[tuple[int, str]],
    location: str,
) -> list[Finding]:
    findings: list[Finding] = []
    name = Path(path).name
    suffix = Path(path).suffix.lower()
    if suffix in FORBIDDEN_SUFFIXES or name in FORBIDDEN_NAMES or name.startswith(".env."):
        findings.append(
            Finding(scope, "forbidden-file-type", path, location, f"size={size}")
        )
    if size > DEFAULT_MAX_BYTES:
        findings.append(
            Finding(scope, "large-file", path, location, f"size={size}")
        )
    if text is not None:
        findings.extend(
            _scan_text(
                scope=scope,
                path=path,
                text=text,
                deny_terms=deny_terms,
                location=location,
            )
        )
    return findings


def audit_workspace(root: Path, deny_terms: list[tuple[int, str]]) -> tuple[int, list[Finding]]:
    raw = _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    paths = sorted({item for item in raw.split("\x00") if item})
    findings: list[Finding] = []
    checked = 0
    for relative in paths:
        absolute = root / relative
        if absolute.is_symlink():
            findings.append(
                Finding("workspace", "symlink", relative, "fs", "review target manually")
            )
            continue
        if not absolute.is_file():
            continue
        checked += 1
        data = absolute.read_bytes()
        findings.extend(
            _scan_path(
                scope="workspace",
                path=relative,
                size=len(data),
                text=_decode(data) if _is_text_candidate(relative) else None,
                deny_terms=deny_terms,
                location="worktree",
            )
        )
    return checked, findings


def audit_history(
    root: Path, deny_terms: list[tuple[int, str]]
) -> tuple[int, list[Finding]]:
    records = _git(root, "rev-list", "--objects", "--all").splitlines()
    entries: list[tuple[str, str]] = []
    for record in records:
        parts = record.split(" ", 1)
        if len(parts) == 2 and parts[1]:
            entries.append((parts[0], parts[1]))
    if not entries:
        return 0, []

    oids = sorted({oid for oid, _ in entries})
    batch = _git(
        root,
        "cat-file",
        "--batch-check=%(objectname) %(objecttype) %(objectsize)",
        input_text="\n".join(oids) + "\n",
    )
    metadata: dict[str, tuple[str, int]] = {}
    for line in batch.splitlines():
        oid, object_type, object_size = line.split()
        metadata[oid] = (object_type, int(object_size))

    findings: list[Finding] = []
    blob_paths: dict[str, list[str]] = {}
    for oid, path in entries:
        object_type, size = metadata.get(oid, ("", 0))
        if object_type == "commit":
            findings.append(
                Finding("history", "submodule-or-gitlink", path, oid, "gitlink entry")
            )
            continue
        if object_type != "blob":
            continue
        blob_paths.setdefault(oid, []).append(path)

    checked = 0
    for oid, paths in sorted(blob_paths.items()):
        size = metadata[oid][1]
        unique_paths = sorted(set(paths))
        candidate = any(_is_text_candidate(path) for path in unique_paths)
        text = None
        if candidate and size <= DEFAULT_MAX_BYTES:
            completed = subprocess.run(
                ["git", "-C", str(root), "cat-file", "blob", oid],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            if completed.returncode == 0:
                text = _decode(completed.stdout)
        checked += 1
        for path in unique_paths:
            findings.extend(
                _scan_path(
                    scope="history",
                    path=path,
                    size=size,
                    text=text,
                    deny_terms=deny_terms,
                    location=f"blob:{oid[:12]}",
                )
            )
    return checked, findings


def _dedupe(findings: Iterable[Finding]) -> list[Finding]:
    seen: set[tuple[str, str, str, str, str]] = set()
    result: list[Finding] = []
    for finding in findings:
        key = (
            finding.scope,
            finding.rule,
            finding.path,
            finding.location,
            finding.detail,
        )
        if key not in seen:
            seen.add(key)
            result.append(finding)
    return sorted(
        result,
        key=lambda item: (item.scope, item.path, item.location, item.rule),
    )


def run(
    root: Path = ROOT,
    *,
    tracked: bool = True,
    history: bool = True,
    deny_files: Iterable[Path] = (),
) -> dict:
    root = Path(root).resolve()
    # Worktrees and submodules use a .git file; let git validate the repository.
    _git(root, "rev-parse", "--git-dir")
    resolved_deny_files = [
        path if path.is_absolute() else root / path for path in deny_files
    ]
    raw_terms = _load_deny_terms(resolved_deny_files)
    indexed_terms = [(index, term.casefold()) for index, term in enumerate(raw_terms, start=1)]
    findings: list[Finding] = []
    workspace_files = 0
    history_blobs = 0
    if tracked:
        workspace_files, workspace_findings = audit_workspace(root, indexed_terms)
        findings.extend(workspace_findings)
    if history:
        history_blobs, history_findings = audit_history(root, indexed_terms)
        findings.extend(history_findings)
    findings = _dedupe(findings)
    return {
        "schema": 1,
        "ok": not findings,
        "scopes": {"workspace": tracked, "history": history},
        "workspace_files": workspace_files,
        "history_blobs": history_blobs,
        "deny_term_count": len(raw_terms),
        "finding_count": len(findings),
        "findings": [asdict(item) for item in findings],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tracked",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="audit tracked plus non-ignored untracked working-tree files",
    )
    parser.add_argument(
        "--history",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="audit every blob reachable from local Git refs",
    )
    parser.add_argument(
        "--deny-file",
        type=Path,
        action="append",
        default=[],
        help="UTF-8 newline-delimited local deny terms (ignored, never printed)",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON (default)")
    args = parser.parse_args(argv)
    try:
        report = run(
            ROOT,
            tracked=args.tracked,
            history=args.history,
            deny_files=args.deny_file,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"release_audit: error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["ok"]:
        print(
            f"release_audit: OK ({report['workspace_files']} workspace files, "
            f"{report['history_blobs']} history blobs, "
            f"{report['deny_term_count']} deny terms)",
            file=sys.stderr,
        )
        return 0
    print(
        f"release_audit: FAILED ({report['finding_count']} findings)",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
