"""End-to-end smoke check for a configured Backend through the real HTTP service.

This tool is backend-neutral. It starts the configured service on an ephemeral
loopback port, calls GET /health and POST /correct with one local image, decodes
the returned PNG, and reports measurable pixel changes. It never uploads data.

Public builtin smoke check using the bundled configuration:

    eye-contact demo --output out/sample.png --gaze-offset -10
    python tools/compat_check.py --config configs/default.toml \
        --input out/sample.png --report out/compat-report.json

For an operator-supplied backend, run the same command with the interpreter
that owns its dependencies and point ``--config`` at a startup config kept in
the ignored ``local/`` directory.

The report is also printed to stdout. Exit code 0 means every check passed.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import mimetypes
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eye_contact import __version__  # noqa: E402
from eye_contact.config import AppConfig  # noqa: E402
from eye_contact.io import decode_image  # noqa: E402
from eye_contact.service import build_server  # noqa: E402


def run_check(
    config_path: Path,
    input_path: Path,
    *,
    expected_status: str = "corrected",
    min_changed_pixels: int = 1,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Exercise a backend end-to-end over loopback HTTP and return a report."""
    config = AppConfig.from_file(config_path)
    data = input_path.read_bytes()
    before = decode_image(data)
    server = build_server(config, host="127.0.0.1", port=0)
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )
    thread.start()
    port = int(server.server_address[1])
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            conn.request("GET", "/health")
            response = conn.getresponse()
            health_raw = response.read()
            health = json.loads(health_raw) if response.status == 200 else {}
            check("health_status", response.status == 200, response.status)
            check("health_ready", health.get("status") == "ready", health.get("status"))
            check(
                "configured_backend_active",
                health.get("backend") == config.backend
                and health.get("version") == __version__,
                {"actual": health.get("backend"), "configured": config.backend},
            )

            mime = mimetypes.guess_type(input_path.name)[0] or "application/octet-stream"
            started = time.perf_counter()
            conn.request(
                "POST",
                "/correct?format=json",
                body=data,
                headers={"Content-Type": mime},
            )
            response = conn.getresponse()
            raw = response.read()
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            check("correct_http_200", response.status == 200, response.status)
            payload = json.loads(raw) if response.status == 200 else {}
            check(
                "response_backend",
                payload.get("backend") == config.backend,
                payload.get("backend"),
            )
            check(
                "expected_status",
                payload.get("status") == expected_status,
                {"actual": payload.get("status"), "expected": expected_status},
            )
        finally:
            conn.close()

        report: dict[str, Any] = {
            "tool": "eye-contact/tools/compat_check.py",
            "package_version": __version__,
            "config": str(config_path),
            "input": str(input_path),
            "expected_backend": config.backend,
            "expected_status": expected_status,
            "elapsed_ms": elapsed_ms,
        }
        if payload:
            after = decode_image(base64.b64decode(payload["image_base64"]))
            same_shape = (before.width, before.height) == (after.width, after.height)
            check("output_dimensions", same_shape, [after.width, after.height])
            if same_shape:
                diff = np.abs(
                    before.rgb.astype(np.int16) - after.rgb.astype(np.int16)
                ).max(axis=2)
                changed = int(np.count_nonzero(diff))
                changed_gt6 = int(np.count_nonzero(diff > 6))
                check(
                    "changed_pixels_at_least_minimum",
                    changed >= min_changed_pixels,
                    {"actual": changed, "minimum": min_changed_pixels},
                )
                report.update(
                    {
                        "width": after.width,
                        "height": after.height,
                        "status": payload.get("status"),
                        "reason": payload.get("reason"),
                        "confidence": payload.get("confidence"),
                        "changed_pixels": changed,
                        "changed_pixels_gt6": changed_gt6,
                        "diff_max": int(diff.max()),
                        "mean_abs_diff": round(float(diff.mean()), 6),
                        "metadata": payload.get("metadata", {}),
                    }
                )
        failed = [item["name"] for item in checks if not item["passed"]]
        report["checks"] = checks
        report["passed"] = not failed
        report["failed_checks"] = failed
        return report
    finally:
        server.shutdown()
        thread.join(timeout=10.0)
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path, help="TOML config path")
    parser.add_argument("--input", required=True, type=Path, help="local input image")
    parser.add_argument("--expected-status", default="corrected")
    parser.add_argument("--min-changed-pixels", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--report", type=Path, default=None, help="optional JSON report path")
    args = parser.parse_args(argv)
    if args.min_changed_pixels < 0:
        parser.error("--min-changed-pixels must be non-negative")
    report = run_check(
        args.config,
        args.input,
        expected_status=args.expected_status,
        min_changed_pixels=args.min_changed_pixels,
        timeout=args.timeout,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
