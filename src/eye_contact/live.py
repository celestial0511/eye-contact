"""Optional local live-camera MJPEG service built on the shared pipeline.

Camera frames are read through OpenCV (optional ``live`` dependency), passed
through the configured :class:`~eye_contact.contracts.Backend`, and exposed as
MJPEG endpoints for a browser or OBS browser source. The service binds to
loopback by default and has no telemetry or upload path.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from . import __version__
from .config import AppConfig, default_config
from .contracts import CorrectionRequest, Frame
from .pipeline import Pipeline
from .registry import BackendRegistry

ROOT = Path(__file__).resolve().parents[2]
try:  # OpenCV is optional; --help and the main package do not need it.
    import cv2
except ImportError:  # pragma: no cover - exercised in minimal installations
    cv2 = None  # type: ignore[assignment]

BOUNDARY = "frame"
LIVE_EXTRAS_HINT = (
    'python -m pip install "eye-contact[live]" '
    '(or python -m pip install -e ".[live]" in a source checkout)'
)


def require_cv2() -> Any:
    """Return the optional OpenCV module or raise an actionable error."""
    if cv2 is None:
        raise RuntimeError(
            "live camera support requires OpenCV; install with: " + LIVE_EXTRAS_HINT
        )
    return cv2


class LiveSource:
    """Own one camera capture thread and the configured inference pipeline."""

    def __init__(
        self,
        config: AppConfig,
        camera: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        mirror: bool = False,
        jpeg_quality: int = 82,
        strength: float = 1.0,
        camera_backend: str = "auto",
    ) -> None:
        self._cv = require_cv2()
        CorrectionRequest(strength=strength)
        if camera < 0:
            raise ValueError("camera index must be non-negative")
        if width < 1 or height < 1:
            raise ValueError("capture width and height must be positive")
        if not 1 <= fps <= 120:
            raise ValueError("capture fps must be within 1..120")
        if not 1 <= jpeg_quality <= 100:
            raise ValueError("JPEG quality must be within 1..100")
        if camera_backend not in ("auto", "dshow", "default"):
            raise ValueError("camera_backend must be auto, dshow, or default")
        if camera_backend == "dshow" and os.name != "nt":
            raise ValueError("camera_backend=dshow is available on Windows only")

        backend = BackendRegistry(config).create(config.backend)
        try:
            self.pipeline = Pipeline(backend, default_strength=config.default_strength)
        except Exception:
            backend.close()
            raise
        self.backend_name = config.backend
        self.camera, self.width, self.height, self.fps, self.mirror = (
            camera,
            width,
            height,
            fps,
            mirror,
        )
        self.jpeg_quality, self.strength = jpeg_quality, strength
        self.camera_backend = camera_backend
        self.pipeline_lock = threading.Lock()
        self.cv = threading.Condition()
        self.running = True
        self.seq = 0
        self.latest_jpeg: bytes | None = None
        self.latest_raw_jpeg: bytes | None = None
        self.latest_eyes_jpeg: bytes | None = None
        self.frame_times: deque[float] = deque(maxlen=30)
        self.stats: dict[str, Any] = {
            "running": True,
            "camera_open": False,
            "face": False,
            "frames": 0,
            "errors": 0,
            "infer_ms": 0.0,
            "loop_ms": 0.0,
            "fps": 0.0,
            "mode": "builtin" if self.backend_name == "builtin" else "external",
            "backend": self.backend_name,
        }
        self.thread = threading.Thread(
            target=self._run, daemon=True, name="local-live"
        )
        try:
            self.thread.start()
        except Exception:
            try:
                self.pipeline.close()
            except Exception:
                pass
            raise

    def _encode(self, bgr: np.ndarray) -> bytes:
        ok, buffer = self._cv.imencode(
            ".jpg", bgr, [self._cv.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        )
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return buffer.tobytes()

    def _eye_panel(
        self, raw_bgr: np.ndarray, out_bgr: np.ndarray, metadata: dict[str, Any]
    ) -> bytes | None:
        eyes = metadata.get("eyes") if isinstance(metadata, dict) else None
        if not isinstance(eyes, list) or not eyes:
            return None
        tiles = []
        for info in eyes[:2]:
            if not isinstance(info, dict):
                continue
            point = info.get("region_center") or info.get("iris_before")
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            try:
                cx, cy = int(float(point[0])), int(float(point[1]))
            except (TypeError, ValueError):
                continue
            half_w, half_h = 36, 24
            x0, x1 = max(0, cx - half_w), min(raw_bgr.shape[1], cx + half_w)
            y0, y1 = max(0, cy - half_h), min(raw_bgr.shape[0], cy + half_h)
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            left = self._cv.resize(
                raw_bgr[y0:y1, x0:x1],
                None,
                fx=4,
                fy=4,
                interpolation=self._cv.INTER_LINEAR,
            )
            right = self._cv.resize(
                out_bgr[y0:y1, x0:x1],
                None,
                fx=4,
                fy=4,
                interpolation=self._cv.INTER_LINEAR,
            )
            row = np.hstack([left, right])
            self._cv.putText(
                row,
                "BEFORE",
                (6, 20),
                self._cv.FONT_HERSHEY_SIMPLEX,
                0.55,
                (40, 220, 255),
                1,
                self._cv.LINE_AA,
            )
            self._cv.putText(
                row,
                "LOCAL AFTER",
                (left.shape[1] + 6, 20),
                self._cv.FONT_HERSHEY_SIMPLEX,
                0.55,
                (40, 220, 255),
                1,
                self._cv.LINE_AA,
            )
            tiles.append(row)
        if not tiles:
            return None
        max_w = max(tile.shape[1] for tile in tiles)
        padded = []
        for tile in tiles:
            canvas = np.zeros((tile.shape[0], max_w, 3), dtype=np.uint8)
            canvas[:, : tile.shape[1]] = tile
            padded.append(canvas)
        try:
            return self._encode(np.vstack(padded))
        except Exception:
            return None

    def _open(self) -> Any:
        if self.camera_backend == "dshow":
            api = self._cv.CAP_DSHOW
        elif self.camera_backend == "default" or os.name != "nt":
            api = self._cv.CAP_ANY
        else:
            api = self._cv.CAP_DSHOW
        cap = self._cv.VideoCapture(self.camera, api)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(self._cv.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(self._cv.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(self._cv.CAP_PROP_FPS, self.fps)
        cap.set(self._cv.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(3):
            cap.read()
        return cap

    def _sleep_while_running(self, seconds: float) -> None:
        with self.cv:
            if self.running:
                self.cv.wait(timeout=seconds)

    def _run(self) -> None:
        cap = None
        try:
            while self.running:
                if cap is None:
                    try:
                        cap = self._open()
                    except Exception:
                        cap = None
                    with self.cv:
                        self.stats["camera_open"] = cap is not None
                        if cap is None:
                            self.stats["errors"] += 1
                    if cap is None:
                        self._sleep_while_running(0.5)
                        continue
                t_loop = time.perf_counter()
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    with self.cv:
                        self.stats["errors"] += 1
                        self.stats["camera_open"] = False
                    cap.release()
                    cap = None
                    self._sleep_while_running(0.15)
                    continue
                if self.mirror:
                    bgr = self._cv.flip(bgr, 1)
                raw_bgr = bgr.copy()
                rgb = np.ascontiguousarray(bgr[:, :, ::-1])
                t_infer = time.perf_counter()
                with self.pipeline_lock:
                    result = self.pipeline.run(
                        Frame(rgb), CorrectionRequest(strength=self.strength)
                    )
                infer_ms = (time.perf_counter() - t_infer) * 1000.0
                out_bgr = np.ascontiguousarray(result.frame.rgb[:, :, ::-1])
                try:
                    jpeg = self._encode(out_bgr)
                    raw_jpeg = self._encode(raw_bgr)
                    eyes_jpeg = self._eye_panel(
                        raw_bgr, out_bgr, result.metadata
                    )
                except Exception:
                    with self.cv:
                        self.stats["errors"] += 1
                    continue
                now = time.perf_counter()
                self.frame_times.append(now)
                fps = 0.0
                if len(self.frame_times) >= 2:
                    span = self.frame_times[-1] - self.frame_times[0]
                    if span > 0:
                        fps = (len(self.frame_times) - 1) / span
                with self.cv:
                    self.latest_jpeg = jpeg
                    self.latest_raw_jpeg = raw_jpeg
                    if eyes_jpeg is not None:
                        self.latest_eyes_jpeg = eyes_jpeg
                    self.seq += 1
                    self.stats.update(
                        frames=self.stats["frames"] + 1,
                        fps=round(fps, 2),
                        jpeg_kb=round(len(jpeg) / 1024.0, 1),
                        infer_ms=round(infer_ms, 2),
                        loop_ms=round((time.perf_counter() - t_loop) * 1000.0, 2),
                        face=bool(result.metadata.get("face_detected", False)),
                        status=result.status,
                        reason=result.reason,
                    )
                    self.cv.notify_all()
        finally:
            if cap is not None:
                cap.release()
            try:
                self.pipeline.close()
            except Exception:
                pass
            with self.cv:
                self.running = False
                self.stats["running"] = False
                self.stats["camera_open"] = False
                self.cv.notify_all()

    def stop(self, timeout: float = 5.0) -> None:
        """Request capture shutdown and wait briefly for cleanup."""
        with self.cv:
            self.running = False
            self.cv.notify_all()
        if self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join(timeout=timeout)

    def wait(
        self, last_seq: int, raw: bool, timeout: float = 2.0
    ) -> tuple[int, bytes | None, bool]:
        with self.cv:
            self.cv.wait_for(
                lambda: self.seq != last_seq or not self.running, timeout=timeout
            )
            return (
                self.seq,
                self.latest_raw_jpeg if raw else self.latest_jpeg,
                self.running,
            )

    def snapshot(self, which: str) -> bytes | None:
        with self.cv:
            if which == "eyes":
                return self.latest_eyes_jpeg
            if which == "raw":
                return self.latest_raw_jpeg
            return self.latest_jpeg

    def get_stats(self) -> dict[str, Any]:
        with self.cv:
            return dict(self.stats)


class LiveHTTPServer(ThreadingHTTPServer):
    """HTTP server carrying a single :class:`LiveSource` and client counter."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        *,
        source: LiveSource,
    ) -> None:
        super().__init__(server_address, handler_class)
        self.source = source
        self.client_lock = threading.Lock()
        self.active_clients = 0


class Handler(BaseHTTPRequestHandler):
    server_version = "eye-contact-local-live/" + __version__
    protocol_version = "HTTP/1.1"
    server: LiveHTTPServer

    def log_message(self, fmt: str, *args: Any) -> None:
        if "/stream" not in self.path and "/stats" not in self.path:
            sys.stderr.write("[http] " + (fmt % args) + "\n")

    def _send(self, status: int, data: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        self._send(
            status,
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        source = self.server.source
        path = urlsplit(self.path).path
        if path == "/health":
            running = source.running
            self._send_json(
                {
                    "status": "ready" if running else "unavailable",
                    "backend": source.backend_name,
                    "version": __version__,
                    "capabilities": ["correct", "live-mjpeg"],
                },
                200 if running else 503,
            )
            return
        if path == "/stats":
            with self.server.client_lock:
                clients = self.server.active_clients
            self._send_json({**source.get_stats(), "clients": clients})
            return
        if path == "/":
            html = (
                "<!doctype html><meta charset='utf-8'><title>eye-contact local live</title>"
                "<style>body{background:#151518;color:#eee;font:16px system-ui;"
                "text-align:center}img{max-width:96vw;max-height:82vh;border-radius:8px}"
                "</style><h2>eye-contact · live</h2><p id='s'></p><img src='/stream'>"
                "<script>setInterval(async()=>document.getElementById('s').textContent="
                "JSON.stringify(await(await fetch('/stats')).json()),1000)</script>"
            )
            self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/debug":
            html = (
                "<!doctype html><meta charset='utf-8'><title>eye-contact live debug</title>"
                "<style>body{background:#151518;color:#eee;font:15px system-ui;"
                "margin:16px;text-align:center}img{max-width:96vw;border-radius:8px}"
                "#eyes{max-height:46vh}pre{text-align:left;display:inline-block;"
                "background:#222;padding:10px;border-radius:8px}</style>"
                "<h2>eye-contact · live self-check</h2><img src='/stream'>"
                "<h3>Eyes: before / after</h3><img id='eyes' src='/eyes.jpg'>"
                "<pre id='s'></pre><script>setInterval(()=>{document.getElementById('eyes')"
                ".src='/eyes.jpg?t='+Date.now()},350);setInterval(async()=>"
                "document.getElementById('s').textContent=JSON.stringify("
                "await(await fetch('/stats')).json(),null,2),500)</script>"
            )
            self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path in ("/stream", "/raw.mjpg", "/debug/stream"):
            self._stream(raw=path == "/raw.mjpg")
            return
        if path == "/eyes.jpg":
            jpeg = source.snapshot("eyes")
            if jpeg is None:
                self._send(404, b"no eyes yet", "text/plain; charset=utf-8")
            else:
                self._send(200, jpeg, "image/jpeg")
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")

    def _stream(self, raw: bool) -> None:
        source = self.server.source
        self.close_connection = True
        self.send_response(200)
        self.send_header(
            "Content-Type", "multipart/x-mixed-replace; boundary=" + BOUNDARY
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        with self.server.client_lock:
            self.server.active_clients += 1
        last = -1
        try:
            while source.running:
                seq, jpeg, running = source.wait(last, raw)
                if not running:
                    break
                if seq == last or jpeg is None:
                    continue
                last = seq
                head = (
                    f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpeg)}\r\n\r\n"
                ).encode("ascii")
                self.wfile.write(head + jpeg + b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            with self.server.client_lock:
                self.server.active_clients = max(0, self.server.active_clients - 1)


def create_server(
    source: LiveSource, *, host: str = "127.0.0.1", port: int = 8099
) -> LiveHTTPServer:
    """Bind the live HTTP server without starting its serve loop."""
    if not 0 <= port <= 65535:
        raise ValueError("port must be within 0..65535")
    return LiveHTTPServer((host, port), Handler, source=source)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eye-contact-live",
        description="Local camera -> configured Backend -> MJPEG/OBS bridge.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="bind host (default loopback)")
    parser.add_argument("--port", type=int, default=8099, help="bind port (0 picks a free port)")
    parser.add_argument(
        "--config",
        default=None,
        help="TOML config path (default: repository configs/default.toml, else built-in defaults)",
    )
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--width", type=int, default=1280, help="capture width")
    parser.add_argument("--height", type=int, default=720, help="capture height")
    parser.add_argument("--fps", type=int, default=30, help="requested capture fps")
    parser.add_argument("--mirror", type=int, choices=(0, 1), default=0, help="horizontal mirror")
    parser.add_argument("--quality", type=int, default=82, help="JPEG quality 1..100")
    parser.add_argument("--strength", type=float, default=1.0, help="correction strength 0..1")
    parser.add_argument(
        "--camera-backend",
        choices=("auto", "dshow", "default"),
        default="auto",
        help="capture backend (auto uses DirectShow on Windows)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be within 0..65535")
    if not 0 <= args.strength <= 1:
        parser.error("--strength must be within [0, 1]")
    if args.camera < 0:
        parser.error("--camera must be non-negative")
    if args.width < 1 or args.height < 1:
        parser.error("--width and --height must be positive")
    if not 1 <= args.fps <= 120:
        parser.error("--fps must be within 1..120")
    if not 1 <= args.quality <= 100:
        parser.error("--quality must be within 1..100")

    source: LiveSource | None = None
    server: LiveHTTPServer | None = None
    try:
        require_cv2()
        if args.config is not None:
            config = AppConfig.from_file(args.config)
        elif (ROOT / "configs" / "default.toml").is_file():
            config = AppConfig.from_file(ROOT / "configs" / "default.toml")
        else:
            config = default_config()
        source = LiveSource(
            config,
            camera=args.camera,
            width=args.width,
            height=args.height,
            fps=args.fps,
            mirror=bool(args.mirror),
            jpeg_quality=args.quality,
            strength=args.strength,
            camera_backend=args.camera_backend,
        )
        server = create_server(source, host=args.host, port=args.port)
    except Exception as exc:
        if source is not None:
            source.stop()
        print(f"eye-contact-live: error: {exc}", file=sys.stderr)
        return 2
    actual_host, actual_port = server.server_address[:2]
    print(
        f"[live] http://{actual_host}:{actual_port} backend={source.backend_name} "
        f"camera_backend={args.camera_backend}",
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            server.server_close()
        finally:
            source.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
