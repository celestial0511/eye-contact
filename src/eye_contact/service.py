"""Local HTTP service exposing the shared pipeline.

Endpoints:
  GET  /health   -> readiness and active backend name
  POST /correct  -> one image + optional strength/target; returns image + status

The backend is chosen from startup configuration only. Request data can never
select, import or replace backend code.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import socket
import threading
import time
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

from . import __version__
from .config import AppConfig
from .contracts import (
    Backend,
    BackendExecutionError,
    BackendUnavailableError,
    ContractError,
    CorrectionRequest,
    InvalidImageError,
    TargetPoint,
)
from .io import decode_image, encode_png
from .pipeline import Pipeline
from .registry import BackendRegistry

LOGGER = logging.getLogger("eye_contact.service")


class _RequestError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def _parse_content_type(value: str | None) -> tuple[str, dict[str, str]]:
    message = Message()
    message["content-type"] = value or "application/octet-stream"
    content_type = message.get_content_type()
    params = {
        key.lower(): param
        for key, param in message.get_params()[1:]
        if key is not None and param is not None
    }
    return content_type, params


def parse_multipart(content_type: str, body: bytes) -> dict[str, tuple[str | None, bytes]]:
    """Parse a multipart/form-data body into name -> (filename, bytes)."""
    message = Message()
    message["content-type"] = content_type
    if message.get_content_type() != "multipart/form-data":
        raise ValueError("content type is not multipart/form-data")
    boundary = message.get_param("boundary")
    if not boundary:
        raise ValueError("multipart boundary is missing")
    delimiter = ("--" + str(boundary)).encode("latin-1")
    parts = body.split(delimiter)
    result: dict[str, tuple[str | None, bytes]] = {}
    for part in parts[1:]:
        if part.startswith(b"--"):
            break
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        if not part:
            continue
        separator = part.find(b"\r\n\r\n")
        if separator == -1:
            continue
        raw_headers = part[:separator]
        data = part[separator + 4 :]
        header_message = Message()
        for line in raw_headers.split(b"\r\n"):
            if b":" not in line:
                continue
            key, value = line.split(b":", 1)
            header_message[key.decode("latin-1").strip()] = value.decode(
                "latin-1"
            ).strip()
        disposition = header_message.get("Content-Disposition", "")
        if not disposition:
            continue
        disp_message = Message()
        disp_message["content-disposition"] = disposition
        name = disp_message.get_param("name", header="content-disposition")
        filename = disp_message.get_param("filename", header="content-disposition")
        if not name:
            continue
        result[str(name)] = (
            str(filename) if filename is not None else None,
            data,
        )
    return result


def _json_safe(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, default=str))
    except (TypeError, ValueError):
        return str(value)


def _parse_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise _RequestError(400, "invalid_parameter", f"{name} must be a number")
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise _RequestError(400, "invalid_parameter", f"{name} must be a number") from exc
    if not math.isfinite(number):
        raise _RequestError(400, "invalid_parameter", f"{name} must be finite")
    return number


class _Handler(BaseHTTPRequestHandler):
    server_version = "eye-contact/" + __version__
    protocol_version = "HTTP/1.1"
    ERROR_LINGER_SECONDS = 0.25
    ERROR_DRAIN_BYTES = 1024 * 1024

    server: "EyeContactHTTPServer"

    def log_message(self, fmt: str, *args: Any) -> None:
        LOGGER.info("%s - %s", self.address_string(), fmt % args)

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        *,
        content_type: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        if headers:
            for key, value in headers.items():
                self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(_json_safe(payload), ensure_ascii=False).encode("utf-8")
        self._send_bytes(
            status,
            body,
            content_type="application/json; charset=utf-8",
        )

    def _send_error_json(self, status: int, code: str, message: str) -> None:
        # An early error (413/404/405/...) may leave request bytes unread. The
        # body cannot be reinterpreted as another request on this connection.
        self.close_connection = True
        self._send_json(status, {"error": {"code": code, "message": message}})
        self._linger_after_error()

    def _linger_after_error(self) -> None:
        """Finish an error response without resetting clients with unread bodies.

        Sending FIN and briefly draining already-sent request bytes prevents a
        TCP reset from racing the 4xx response (notably on Windows) while
        avoiding an unbounded drain of a hostile or very large request.
        """
        try:
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_WR)
        except OSError:
            return
        try:
            self.connection.settimeout(0.05)
        except OSError:
            return
        deadline = time.monotonic() + self.ERROR_LINGER_SECONDS
        drained = 0
        while drained < self.ERROR_DRAIN_BYTES and time.monotonic() < deadline:
            try:
                chunk = self.rfile.read1(65536)
            except OSError:
                break
            if not chunk:
                break
            drained += len(chunk)

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        if self.headers.get("Content-Length") not in (None, "0") or self.headers.get(
            "Transfer-Encoding"
        ):
            self.close_connection = True
        parsed = urlsplit(self.path)
        if parsed.path == "/health":
            ready = self.server.backend is not None and self.server.pipeline is not None
            self._send_json(
                200 if ready else 503,
                {
                    "status": "ready" if ready else "unavailable",
                    "backend": self.server.backend_name,
                    "version": __version__,
                    "capabilities": ["correct"],
                },
            )
            return
        if parsed.path == "/":
            self._send_json(
                200,
                {
                    "name": "eye-contact",
                    "version": __version__,
                    "backend": self.server.backend_name,
                    "endpoints": {"health": "/health", "correct": "/correct"},
                },
            )
            return
        if parsed.path == "/correct":
            self._send_error_json(
                405, "method_not_allowed", "use POST for /correct"
            )
            return
        self._send_error_json(404, "not_found", f"unknown path: {parsed.path}")

    def do_HEAD(self) -> None:  # noqa: N802
        self.close_connection = True
        self._send_error_json(405, "method_not_allowed", "HEAD is not supported")

    def _read_body(self) -> bytes:
        header = self.headers.get("Content-Length")
        if header is None:
            raise _RequestError(411, "length_required", "Content-Length is required")
        try:
            length = int(header)
        except ValueError as exc:
            raise _RequestError(400, "invalid_parameter", "invalid Content-Length") from exc
        if length < 0:
            raise _RequestError(400, "invalid_parameter", "invalid Content-Length")
        max_bytes = self.server.app_config.service.max_upload_bytes
        if length > max_bytes:
            raise _RequestError(
                413,
                "payload_too_large",
                f"request body exceeds {max_bytes} bytes",
            )
        body = self.rfile.read(length)
        if len(body) != length:
            raise _RequestError(400, "bad_request", "incomplete request body")
        return body

    def _extract_request(
        self,
    ) -> tuple[bytes, dict[str, Any]]:
        parsed = urlsplit(self.path)
        query = {
            key: values[-1]
            for key, values in parse_qs(parsed.query, keep_blank_values=True).items()
        }
        content_type, params = _parse_content_type(self.headers.get("Content-Type"))
        body = self._read_body()
        fields: dict[str, Any] = {}

        if content_type == "multipart/form-data":
            try:
                parts = parse_multipart(self.headers.get("Content-Type", ""), body)
            except ValueError as exc:
                raise _RequestError(400, "invalid_multipart", str(exc)) from exc
            if "image" not in parts:
                raise _RequestError(
                    400, "missing_image", "multipart field 'image' is required"
                )
            filename, image_bytes = parts["image"]
            if filename is not None and not filename.strip():
                raise _RequestError(
                    400, "missing_image", "multipart field 'image' is required"
                )
            for name, (part_filename, data) in parts.items():
                if part_filename is None and name != "image":
                    try:
                        fields[name] = data.decode("utf-8").strip()
                    except UnicodeDecodeError as exc:
                        raise _RequestError(
                            400,
                            "invalid_parameter",
                            f"field {name!r} must be UTF-8 text",
                        ) from exc
            image = image_bytes
        elif content_type == "application/json":
            try:
                payload = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise _RequestError(400, "invalid_json", f"invalid JSON body: {exc}") from exc
            if not isinstance(payload, dict):
                raise _RequestError(400, "invalid_json", "JSON body must be an object")
            encoded = payload.get("image_base64")
            if not isinstance(encoded, str) or not encoded.strip():
                raise _RequestError(
                    400,
                    "missing_image",
                    "JSON field 'image_base64' is required",
                )
            try:
                image = base64.b64decode(encoded, validate=True)
            except (ValueError, TypeError) as exc:
                raise _RequestError(
                    400, "invalid_parameter", "image_base64 is not valid base64"
                ) from exc
            fields = {
                "strength": payload.get("strength"),
                "target_x": payload.get("target_x"),
                "target_y": payload.get("target_y"),
            }
        elif content_type == "application/octet-stream" or content_type.startswith("image/"):
            image = body
        else:
            raise _RequestError(
                415,
                "unsupported_media_type",
                "send multipart/form-data, application/json, or raw image bytes",
            )

        if not image:
            raise _RequestError(400, "missing_image", "image payload is empty")

        def pick(name: str) -> Any:
            if name in fields and fields[name] is not None:
                return fields[name]
            return query.get(name)

        strength = _parse_float(pick("strength"), "strength")
        target_x = _parse_float(pick("target_x"), "target_x")
        target_y = _parse_float(pick("target_y"), "target_y")
        if (target_x is None) != (target_y is None):
            raise _RequestError(
                400,
                "invalid_parameter",
                "target_x and target_y must be provided together",
            )
        target = None
        if target_x is not None and target_y is not None:
            try:
                target = TargetPoint(target_x, target_y)
            except ContractError as exc:
                raise _RequestError(400, "invalid_parameter", str(exc)) from exc
        return image, {
            "strength": strength,
            "target": target,
            "query": query,
        }

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlsplit(self.path)
        if parsed.path == "/health":
            self._send_error_json(405, "method_not_allowed", "use GET for /health")
            return
        if parsed.path != "/correct":
            self._send_error_json(404, "not_found", f"unknown path: {parsed.path}")
            return
        try:
            image_bytes, extra = self._extract_request()
            strength = extra["strength"]
            if strength is None:
                strength = self.server.pipeline.default_strength
            try:
                request = CorrectionRequest(
                    strength=strength,
                    target=extra["target"],
                )
            except ContractError as exc:
                raise _RequestError(400, "invalid_parameter", str(exc)) from exc
            try:
                frame = decode_image(image_bytes)
                # One backend instance may hold non-thread-safe model state
                # (sessions, buffers, GPU contexts). Serialize inference per
                # server while keeping connection handling threaded.
                with self.server.pipeline_lock:
                    result = self.server.pipeline.run(frame, request)
                png = encode_png(result.frame)
            except InvalidImageError as exc:
                raise _RequestError(400, "invalid_image", str(exc)) from exc
            except BackendUnavailableError as exc:
                raise _RequestError(503, "backend_unavailable", str(exc)) from exc
            except BackendExecutionError as exc:
                raise _RequestError(500, "backend_failed", str(exc)) from exc
        except _RequestError as exc:
            self._send_error_json(exc.status, exc.code, exc.message)
            return
        except Exception as exc:  # noqa: BLE001 - server boundary
            LOGGER.exception("unexpected service error")
            self._send_error_json(500, "internal_error", "unexpected server error")
            return

        query = extra["query"]
        response_format = query.get("format", "").lower()
        accept = self.headers.get("Accept", "")
        wants_png = response_format in ("png", "image") or (
            response_format == ""
            and "image/png" in accept
            and "application/json" not in accept
        )
        if wants_png:
            headers = {
                "X-Eye-Contact-Status": result.status,
                "X-Eye-Contact-Reason": (result.reason or "").replace("\n", " "),
                "X-Eye-Contact-Backend": self.server.backend_name,
                "X-Eye-Contact-Width": str(result.frame.width),
                "X-Eye-Contact-Height": str(result.frame.height),
            }
            if result.confidence is not None:
                headers["X-Eye-Contact-Confidence"] = f"{result.confidence:.4f}"
            self._send_bytes(200, png, content_type="image/png", headers=headers)
            return
        self._send_json(
            200,
            {
                "status": result.status,
                "reason": result.reason,
                "backend": self.server.backend_name,
                "width": result.frame.width,
                "height": result.frame.height,
                "confidence": result.confidence,
                "mime": "image/png",
                "image_base64": base64.b64encode(png).decode("ascii"),
                "metadata": result.metadata,
            },
        )


class EyeContactHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        *,
        pipeline: Pipeline,
        backend_name: str,
        app_config: AppConfig,
        backend: Backend | None,
    ) -> None:
        super().__init__(server_address, handler_class)
        self.pipeline = pipeline
        self.backend_name = backend_name
        self.app_config = app_config
        self.backend = backend
        self.pipeline_lock = threading.Lock()

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            backend = getattr(self, "backend", None)
            if backend is not None:
                try:
                    backend.close()
                finally:
                    self.backend = None


def build_server(
    config: AppConfig,
    *,
    backend_name: str | None = None,
    host: str | None = None,
    port: int | None = None,
    backend: Backend | None = None,
) -> EyeContactHTTPServer:
    """Create a configured HTTP server. The backend loads once at startup."""
    selected_name = backend_name or config.backend
    if backend is None:
        active_config = config.with_backend(selected_name)
        registry = BackendRegistry(active_config)
        backend = registry.create(selected_name)
    else:
        active_config = config
        if not getattr(backend, "name", None):
            selected_name = backend.name
    pipeline = Pipeline(backend, default_strength=active_config.default_strength)
    bind_host = host if host is not None else active_config.service.host
    bind_port = active_config.service.port if port is None else int(port)
    if not 0 <= bind_port <= 65535:
        backend.close()
        raise ContractError("service port must be within 0..65535")
    try:
        return EyeContactHTTPServer(
            (bind_host, bind_port),
            _Handler,
            pipeline=pipeline,
            backend_name=selected_name,
            app_config=active_config,
            backend=backend,
        )
    except Exception:
        backend.close()
        raise


def run_server(
    config: AppConfig,
    *,
    backend_name: str | None = None,
    host: str | None = None,
    port: int | None = None,
) -> None:
    server = build_server(
        config, backend_name=backend_name, host=host, port=port
    )
    actual_host, actual_port = server.server_address[:2]
    print(
        f"eye-contact service listening on http://{actual_host}:{actual_port} "
        f"(backend={server.backend_name})",
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
