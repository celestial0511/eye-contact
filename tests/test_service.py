from __future__ import annotations

import base64
import http.client
import json
import threading
import time
import unittest
import urllib.error
import urllib.request

import numpy as np

from tests._support import ROOT, solid_frame

from eye_contact.config import AppConfig
from eye_contact.contracts import (
    Backend,
    BackendResult,
    ContractError,
    CorrectionRequest,
    Frame,
)
from eye_contact.demo import make_synthetic_portrait
from eye_contact.io import decode_image, encode_png
from eye_contact.service import build_server

DEFAULT_CONFIG = ROOT / "configs" / "default.toml"
EXAMPLE_CONFIG = ROOT / "examples" / "custom_backend" / "config.toml"


def build_multipart(
    fields: dict[str, str] | None = None,
    files: dict[str, tuple[str, str, bytes]] | None = None,
) -> tuple[str, bytes]:
    boundary = "----eyecontacttestboundary"
    chunks: list[bytes] = []
    for name, value in (fields or {}).items():
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )
    for name, (filename, content_type, data) in (files or {}).items():
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"; '
                f'filename="{filename}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode("utf-8")
            + data
            + b"\r\n"
        )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


class ServerHarness:
    def __init__(self, config: AppConfig) -> None:
        self.server = build_server(config, host="127.0.0.1", port=0)
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def start(self) -> "ServerHarness":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.thread.join(timeout=5.0)
        self.server.server_close()


def http_request(
    method: str,
    url: str,
    *,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Connection", "close")
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return (
                int(response.status),
                {k.lower(): v for k, v in response.headers.items()},
                response.read(),
            )
    except urllib.error.HTTPError as exc:
        body = exc.read()
        headers_out = {k.lower(): v for k, v in exc.headers.items()}
        exc.close()
        return int(exc.code), headers_out, body


class BuiltinServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.harness = ServerHarness(AppConfig.from_file(DEFAULT_CONFIG)).start()
        cls.base = cls.harness.base_url
        cls.portrait = make_synthetic_portrait(gaze_offset=-10)
        cls.png = encode_png(cls.portrait)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.harness.stop()

    def test_health_and_root_and_unknown_path(self) -> None:
        status, _, body = http_request("GET", self.base + "/health")
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(payload["status"], "ready")
        self.assertEqual(payload["backend"], "builtin")
        self.assertIn("version", payload)
        status, _, body = http_request("GET", self.base + "/")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["name"], "eye-contact")
        status, _, body = http_request("GET", self.base + "/nope")
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body)["error"]["code"], "not_found")
        status, _, body = http_request("GET", self.base + "/correct")
        self.assertEqual(status, 405)
        self.assertEqual(json.loads(body)["error"]["code"], "method_not_allowed")
        status, _, body = http_request(
            "POST",
            self.base + "/health",
            data=b"",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 405)

    def test_json_correct_returns_png_and_corrected_status(self) -> None:
        payload = {
            "image_base64": base64.b64encode(self.png).decode("ascii"),
            "strength": 1.0,
        }
        status, _, body = http_request(
            "POST",
            self.base + "/correct",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 200, body)
        data = json.loads(body)
        self.assertEqual(data["status"], "corrected")
        self.assertEqual(data["backend"], "builtin")
        self.assertEqual((data["width"], data["height"]), (320, 400))
        self.assertEqual(data["mime"], "image/png")
        output = decode_image(base64.b64decode(data["image_base64"]))
        self.assertEqual((output.width, output.height), (320, 400))
        self.assertFalse(np.array_equal(output.rgb, self.portrait.rgb))

    def test_multipart_zero_strength_is_exact_passthrough(self) -> None:
        content_type, body = build_multipart(
            fields={"strength": "0"},
            files={"image": ("in.png", "image/png", self.png)},
        )
        status, _, response = http_request(
            "POST",
            self.base + "/correct",
            data=body,
            headers={"Content-Type": content_type},
        )
        self.assertEqual(status, 200, response)
        data = json.loads(response)
        self.assertEqual(data["status"], "passthrough")
        self.assertEqual(data["reason"], "zero-strength")
        output = decode_image(base64.b64decode(data["image_base64"]))
        self.assertTrue(np.array_equal(output.rgb, self.portrait.rgb))

    def test_png_response_format_and_headers(self) -> None:
        content_type, body = build_multipart(
            fields={"strength": "0.8"},
            files={"image": ("in.png", "image/png", self.png)},
        )
        status, headers, response = http_request(
            "POST",
            self.base + "/correct?format=png",
            data=body,
            headers={"Content-Type": content_type},
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "image/png")
        self.assertEqual(headers["x-eye-contact-status"], "corrected")
        self.assertEqual(headers["x-eye-contact-backend"], "builtin")
        self.assertEqual(headers["x-eye-contact-width"], "320")
        output = decode_image(response)
        self.assertEqual((output.width, output.height), (320, 400))

    def test_raw_octet_stream_with_query_parameters(self) -> None:
        status, _, response = http_request(
            "POST",
            self.base + "/correct?strength=0&format=png",
            data=self.png,
            headers={"Content-Type": "application/octet-stream"},
        )
        self.assertEqual(status, 200)
        output = decode_image(response)
        self.assertTrue(np.array_equal(output.rgb, self.portrait.rgb))

    def test_corrupt_image_and_missing_fields_return_400(self) -> None:
        content_type, body = build_multipart(
            files={"image": ("bad.png", "image/png", b"definitely not an image")}
        )
        status, _, response = http_request(
            "POST",
            self.base + "/correct",
            data=body,
            headers={"Content-Type": content_type},
        )
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(response)["error"]["code"], "invalid_image")

        content_type, body = build_multipart(fields={"strength": "0.5"})
        status, _, response = http_request(
            "POST",
            self.base + "/correct",
            data=body,
            headers={"Content-Type": content_type},
        )
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(response)["error"]["code"], "missing_image")

    def test_invalid_parameters_return_400(self) -> None:
        cases = [
            {"strength": "abc"},
            {"strength": "2.0"},
            {"strength": "-0.1"},
            {"strength": "1.0", "target_x": "0.5"},
            {"strength": "1.0", "target_x": "1.5", "target_y": "0.5"},
        ]
        for fields in cases:
            with self.subTest(fields=fields):
                content_type, body = build_multipart(
                    fields=fields,
                    files={"image": ("in.png", "image/png", self.png)},
                )
                status, _, response = http_request(
                    "POST",
                    self.base + "/correct",
                    data=body,
                    headers={"Content-Type": content_type},
                )
                self.assertEqual(status, 400)
                self.assertEqual(
                    json.loads(response)["error"]["code"], "invalid_parameter"
                )

    def test_json_errors_and_unsupported_media_type(self) -> None:
        status, _, response = http_request(
            "POST",
            self.base + "/correct",
            data=b"{bad json",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(response)["error"]["code"], "invalid_json")

        status, _, response = http_request(
            "POST",
            self.base + "/correct",
            data=json.dumps({"image_base64": "!!!notbase64"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(response)["error"]["code"], "invalid_parameter")

        status, _, response = http_request(
            "POST",
            self.base + "/correct",
            data=b"hello",
            headers={"Content-Type": "text/plain"},
        )
        self.assertEqual(status, 415)
        self.assertEqual(
            json.loads(response)["error"]["code"], "unsupported_media_type"
        )

    def test_json_boolean_parameters_are_rejected(self) -> None:
        encoded = base64.b64encode(self.png).decode("ascii")
        for extra in (
            {"strength": True},
            {"strength": False},
            {"target_x": True, "target_y": True},
            {"target_x": False, "target_y": False},
        ):
            with self.subTest(extra=extra):
                payload = {"image_base64": encoded, **extra}
                status, _, response = http_request(
                    "POST",
                    self.base + "/correct",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(status, 400)
                self.assertEqual(
                    json.loads(response)["error"]["code"], "invalid_parameter"
                )

    def test_request_cannot_select_backend(self) -> None:
        content_type, body = build_multipart(
            fields={"strength": "0.8", "backend": "marker"},
            files={"image": ("in.png", "image/png", self.png)},
        )
        status, _, response = http_request(
            "POST",
            self.base + "/correct",
            data=body,
            headers={"Content-Type": content_type},
        )
        self.assertEqual(status, 200)
        data = json.loads(response)
        self.assertEqual(data["backend"], "builtin")
        output = decode_image(base64.b64decode(data["image_base64"]))
        self.assertNotEqual(tuple(int(v) for v in output.rgb[0, 0]), (255, 0, 255))


class CustomBackendServiceTests(unittest.TestCase):
    def test_custom_backend_serves_and_marks_output(self) -> None:
        harness = ServerHarness(AppConfig.from_file(EXAMPLE_CONFIG)).start()
        try:
            status, _, body = http_request("GET", harness.base_url + "/health")
            self.assertEqual(status, 200)
            health = json.loads(body)
            self.assertEqual(health["backend"], "marker")
            self.assertEqual(health["status"], "ready")

            frame = solid_frame(60, 40, color=(20, 30, 40))
            png = encode_png(frame)
            payload = {
                "image_base64": base64.b64encode(png).decode("ascii"),
                "strength": 0.8,
            }
            status, _, body = http_request(
                "POST",
                harness.base_url + "/correct",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(status, 200, body)
            data = json.loads(body)
            self.assertEqual(data["backend"], "marker")
            self.assertEqual(data["status"], "corrected")
            self.assertEqual(data["metadata"].get("backend"), "marker")
            output = decode_image(base64.b64decode(data["image_base64"]))
            self.assertEqual(tuple(int(v) for v in output.rgb[0, 0]), (255, 0, 255))
        finally:
            harness.stop()

    def test_upload_limit_returns_413(self) -> None:
        config = AppConfig.from_mapping(
            {
                "app": {"backend": "builtin"},
                "service": {"max_upload_bytes": 128},
            }
        )
        harness = ServerHarness(config).start()
        try:
            payload = {
                "image_base64": base64.b64encode(
                    encode_png(make_synthetic_portrait())
                ).decode("ascii")
            }
            status, _, body = http_request(
                "POST",
                harness.base_url + "/correct",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(status, 413)
            self.assertEqual(json.loads(body)["error"]["code"], "payload_too_large")
        finally:
            harness.stop()

    def test_build_server_rejects_invalid_port_and_cleans_up(self) -> None:
        from eye_contact.contracts import BackendNotFoundError

        with self.assertRaises(ContractError):
            build_server(AppConfig.from_file(DEFAULT_CONFIG), port=70000)
        with self.assertRaises(BackendNotFoundError):
            build_server(AppConfig.from_file(DEFAULT_CONFIG), backend_name="missing")


class _SerialProbeBackend(Backend):
    name = "serial-probe"

    def __init__(self, *, resource_dir=None, options=None) -> None:
        super().__init__(resource_dir=resource_dir, options=options)
        self.active = 0
        self.max_active = 0
        self.calls = 0
        self.guard = threading.Lock()

    def _process(self, frame: Frame, request: CorrectionRequest) -> BackendResult:
        with self.guard:
            self.active += 1
            self.calls += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(0.25)
        finally:
            with self.guard:
                self.active -= 1
        return BackendResult(frame=frame.copy(), status="passthrough")


class ServiceRegressionTests(unittest.TestCase):
    def test_error_responses_close_connection_before_keepalive_reuse(self) -> None:
        config = AppConfig.from_mapping(
            {
                "app": {"backend": "builtin"},
                "service": {"max_upload_bytes": 128},
            }
        )
        harness = ServerHarness(config).start()
        try:
            host, port = harness.server.server_address[:2]
            conn = http.client.HTTPConnection(host, port, timeout=5)
            try:
                conn.request(
                    "POST",
                    "/correct",
                    body=b"x" * 512,
                    headers={"Content-Type": "application/json"},
                )
                first = conn.getresponse()
                first_body = first.read()
                self.assertEqual(first.status, 413)
                self.assertEqual(
                    json.loads(first_body)["error"]["code"], "payload_too_large"
                )
                self.assertEqual(first.getheader("Connection"), "close")
                conn.request("GET", "/health")
                second = conn.getresponse()
                self.assertEqual(second.status, 200)
                self.assertEqual(json.loads(second.read())["status"], "ready")
                second.read()

                # A wrong method with an unread body follows the same rule.
                conn.request(
                    "POST",
                    "/health",
                    body=b"unread-body",
                    headers={"Content-Type": "text/plain"},
                )
                third = conn.getresponse()
                third.read()
                self.assertEqual(third.status, 405)
                self.assertEqual(third.getheader("Connection"), "close")
                conn.request("GET", "/health")
                fourth = conn.getresponse()
                self.assertEqual(fourth.status, 200)
                self.assertEqual(json.loads(fourth.read())["status"], "ready")
            finally:
                conn.close()
        finally:
            harness.stop()

    def test_http_service_serializes_calls_to_shared_backend(self) -> None:
        backend = _SerialProbeBackend()
        backend.load()
        config = AppConfig.from_mapping(
            {"app": {"backend": backend.name}, "backends": {backend.name: {"factory": "unused:Unused"}}}
        )
        server = build_server(config, host="127.0.0.1", port=0, backend=backend)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        png = encode_png(Frame(np.full((16, 16, 3), 90, dtype=np.uint8)))
        results: list[int] = []
        results_lock = threading.Lock()

        def call() -> None:
            status, _, _ = http_request(
                "POST",
                base + "/correct",
                data=png,
                headers={"Content-Type": "image/png"},
            )
            with results_lock:
                results.append(status)

        workers = [threading.Thread(target=call) for _ in range(3)]
        try:
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(timeout=10)
            self.assertEqual(results, [200, 200, 200])
            self.assertEqual(backend.calls, 3)
            self.assertEqual(backend.max_active, 1)
        finally:
            server.shutdown()
            thread.join(timeout=5)
            server.server_close()


if __name__ == "__main__":
    unittest.main()
