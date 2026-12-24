from __future__ import annotations

import contextlib
import http.client
import io
import json
import threading
import time
import unittest
import urllib.error
import urllib.request

import numpy as np

from tests._support import ROOT

from eye_contact import live
from eye_contact.config import AppConfig
from eye_contact.demo import make_synthetic_portrait

DEFAULT_CONFIG = ROOT / "configs" / "default.toml"


def http_get(url: str) -> tuple[int, dict[str, str], bytes]:
    request = urllib.request.Request(url, method="GET")
    request.add_header("Connection", "close")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return (
                int(response.status),
                {key.lower(): value for key, value in response.headers.items()},
                response.read(),
            )
    except urllib.error.HTTPError as exc:
        body = exc.read()
        headers = {key.lower(): value for key, value in exc.headers.items()}
        exc.close()
        return int(exc.code), headers, body


class FakeCapture:
    def __init__(self, bgr: np.ndarray) -> None:
        self._bgr = bgr
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802 - OpenCV API
        return True

    def set(self, _prop: int, _value: float) -> bool:  # noqa: A003
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        time.sleep(0.005)
        return True, self._bgr.copy()

    def release(self) -> None:
        self.released = True


class FakeLiveSource(live.LiveSource):
    def __init__(self, config: AppConfig, *, bgr: np.ndarray) -> None:
        self._fake_bgr = bgr
        self.captures: list[FakeCapture] = []
        super().__init__(
            config,
            camera=0,
            width=320,
            height=400,
            fps=30,
            mirror=False,
            jpeg_quality=82,
            strength=1.0,
            camera_backend="default",
        )

    def _open(self) -> FakeCapture:
        capture = FakeCapture(self._fake_bgr)
        self.captures.append(capture)
        return capture


class NoCameraSource(live.LiveSource):
    def _open(self) -> None:
        return None


@unittest.skipUnless(live.cv2 is not None, "OpenCV live extra is not installed")
class LiveServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = AppConfig.from_file(DEFAULT_CONFIG)
        frame = make_synthetic_portrait(gaze_offset=-10)
        cls.bgr = np.ascontiguousarray(frame.rgb[:, :, ::-1])
        cls.source = FakeLiveSource(cls.config, bgr=cls.bgr)
        cls.server = live.create_server(cls.source, host="127.0.0.1", port=0)
        cls.thread = threading.Thread(
            target=cls.server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            status, _, body = http_get(cls.base + "/stats")
            if status == 200 and json.loads(body).get("frames", 0) >= 1:
                break
            time.sleep(0.05)
        else:
            raise AssertionError("live source did not process a frame in time")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.source.stop()
        cls.server.shutdown()
        cls.thread.join(timeout=5.0)
        cls.server.server_close()

    def test_health_root_stats_and_eye_panel(self) -> None:
        status, _, body = http_get(self.base + "/health")
        self.assertEqual(status, 200)
        health = json.loads(body)
        self.assertEqual(health["status"], "ready")
        self.assertEqual(health["backend"], "builtin")
        self.assertIn("live-mjpeg", health["capabilities"])

        status, _, body = http_get(self.base + "/")
        self.assertEqual(status, 200)
        self.assertIn("eye-contact", body.decode("utf-8"))
        status, _, body = http_get(self.base + "/missing")
        self.assertEqual(status, 404)

        status, _, body = http_get(self.base + "/stats")
        self.assertEqual(status, 200)
        stats = json.loads(body)
        self.assertTrue(stats["running"])
        self.assertTrue(stats["camera_open"])
        self.assertEqual(stats["backend"], "builtin")
        self.assertGreaterEqual(stats["frames"], 1)
        self.assertIn("clients", stats)

        status, headers, body = http_get(self.base + "/eyes.jpg")
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "image/jpeg")
        self.assertTrue(body.startswith(b"\xff\xd8"))

    def test_mjpeg_stream_has_boundary_and_jpeg_payload(self) -> None:
        connection = http.client.HTTPConnection(
            "127.0.0.1", self.server.server_address[1], timeout=10
        )
        try:
            connection.request("GET", "/stream")
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertTrue(
                response.getheader("Content-Type", "").startswith(
                    "multipart/x-mixed-replace; boundary=frame"
                )
            )
            prefix = response.read(4096)
            self.assertTrue(prefix.startswith(b"--frame\r\n"))
            self.assertIn(b"Content-Type: image/jpeg\r\n", prefix)
            self.assertIn(b"\xff\xd8", prefix)
        finally:
            connection.close()

    def test_no_camera_source_reports_error_but_stays_alive(self) -> None:
        source = NoCameraSource(
            self.config,
            camera=99,
            width=320,
            height=400,
            fps=30,
            camera_backend="default",
        )
        try:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                stats = source.get_stats()
                if stats["errors"] >= 1:
                    break
                time.sleep(0.02)
            stats = source.get_stats()
            self.assertTrue(stats["running"])
            self.assertFalse(stats["camera_open"])
            self.assertGreaterEqual(stats["errors"], 1)
        finally:
            source.stop()
        self.assertFalse(source.thread.is_alive())
        self.assertFalse(source.get_stats()["running"])

    def test_cli_rejects_out_of_range_options_before_startup(self) -> None:
        for argv in (
            ["--port", "70000"],
            ["--strength", "1.5"],
            ["--fps", "0"],
            ["--quality", "101"],
            ["--camera", "-1"],
            ["--width", "0"],
        ):
            with self.subTest(argv=argv):
                buffer = io.StringIO()
                with contextlib.redirect_stderr(buffer), self.assertRaises(SystemExit) as raised:
                    live.main(argv)
                self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
