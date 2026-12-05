"""Unit and local-HTTP tests for Hikvision IP camera RTSP & ISAPI capture."""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
from urllib.request import ProxyHandler, build_opener

import cv2
import numpy as np
import pytest

from face_recognition.capture import CameraDisconnectedError, CaptureError
from face_recognition.demo_webapp.backend import DemoRuntime, create_demo_server
from face_recognition.hikvision import (
    HikvisionConfig,
    HikvisionIsapiSnapshotSource,
    RtspLatestFrameSource,
    create_hikvision_source,
    redact_url_credentials,
)


def _sample_jpeg_bytes() -> bytes:
    img = np.full((120, 160, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return bytes(buf)


def test_hikvision_config_url_building_encoding_and_redaction():
    cfg = HikvisionConfig.from_env({
        "CAMERA_TRANSPORT": "rtsp",
        "HIKVISION_HOST": "192.168.1.64",
        "HIKVISION_USER": "admin",
        "HIKVISION_PASS": "P@ss#123",
        "HIKVISION_CHANNEL": "102",
        "HIKVISION_RTSP_PORT": "554",
    })
    assert cfg.is_configured is True
    rtsp_url = cfg.build_rtsp_url()
    assert rtsp_url == "rtsp://admin:P%40ss%23123@192.168.1.64:554/Streaming/Channels/102"
    assert "P@ss#123" not in repr(cfg)
    assert "P%40ss" not in repr(cfg)
    assert cfg.redacted_url == "rtsp://***:***@192.168.1.64:554/Streaming/Channels/102"

    isapi_cfg = HikvisionConfig.from_env({
        "CAMERA_TRANSPORT": "isapi",
        "HIKVISION_HOST": "192.168.1.64",
        "HIKVISION_HTTP_PORT": "8080",
        "HIKVISION_CHANNEL": "101",
    })
    assert isapi_cfg.build_isapi_url() == "http://192.168.1.64:8080/ISAPI/Streaming/channels/101/picture"
    assert redact_url_credentials("rtsp://u:secret@10.0.0.5:554/stream") == "rtsp://***:***@10.0.0.5:554/stream"

    with pytest.raises(CaptureError):
        HikvisionConfig(transport="ftp")


def test_isapi_snapshot_source_basic_auth_and_error():
    jpg = _sample_jpeg_bytes()
    expected_auth = "Basic " + base64.b64encode(b"admin:secret123").decode("ascii")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.headers.get("Authorization") != expected_auth:
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="Hikvision"')
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpg)))
            self.end_headers()
            self.wfile.write(jpg)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/ISAPI/Streaming/channels/102/picture"
        src = HikvisionIsapiSnapshotSource(snapshot_url=url, username="admin", password="secret123")
        assert "secret123" not in repr(src)
        frame = src.read_frame()
        assert frame is not None
        assert frame.image_bgr.shape == (120, 160, 3)
        assert frame.sequence_id == 1

        bad_src = HikvisionIsapiSnapshotSource(snapshot_url=url, username="admin", password="wrong")
        with pytest.raises(CameraDisconnectedError):
            bad_src.read_frame()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_rtsp_latest_frame_source_keeps_latest_and_redacts_password():
    class _FakeCap:
        def __init__(self):
            self._open = True
            self._n = 0

        def isOpened(self):
            return self._open

        def read(self):
            if not self._open:
                return False, None
            self._n += 1
            time.sleep(0.01)
            return True, np.full((64, 64, 3), min(255, self._n), dtype=np.uint8)

        def release(self):
            self._open = False

    src = RtspLatestFrameSource(
        rtsp_url="rtsp://admin:supersecret@192.168.1.64:554/Streaming/Channels/102",
        opener=lambda _url: _FakeCap(),
    )
    try:
        assert "supersecret" not in repr(src)
        time.sleep(0.08)
        frame = src.read_frame(wait_seconds=1.0)
        assert frame is not None
        assert frame.image_bgr.shape == (64, 64, 3)
        assert src.connected is True
        assert src.dropped_frames >= 1  # older frames dropped to keep latest
    finally:
        src.close()
        assert src.connected is False


def test_demo_webapp_serves_ip_camera_frame_endpoint(tmp_path):
    class _StubIpCam:
        def read_frame(self):
            from datetime import datetime, timezone
            from face_recognition.capture import CapturedFrame

            return CapturedFrame(
                image_bgr=np.full((120, 160, 3), 100, dtype=np.uint8),
                captured_at_utc=datetime.now(timezone.utc),
                monotonic_s=time.monotonic(),
                lane_id="lane-car-in",
                camera_alias="camera-entry-car",
                sequence_id=1,
            )

    rt = DemoRuntime(runtime_dir=tmp_path / "ipcam_demo", ip_camera_source=_StubIpCam())
    st = rt.status()
    assert st["ip_camera_configured"] is True

    server = create_demo_server("127.0.0.1", 0, runtime=rt)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        opener = build_opener(ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/api/camera/frame", timeout=5) as resp:
            raw = resp.read()
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "image/jpeg"
            assert raw[:3] == b"\xff\xd8\xff"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
