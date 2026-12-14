"""End-to-end HTTP tests for the LAN Registration API (`registration_api.py`)."""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

import cv2
import numpy as np

from face_recognition.backend_v1 import CONTRACT_VERSION, SentryBackendV1Client
from face_recognition.demo_webapp.backend import (
    _SingleShotDetector,
    _SingleShotEmbedder,
    _synthetic_det_for_pose,
    _synthetic_frame,
)
from face_recognition.embeddings import FakeEmbedder
from face_recognition.registration_api import (
    RegistrationApiRuntime,
    create_registration_api_server,
)

_DIRECT = build_opener(ProxyHandler({}))


def _jpeg_b64(seed: int = 1) -> str:
    img = _synthetic_frame(seed=seed)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(bytes(buf)).decode("ascii")


def _http_call(url: str, *, key: str, payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Authorization": f"Bearer {key}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with _DIRECT.open(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _start_backend_stub(expected_device_key: str, enroll_id: str):
    state = {"results": [], "offline_503": False}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            meta = {
                "request_id": str(uuid4()),
                "timestamp": "2026-12-05T01:00:00Z",
                "contract_version": CONTRACT_VERSION,
                "idempotent_replay": False,
            }
            if state["offline_503"]:
                raw = json.dumps({
                    "ok": False, "data": None,
                    "error": {"code": "SERVICE_UNAVAILABLE", "message": "off", "details": []},
                    "meta": meta,
                }).encode("utf-8")
                self.send_response(503)
            elif self.headers.get("Authorization") != f"Bearer {expected_device_key}":
                raw = json.dumps({
                    "ok": False, "data": None,
                    "error": {"code": "AUTHENTICATION_REQUIRED", "message": "bad key", "details": []},
                    "meta": meta,
                }).encode("utf-8")
                self.send_response(401)
            elif self.path == f"/api/v1/face-service/enrollments/{enroll_id}/result":
                state["results"].append(body)
                raw = json.dumps({
                    "ok": True,
                    "data": {"enrollment_id": enroll_id, "state": body["status"]},
                    "error": None,
                    "meta": meta,
                }).encode("utf-8")
                self.send_response(200)
            else:
                raw = json.dumps({
                    "ok": False, "data": None,
                    "error": {"code": "RESOURCE_NOT_FOUND", "message": "not found", "details": []},
                    "meta": meta,
                }).encode("utf-8")
                self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, state


def test_registration_api_auth_fail_closed_and_full_lifecycle(tmp_path):
    enroll_id = str(uuid4())
    dev_key = "dev-key-secret"
    api_key = "desktop-api-secret"
    b_srv, b_thr, b_state = _start_backend_stub(dev_key, enroll_id)
    backend = SentryBackendV1Client(
        base_url=f"http://127.0.0.1:{b_srv.server_address[1]}",
        device_key=dev_key,
        producer_id="demo-face-cam-01",
        mock_mode=True,
    )

    poses = [
        p
        for p in ("frontal", "slight_left", "far_left", "slight_right", "far_right", "up", "down")
        for _ in range(5)
    ] + ["frontal", "frontal"]

    class _SeqDet:
        def __init__(self):
            self._idx = 0

        def detect(self, image_bgr):
            p = poses[min(self._idx, len(poses) - 1)]
            # Each frame calls detect twice (preview + submit_frame), advance every 2 calls
            self._idx += 1
            return (_synthetic_det_for_pose(p),)

    class _SeqEmb:
        def __init__(self):
            self._base = FakeEmbedder(preprocessing_version="arcface-112-1")
            self._n = 0

        @property
        def spec(self):
            return self._base.spec

        def embed(self, aligned_bgr):
            self._n += 1
            return self._base.synthetic_embedding("U001", sample=100 + self._n, noise=0.22)

        def embed_batch(self, aligned_bgrs):
            return [self.embed(x) for x in aligned_bgrs]

    # Duplicate each pose twice in `poses` because submit_frame inspects once for overlay + once in RegistrationService
    doubled = [p for p in poses for _ in range(2)]
    poses[:] = doubled

    rt = RegistrationApiRuntime(
        backend_client=backend,
        api_key=api_key,
        store_dir=tmp_path / "reg_store",
        detector=_SeqDet(),
        embedder=_SeqEmb(),
        mock_mode=True,
    )
    api_srv = create_registration_api_server("127.0.0.1", 0, runtime=rt)
    api_thr = threading.Thread(target=api_srv.serve_forever, daemon=True)
    api_thr.start()
    base = f"http://127.0.0.1:{api_srv.server_address[1]}"

    try:
        # 1. Wrong API key -> 401
        code, body = _http_call(f"{base}/api/v1/registration/health", key="wrong")
        assert code == 401 and body["ok"] is False

        # 2. Health check -> 200
        code, body = _http_call(f"{base}/api/v1/registration/health", key=api_key)
        assert code == 200 and body["ok"] is True and body["data"]["registration"]["min_per_pose"] == 5

        # 3. Backend offline (503) -> start MUST fail closed!
        b_state["offline_503"] = True
        code, body = _http_call(
            f"{base}/api/v1/registration/start",
            key=api_key,
            payload={"enrollment_id": enroll_id, "user_code": "U001", "consent_ref": "consent-u001"},
        )
        assert code == 503 and body["ok"] is False and len(b_state["results"]) == 0
        b_state["offline_503"] = False

        # 4. Start -> Backend receives status="processing"
        code, started = _http_call(
            f"{base}/api/v1/registration/start",
            key=api_key,
            payload={"enrollment_id": enroll_id, "user_code": "U001", "consent_ref": "consent-u001"},
        )
        assert code == 200 and started["ok"] is True
        rid = started["data"]["registration_id"]
        assert b_state["results"][-1] == {"status": "processing"}

        # 5. Submit 35 frames (5 per angle across all 7 angles)
        # Relax spacing inside the live session so loop runs instantaneously in unit test
        rt._reg_cfg = rt._reg_cfg.__class__(**{**rt._reg_cfg.__dict__, "min_frame_spacing_seconds": 0.0})
        rt._sessions[rid]["service"]._config = rt._reg_cfg
        for i in range(35):
            code, fres = _http_call(
                f"{base}/api/v1/registration/frame",
                key=api_key,
                payload={"registration_id": rid, "image_base64": _jpeg_b64(seed=i + 1)},
            )
            assert code == 200 and fres["data"]["accepted"] is True
            assert fres["data"]["lighting"] is not None
        assert fres["data"]["ready_to_finalize"] is True

        # 6. Finalize -> ready_for_verification
        code, fin = _http_call(
            f"{base}/api/v1/registration/finalize",
            key=api_key,
            payload={"registration_id": rid},
        )
        assert code == 200 and fin["data"]["status"] == "ready_for_verification"

        # 7. Verify & Activate -> Backend receives status="completed" with mock-... template_id
        code, ver = _http_call(
            f"{base}/api/v1/registration/verify",
            key=api_key,
            payload={"registration_id": rid, "probe_images_base64": [_jpeg_b64(90), _jpeg_b64(91)]},
        )
        assert code == 200 and ver["data"]["verified"] is True
        assert ver["data"]["template_id"].startswith("mock-")
        assert rt._store.active_for_user("U001").template_id == ver["data"]["template_id"]
        assert b_state["results"][-1]["status"] == "completed"
        assert b_state["results"][-1]["template_id"] == ver["data"]["template_id"]
        assert b_state["results"][-1]["template_version"] == "1"
    finally:
        api_srv.shutdown()
        api_srv.server_close()
        api_thr.join(timeout=2)
        b_srv.shutdown()
        b_srv.server_close()
        b_thr.join(timeout=2)


def test_registration_api_photo_upload_mode_batch(tmp_path):
    enroll_id = str(uuid4())
    dev_key = "dev-key-secret"
    api_key = "desktop-api-secret"
    b_srv, b_thr, b_state = _start_backend_stub(dev_key, enroll_id)
    backend = SentryBackendV1Client(
        base_url=f"http://127.0.0.1:{b_srv.server_address[1]}",
        device_key=dev_key,
        producer_id="demo-face-cam-01",
        mock_mode=True,
    )

    poses = ["frontal", "slight_left", "far_left", "slight_right", "far_right", "up", "down"]
    doubled = [p for p in poses for _ in range(2)] + ["frontal", "frontal"]

    class _SeqDet:
        def __init__(self):
            self._idx = 0

        def detect(self, image_bgr):
            p = doubled[min(self._idx, len(doubled) - 1)]
            self._idx += 1
            return (_synthetic_det_for_pose(p),)

    class _SeqEmb:
        def __init__(self):
            self._base = FakeEmbedder(preprocessing_version="arcface-112-1")
            self._n = 0

        @property
        def spec(self):
            return self._base.spec

        def embed(self, aligned_bgr):
            self._n += 1
            return self._base.synthetic_embedding("U002", sample=200 + self._n, noise=0.22)

        def embed_batch(self, aligned_bgrs):
            return [self.embed(x) for x in aligned_bgrs]

    rt = RegistrationApiRuntime(
        backend_client=backend,
        api_key=api_key,
        store_dir=tmp_path / "reg_upload_store",
        detector=_SeqDet(),
        embedder=_SeqEmb(),
        mock_mode=True,
    )
    api_srv = create_registration_api_server("127.0.0.1", 0, runtime=rt)
    api_thr = threading.Thread(target=api_srv.serve_forever, daemon=True)
    api_thr.start()
    base = f"http://127.0.0.1:{api_srv.server_address[1]}"

    try:
        code, started = _http_call(
            f"{base}/api/v1/registration/start",
            key=api_key,
            payload={
                "enrollment_id": enroll_id,
                "user_code": "U002",
                "consent_ref": "consent-u002",
                "capture_mode": "photo_upload",
            },
        )
        assert code == 200 and started["data"]["capture_mode"] == "photo_upload"
        assert started["data"]["min_per_pose"] == 1 and started["data"]["min_samples"] == 7
        rid = started["data"]["registration_id"]

        # Upload all 7 multi-angle photos in 1 batch request
        code, up = _http_call(
            f"{base}/api/v1/registration/upload_photos",
            key=api_key,
            payload={"registration_id": rid, "images_base64": [_jpeg_b64(seed=30 + i) for i in range(7)]},
        )
        assert code == 200 and up["data"]["accepted_in_batch"] == 7
        assert up["data"]["ready_to_finalize"] is True

        code, fin = _http_call(f"{base}/api/v1/registration/finalize", key=api_key, payload={"registration_id": rid})
        assert code == 200 and fin["data"]["status"] == "ready_for_verification"

        code, ver = _http_call(
            f"{base}/api/v1/registration/verify",
            key=api_key,
            payload={"registration_id": rid, "probe_images_base64": [_jpeg_b64(95), _jpeg_b64(96)]},
        )
        assert code == 200 and ver["data"]["verified"] is True
        assert b_state["results"][-1]["status"] == "completed"
    finally:
        api_srv.shutdown()
        api_srv.server_close()
        api_thr.join(timeout=2)
        b_srv.shutdown()
        b_srv.server_close()
        b_thr.join(timeout=2)
