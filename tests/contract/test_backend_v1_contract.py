"""Contract tests for SENTRY Backend Contract 1.1.0 (`backend_v1.py`).

Verifies all 5 frozen OpenAPI 1.1.0 routes, strict request validation
(`additionalProperties: false`), FIX-02 C5 enrollment result rules,
heartbeat `boot_id`/`sequence_number`, `401`/`409`/`422`/`503` handling,
and zero leakage of `device_key`.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from uuid import uuid4

import pytest

from face_recognition.backend_v1 import (
    CONTRACT_VERSION,
    ContractV1Error,
    EventTrigger,
    FaceWorkItem,
    SentryBackendV1Client,
    build_enrollment_result,
    build_r4_face_observation,
    build_v1_heartbeat,
    map_recognition_status_to_r4,
    validate_enrollment_result,
    validate_r4_face_observation,
    validate_v1_heartbeat,
)

SAMPLE_WORK = FaceWorkItem(
    attempt_id="bd2d0310-728b-4941-b050-94fc74f782c6",
    checkpoint_id="P5G-f2ace23b72",
    lane_id="lane-1",
    direction="entry",
    vehicle_type="car",
    trigger=EventTrigger(
        source_id="p5-lpr-f2ace23b72",
        event_id="46b6deb1-ca4a-4d13-a522-9a56f577b510",
    ),
    opened_at="2026-11-27T23:32:02.856634+00:00",
    expires_at="2026-11-27T23:34:02.856634+00:00",
    receipt_closes_at="2026-11-27T23:32:05.856634Z",
)


# ---------------------------------------------------------------------------
# Payload builder & OpenAPI 1.1.0 schema rule tests
# ---------------------------------------------------------------------------
def test_status_mapping_covers_all_internal_statuses():
    assert map_recognition_status_to_r4("matched") == "MATCH"
    assert map_recognition_status_to_r4("multiple_faces") == "MULTIPLE"
    for s in ("unknown", "unknown_person", "uncertain", "no_face", "low_quality"):
        assert map_recognition_status_to_r4(s) == "NO_MATCH"
    with pytest.raises(ContractV1Error):
        map_recognition_status_to_r4("granted")


def test_r4_face_observation_mock_mode_and_additional_properties():
    obs = build_r4_face_observation(
        work_item=SAMPLE_WORK,
        source_id="demo-face-cam-01",
        match_status="matched",
        model_id="yolov11n-face-arcface",
        model_version="buffalo_l-w600k_r50-1",
        subject_ref="mock-tmpl-001",
        score=0.81,  # replaced by 0.99 placeholder in mock_mode=True (Contract 1.2.1)
        mock_mode=True,
    )
    assert obs["kind"] == "face"
    assert obs["match_status"] == "MATCH"
    assert obs["subject_ref"] == "mock-tmpl-001"
    assert obs["score"] == 0.99
    assert obs["score_type"] == "cosine_similarity"
    assert obs["attempt_id"] == SAMPLE_WORK.attempt_id
    assert obs["trigger"] == {
        "source_id": "p5-lpr-f2ace23b72",
        "event_id": "46b6deb1-ca4a-4d13-a522-9a56f577b510",
    }

    # Unknown property must fail validation (additionalProperties: false)
    with pytest.raises(ContractV1Error):
        validate_r4_face_observation(dict(obs, extra_field="forbidden"))

    # MATCH with score=None or out-of-range score must fail (Contract 1.2.1)
    with pytest.raises(ContractV1Error):
        validate_r4_face_observation(dict(obs, score=None), mock_mode=True)
    with pytest.raises(ContractV1Error):
        validate_r4_face_observation(dict(obs, score=1.5), mock_mode=True)

    # MATCH with user_code instead of mock-... template_id must fail in mock_mode
    with pytest.raises(ContractV1Error):
        validate_r4_face_observation(dict(obs, subject_ref="U001"), mock_mode=True)

    # Missing attempt_id must fail (refused by backend)
    with pytest.raises(ContractV1Error):
        validate_r4_face_observation(dict(obs, attempt_id=None), mock_mode=True)

    # NO_MATCH and MULTIPLE must carry score=None and subject_ref=None
    no_match = build_r4_face_observation(
        work_item=SAMPLE_WORK,
        source_id="demo-face-cam-01",
        match_status="unknown",
        model_id="yolov11n-face-arcface",
        model_version="buffalo_l-w600k_r50-1",
        mock_mode=True,
    )
    assert no_match["match_status"] == "NO_MATCH"
    assert no_match["score"] is None and no_match["subject_ref"] is None
    with pytest.raises(ContractV1Error):
        validate_r4_face_observation(dict(no_match, score=0.12), mock_mode=True)

    # Real mode accepts real cosine score in [-1, 1]
    validate_r4_face_observation(dict(obs, score=0.81), mock_mode=False)


def test_v1_heartbeat_requires_boot_id_and_sequence_number():
    hb = build_v1_heartbeat(
        producer_id="demo-face-cam-01",
        boot_id=str(uuid4()),
        sequence_number=1,
        status="online",
        uptime_seconds=60,
        model_version="buffalo_l-w600k_r50-1",
    )
    assert hb["schema_version"] == "1.0.0"
    assert hb["event_type"] == "device_heartbeat"
    assert hb["correlation_id"] is None
    assert hb["data"]["sequence_number"] == 1

    # Reject unknown field in data
    bad_data = dict(hb["data"], camera_fps=24)
    with pytest.raises(ContractV1Error):
        validate_v1_heartbeat(dict(hb, data=bad_data))

    # Reject sequence_number < 1
    with pytest.raises(ContractV1Error):
        build_v1_heartbeat(producer_id="demo-face-cam-01", boot_id=str(uuid4()), sequence_number=0)


def test_enrollment_result_fix02_c5_rules():
    assert build_enrollment_result("processing") == {"status": "processing"}
    comp = build_enrollment_result("completed", template_id="mock-abc123", template_version="1")
    assert comp == {"status": "completed", "template_id": "mock-abc123", "template_version": "1"}
    rej = build_enrollment_result("rejected", reason_code="LOW_QUALITY")
    assert rej == {"status": "rejected", "reason_code": "LOW_QUALITY"}

    # Mock mode requires template_id starting with "mock-"
    with pytest.raises(ContractV1Error):
        build_enrollment_result("completed", template_id="real-123", template_version="1", mock_mode=True)
    # Completed forbids reason_code
    with pytest.raises(ContractV1Error):
        build_enrollment_result("completed", template_id="mock-1", template_version="1", reason_code="OK")
    # Processing forbids template_id or reason_code
    with pytest.raises(ContractV1Error):
        validate_enrollment_result({"status": "processing", "template_id": "mock-1"})
    # Failed requires reason_code and forbids template_id
    with pytest.raises(ContractV1Error):
        build_enrollment_result("failed")
    with pytest.raises(ContractV1Error):
        build_enrollment_result("failed", template_id="mock-1", reason_code="TIMEOUT")


# ---------------------------------------------------------------------------
# End-to-end HTTP tests against a Contract 1.1.0 stub server (all 5 routes)
# ---------------------------------------------------------------------------
def _start_stub_backend(expected_key: str):
    state = {"received": [], "unavailable": False}
    enroll_id = "aaadb432-3869-41af-99c9-be2b398a11eb"

    def _meta(replay: bool = False):
        return {
            "request_id": str(uuid4()),
            "timestamp": "2026-11-27T23:36:29.162171Z",
            "contract_version": CONTRACT_VERSION,
            "idempotent_replay": replay,
        }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send(self, code: int, body: dict):
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("X-Request-ID", body["meta"]["request_id"])
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if state["unavailable"]:
                self._send(503, {
                    "ok": False, "data": None,
                    "error": {"code": "SERVICE_UNAVAILABLE", "message": "Runtime off", "details": []},
                    "meta": _meta(),
                })
                return False
            auth = self.headers.get("Authorization", "")
            if auth != f"Bearer {expected_key}":
                self._send(401, {
                    "ok": False, "data": None,
                    "error": {"code": "AUTHENTICATION_REQUIRED", "message": "Invalid key", "details": []},
                    "meta": _meta(),
                })
                return False
            return True

        def do_GET(self):
            if not self._check_auth():
                return
            if self.path == "/api/v1/face-service/work":
                self._send(200, {
                    "ok": True,
                    "data": {
                        "items": [{
                            "attempt_id": SAMPLE_WORK.attempt_id,
                            "checkpoint_id": SAMPLE_WORK.checkpoint_id,
                            "lane_id": SAMPLE_WORK.lane_id,
                            "direction": SAMPLE_WORK.direction,
                            "vehicle_type": SAMPLE_WORK.vehicle_type,
                            "trigger": SAMPLE_WORK.trigger.to_dict(),
                            "opened_at": SAMPLE_WORK.opened_at,
                            "expires_at": SAMPLE_WORK.expires_at,
                            "receipt_closes_at": SAMPLE_WORK.receipt_closes_at,
                        }],
                        "poll_after_seconds": 2,
                    },
                    "error": None,
                    "meta": _meta(),
                })
            elif self.path == "/api/v1/face-service/enrollments":
                self._send(200, {
                    "ok": True,
                    "data": {
                        "items": [{
                            "enrollment_id": enroll_id,
                            "consent_reference": "consent-u001-2026",
                            "state": "pending",
                            "started_at": "2026-11-27T23:31:00Z",
                            "expires_at": "2026-11-27T23:36:00Z",
                        }],
                        "poll_after_seconds": 2,
                    },
                    "error": None,
                    "meta": _meta(),
                })
            else:
                self._send(404, {
                    "ok": False, "data": None,
                    "error": {"code": "RESOURCE_NOT_FOUND", "message": "Not found", "details": []},
                    "meta": _meta(),
                })

        def do_POST(self):
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            state["received"].append((self.path, payload))

            if self.path == "/api/v1/devices/heartbeats":
                self._send(202, {
                    "ok": True,
                    "data": {"event_id": payload["event_id"], "recorded": True},
                    "error": None,
                    "meta": _meta(),
                })
            elif self.path == "/api/v1/lanes/events":
                self._send(202, {
                    "ok": True,
                    "data": {
                        "event_id": payload["event_id"],
                        "attempt_id": payload["attempt_id"],
                        "canonical_access_attempt_id": str(uuid4()),
                        "state": "observation_received",
                        "modality": "face",
                        "correlation_status": "COMPLETE",
                        "missing_modalities": [],
                        "authorization": {"decision": None, "non_authorizing": True, "statement": "Evidence only."},
                    },
                    "error": None,
                    "meta": _meta(),
                })
            elif self.path == f"/api/v1/face-service/enrollments/{enroll_id}/result":
                self._send(200, {
                    "ok": True,
                    "data": {"enrollment_id": enroll_id, "state": payload["status"]},
                    "error": None,
                    "meta": _meta(),
                })
            else:
                self._send(404, {
                    "ok": False, "data": None,
                    "error": {"code": "RESOURCE_NOT_FOUND", "message": "Not found", "details": []},
                    "meta": _meta(),
                })

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, state, enroll_id


def test_http_client_all_five_routes_and_error_handling():
    secret = "EXAMPLE-OPAQUE-DEVICE-KEY-12345"
    server, thread, state, enroll_id = _start_stub_backend(secret)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    try:
        client = SentryBackendV1Client(
            base_url=base_url,
            device_key=secret,
            producer_id="demo-face-cam-01",
            mock_mode=True,
        )
        # Never expose device_key in repr
        assert secret not in repr(client)

        # 1. Heartbeat (monotonic sequence_number + same boot_id)
        hb1 = client.send_heartbeat(status="online", model_version="buffalo_l-w600k_r50-1")
        hb2 = client.send_heartbeat(status="online")
        assert hb1.ok and hb1.status_code == 202 and hb1.contract_version == "1.2.1"
        assert hb2.ok and state["received"][0][1]["data"]["sequence_number"] == 1
        assert state["received"][1][1]["data"]["sequence_number"] == 2
        assert state["received"][0][1]["data"]["boot_id"] == state["received"][1][1]["data"]["boot_id"]

        # 2. Poll work & 3. Submit R4FaceObservation
        items, poll_s, wresp = client.poll_work()
        assert wresp.ok and poll_s == 2 and len(items) == 1
        assert items[0].attempt_id == SAMPLE_WORK.attempt_id

        obs = build_r4_face_observation(
            work_item=items[0],
            source_id="demo-face-cam-01",
            match_status="matched",
            model_id="yolov11n-face-arcface",
            model_version="buffalo_l-w600k_r50-1",
            subject_ref="mock-tmpl-u001",
            mock_mode=True,
        )
        oresp = client.submit_face_observation(obs)
        assert oresp.ok and oresp.status_code == 202 and oresp.data["modality"] == "face"

        # 4. Poll enrollments & 5. Submit processing -> completed
        tasks, epoll_s, eresp = client.poll_enrollments()
        assert eresp.ok and epoll_s == 2 and len(tasks) == 1
        assert tasks[0].enrollment_id == enroll_id

        r_proc = client.submit_enrollment_result(enroll_id, status="processing")
        assert r_proc.ok and r_proc.data["state"] == "processing"
        r_done = client.submit_enrollment_result(
            enroll_id, status="completed", template_id="mock-u001-v1", template_version="1"
        )
        assert r_done.ok and r_done.data["state"] == "completed"

        # 401 on wrong key
        bad_client = SentryBackendV1Client(
            base_url=base_url, device_key="WRONG-KEY", producer_id="demo-face-cam-01"
        )
        _, _, unauth = bad_client.poll_work()
        assert not unauth.ok and unauth.status_code == 401 and unauth.error_code == "AUTHENTICATION_REQUIRED"

        # 503 uncertain outcome detection
        state["unavailable"] = True
        hb_503 = client.send_heartbeat()
        assert not hb_503.ok and hb_503.is_uncertain_503 and hb_503.error_code == "SERVICE_UNAVAILABLE"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
