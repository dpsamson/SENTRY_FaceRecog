"""Unit and HTTP tests for the SENTRY hybrid single-page demo webapp."""
from __future__ import annotations

import json
import threading
from urllib.request import ProxyHandler, Request, build_opener

import pytest

from face_recognition.demo_webapp.backend import DemoRuntime, create_demo_server

_DIRECT_OPENER = build_opener(ProxyHandler({}))


def _http_json(url: str, payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    with _DIRECT_OPENER.open(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_demo_runtime_register_recognize_privacy_and_withdraw(tmp_path):
    rt = DemoRuntime(runtime_dir=tmp_path / "demo_runtime")
    st = rt.status()
    assert st["synthetic_ready"] is True

    # Register U008 with Display Name stored locally outside Git
    started = rt.start_registration(
        mode="synthetic",
        user_code="U008",
        display_name="Engr. Test Faculty",
        consent_ref="synthetic-fixture",
    )
    rid = started["registration_id"]
    for pose in ("frontal", "slight_left", "far_left", "slight_right", "far_right", "up", "down"):
        for _ in range(5):
            fres = rt.submit_registration_frame(registration_id=rid, synthetic_pose=pose)
            assert fres["accepted"] is True

    fin = rt.finalize_registration(registration_id=rid)
    assert fin["status"] == "ready_for_verification" and fin["samples_kept"] == 35

    act = rt.verify_and_activate(registration_id=rid)
    assert act["verified"] is True
    assert act["receipt"]["user_code"] == "U008"
    assert act["receipt"]["template_version"] == 1

    # Recognize U008 -> UI gets Display Name, but wire FACE JSON stays strictly UUID-only!
    rec = rt.recognize(
        mode="synthetic",
        lane_id="lane-car-in",
        synthetic_scenario="registered",
        synthetic_user_code="U008",
    )
    assert rec["recognition_status"] == "matched"
    assert rec["display_name"] == "Engr. Test Faculty"
    assert rec["user_code"] == "U008"
    assert rec["similarity_score"] > 0.7
    wire = json.dumps(rec["face_event"])
    assert "Engr. Test Faculty" not in wire
    assert "embedding" not in wire and "image" not in wire

    # No-face triggers server-side early exit (saves heavy embedding)
    nf = rt.recognize(mode="synthetic", synthetic_scenario="no_face")
    assert nf["recognition_status"] == "no_face"
    assert nf["early_exit_saved_embedding"] is True
    assert nf["saved_heavy_embeddings"] >= 1

    # Withdraw U008 -> immediately blocks recognition
    w = rt.withdraw_user(mode="synthetic", user_code="U008")
    assert w["receipt"]["status"] == "withdrawn"
    after = rt.recognize(
        mode="synthetic",
        synthetic_scenario="registered",
        synthetic_user_code="U008",
    )
    assert after["recognition_status"] != "matched"
    assert after["display_name"] is None


def test_demo_http_server_serves_html_and_api(tmp_path):
    rt = DemoRuntime(runtime_dir=tmp_path / "http_runtime")
    server = create_demo_server("127.0.0.1", 0, runtime=rt)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with _DIRECT_OPENER.open(base + "/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "SENTRY Facial Recognition" in html
            assert "Auto-Pause on No Face" in html

        code, status = _http_json(base + "/api/status")
        assert code == 200 and status["synthetic_ready"] is True

        code, seeded = _http_json(base + "/api/seed_synthetic", {})
        assert code == 200 and seeded["active_count"] == 3

        code, gal = _http_json(base + "/api/gallery?mode=synthetic")
        assert code == 200 and len(gal["users"]) == 3
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
