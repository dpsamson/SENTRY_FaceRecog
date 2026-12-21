"""Unit and HTTP tests for the standalone SENTRY Real-Data Evaluation Studio webapp."""
from __future__ import annotations

import base64
import json
import threading
import time
from urllib.request import ProxyHandler, Request, build_opener

import cv2
import numpy as np

from face_recognition.detection import FaceDetection
from face_recognition.embeddings import Embedding, FakeEmbedder
from face_recognition.eval_webapp.backend import EvalRuntime, create_eval_server

_DIRECT_OPENER = build_opener(ProxyHandler({}))
_TINY_PNG_DATA_URL = (
    "data:image/png;base64,"
    + base64.b64encode(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    ).decode("ascii")
)


def _http_json(url: str, payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    with _DIRECT_OPENER.open(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _det_for_pose(pose_bin: str) -> FaceDetection:
    left_eye = np.array([92.0, 96.0], dtype=np.float32)
    right_eye = np.array([148.0, 96.0], dtype=np.float32)
    yaw = {
        "frontal": 0.0,
        "slight_left": 0.18,
        "far_left": 0.32,
        "slight_right": -0.18,
        "far_right": -0.32,
        "up": 0.0,
        "down": 0.0,
    }[pose_bin]
    pitch = {
        "frontal": 0.54,
        "slight_left": 0.54,
        "far_left": 0.54,
        "slight_right": 0.54,
        "far_right": 0.54,
        "up": 0.40,
        "down": 0.64,
    }[pose_bin]
    lm = np.array(
        [
            left_eye,
            right_eye,
            [120.0 + yaw * 56.0, 96.0 + pitch * 56.0],
            [98.0, 152.0],
            [142.0, 152.0],
        ],
        dtype=np.float32,
    )
    return FaceDetection(box=(60.0, 56.0, 120.0, 132.0), landmarks=lm, score=0.98)


def _make_face_data_url(*, mask: bool = False, glasses: bool = False, seed: int = 1) -> str:
    """Create a skin-toned 240x240 JPEG data URL compatible with _det_for_pose('frontal')."""
    rng = np.random.default_rng(seed)
    img = np.full((240, 240, 3), (130, 158, 200), dtype=np.int16)
    img += rng.integers(-14, 15, size=(240, 240, 3), dtype=np.int16)
    img = np.clip(img, 0, 255).astype(np.uint8)
    # Eyes & mouth details
    cv2.circle(img, (92, 96), 5, (40, 38, 36), -1)
    cv2.circle(img, (148, 96), 5, (40, 38, 36), -1)
    cv2.line(img, (98, 152), (142, 152), (95, 100, 165), 3)
    if glasses:
        cv2.rectangle(img, (72, 84), (110, 108), (18, 18, 18), 3)
        cv2.rectangle(img, (130, 84), (168, 108), (18, 18, 18), 3)
        cv2.line(img, (110, 94), (130, 94), (18, 18, 18), 3)
    if mask:
        pts = np.array([[74, 118], [120, 112], [166, 118], [168, 184], [72, 184]], dtype=np.int32)
        cv2.fillPoly(img, [pts], (215, 165, 95))
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(bytes(buf)).decode("ascii")


class _ControllableDetector:
    def __init__(self) -> None:
        self.pose = "frontal"

    def detect(self, image_bgr: np.ndarray):
        return [_det_for_pose(self.pose)]


class _ControllableEmbedder:
    def __init__(self) -> None:
        self._base = FakeEmbedder(preprocessing_version="arcface-112-1")
        self.user_code = "U001"
        self._seq = 0

    @property
    def spec(self):
        return self._base.spec

    def embed(self, aligned_bgr: np.ndarray) -> Embedding:
        self._seq += 1
        return self._base.synthetic_embedding(self.user_code, sample=self._seq, noise=0.14)

    def embed_batch(self, aligned_bgrs):
        return [self.embed(x) for x in aligned_bgrs]


def _enroll_user(rt: EvalRuntime, det: _ControllableDetector, emb: _ControllableEmbedder, code: str, label: str) -> None:
    emb.user_code = code
    started = rt.start_registration(user_code=code, local_label=label)
    rid = started["registration_id"]
    seed = 10
    for pose in ("frontal", "slight_left", "far_left", "slight_right", "far_right", "up", "down"):
        det.pose = pose
        for _ in range(5):
            seed += 1
            time.sleep(0.045)
            res = rt.submit_registration_frame(registration_id=rid, image_data_url=_make_face_data_url(seed=seed))
            assert res["accepted"] is True, res
    fin = rt.finalize_registration(registration_id=rid)
    assert fin["status"] == "ready_for_verification", fin
    det.pose = "frontal"
    act = rt.verify_and_activate(
        registration_id=rid,
        probe_data_urls=[_make_face_data_url(seed=901), _make_face_data_url(seed=902)],
    )
    assert act["verified"] is True, act


def test_eval_studio_incremental_rescoring_mask_gate_export_and_purge(tmp_path):
    det = _ControllableDetector()
    emb = _ControllableEmbedder()
    runtime_dir = tmp_path / "eval_private"
    export_dir = tmp_path / "paper_eval"

    rt = EvalRuntime(runtime_dir=runtime_dir, export_dir=export_dir, detector=det, embedder=emb)
    assert rt.status()["ready"] is True
    assert rt.status()["next_user_code"] == "U001"

    # 1. Enroll U001 (with local nickname that must NEVER appear in exports)
    _enroll_user(rt, det, emb, "U001", "Secret Student One")

    # 2. Immediately record U001 test probes BEFORE U002 is enrolled (1-sitting workflow!)
    det.pose = "frontal"
    emb.user_code = "U001"
    for i in range(3):
        r = rt.capture_probe(
            image_data_url=_make_face_data_url(seed=200 + i),
            expected_user_code="U001",
            condition="normal",
            burst_id="b-u001-normal",
        )
        assert r["grade"] == "CORRECT_MATCH"

    # Record glasses probe for U001 (must pass mask gate AND match U001)
    r_gl = rt.capture_probe(
        image_data_url=_make_face_data_url(glasses=True, seed=250),
        expected_user_code="U001",
        condition="glasses",
        burst_id="b-u001-glasses",
    )
    assert r_gl["face_covered"] is False
    assert r_gl["grade"] == "CORRECT_MATCH"

    # Record mask_covered probe for U001 (must be caught by mask gate and excluded from ROC/ID)
    r_mk = rt.capture_probe(
        image_data_url=_make_face_data_url(mask=True, seed=260),
        expected_user_code="U001",
        condition="mask_covered",
        burst_id="b-u001-mask",
    )
    assert r_mk["face_covered"] is True
    assert r_mk["grade"] == "MASK_CAUGHT"

    # 3. Now enroll U002 + record U002 probes + UNKNOWN classmate probes
    _enroll_user(rt, det, emb, "U002", "Secret Student Two")
    det.pose = "frontal"
    emb.user_code = "U002"
    for i in range(3):
        r = rt.capture_probe(
            image_data_url=_make_face_data_url(seed=300 + i),
            expected_user_code="U002",
            condition="normal",
            burst_id="b-u002-normal",
        )
        assert r["grade"] == "CORRECT_MATCH"

    emb.user_code = "U099"  # unregistered classmate
    for i in range(4):
        r = rt.capture_probe(
            image_data_url=_make_face_data_url(seed=400 + i),
            expected_user_code=None,
            condition="normal",
            burst_id="b-unknown",
        )
        assert r["grade"] == "CORRECT_UNKNOWN_REJECT"

    # 4. Verify live 1-to-N re-scoring across BOTH enrolled users + unknowns!
    summary = rt.eval_summary()
    rep = summary["report"]
    assert rep["enrolled_participants"] == 2
    assert rep["protocol_only"] is False
    # 7 known probes (4 for U001 + 3 for U002; mask probe excluded!) + 4 unknown = 11 open-set probes
    assert rep["identification"]["denominators"]["known_probes"] == 7
    assert rep["identification"]["denominators"]["unknown_probes"] == 4
    assert rep["identification"]["rates"]["identification_accuracy"] == 1.0
    assert rep["identification"]["rates"]["unknown_detection_rate"] == 1.0
    # Pairwise trials: 7 genuine + (7*1 cross-user + 4*2 unknown) = 15 impostor trials!
    assert rep["operating_point"]["genuine_trials"] == 7
    assert rep["operating_point"]["impostor_trials"] == 15
    assert rep["operating_point"]["far"] == 0.0
    assert rep["roc_auc"] >= 0.99
    assert rep["mask_glasses_gate"]["glasses"]["flagged_face_covered"] == 0
    assert rep["mask_glasses_gate"]["mask_covered"]["flagged_face_covered"] == 1
    assert rep["mask_glasses_gate"]["mask_covered"]["detection_rate"] == 1.0
    assert set(summary["charts_svg"]) == {"roc_curve", "far_frr_vs_threshold", "open_set_breakdown", "stage_latency"}

    # 5. Verify probes.enc is AES-256-GCM ciphertext (never plaintext!) and survives restart
    raw_enc = (runtime_dir / "probes.enc").read_bytes()
    assert b"b-u001-normal" not in raw_enc
    assert b"Secret Student" not in raw_enc

    rt_reloaded = EvalRuntime(runtime_dir=runtime_dir, export_dir=export_dir, detector=det, embedder=emb)
    assert rt_reloaded.status()["counts"]["enrolled_active"] == 2
    assert rt_reloaded.status()["counts"]["total_probes"] == 12

    # 6. Export paper bundle (SVGs + PNGs + JSON + 5 CSVs) and verify ZERO PII/biometrics leaked
    exp = rt_reloaded.export_paper_bundle(
        png_data_urls={
            "roc_curve": _TINY_PNG_DATA_URL,
            "far_frr_vs_threshold": _TINY_PNG_DATA_URL,
            "open_set_breakdown": _TINY_PNG_DATA_URL,
            "stage_latency": _TINY_PNG_DATA_URL,
        }
    )
    assert len(exp["svg_files"]) == 4
    assert len(exp["png_files"]) == 4
    assert len(exp["csv_files"]) == 5
    for f in (export_dir / "eval_report.json", *[export_dir / c for c in exp["csv_files"]]):
        txt = f.read_text(encoding="utf-8")
        assert "Secret Student" not in txt
        assert "vector" not in txt

    # 7. Undo burst & clear all probes (keeping enrolled participants!)
    del_res = rt_reloaded.delete_burst(burst_id="b-u001-mask")
    assert del_res["removed_probes"] == 1
    assert rt_reloaded.status()["counts"]["mask_probes"] == 0

    clr = rt_reloaded.clear_all_probes()
    assert clr["cleared"] is True and clr["removed_probes"] == 11
    assert rt_reloaded.status()["counts"]["total_probes"] == 0
    assert rt_reloaded.status()["counts"]["enrolled_active"] == 2  # enrolled people preserved!

    # 8. RA 10173 1-click purge wipes temporary biometrics while preserving exported paper bundle!
    purged = rt_reloaded.purge_biometrics()
    assert purged["purged"] is True
    assert rt_reloaded.status()["counts"]["enrolled_active"] == 0
    assert rt_reloaded.status()["counts"]["total_probes"] == 0
    assert (export_dir / "eval_report.json").is_file()
    assert (export_dir / "charts" / "roc_curve.svg").is_file()
    assert (export_dir / "charts" / "roc_curve.png").is_file()


def test_eval_http_server_serves_ui_and_endpoints(tmp_path):
    det = _ControllableDetector()
    emb = _ControllableEmbedder()
    rt = EvalRuntime(
        runtime_dir=tmp_path / "http_eval",
        export_dir=tmp_path / "http_export",
        detector=det,
        embedder=emb,
    )
    server = create_eval_server("127.0.0.1", 0, runtime=rt)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with _DIRECT_OPENER.open(base + "/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "SENTRY Real-Data Evaluation Studio" in html
            assert "Auto-Capture Test Burst" in html

        code, st = _http_json(base + "/api/status")
        assert code == 200 and st["ready"] is True
        assert st["policy"]["accept_threshold"] == 0.65

        code, ev = _http_json(base + "/api/eval/summary")
        assert code == 200 and "charts_svg" in ev

        code, exp = _http_json(base + "/api/eval/export", {"png_data_urls": {"roc_curve": _TINY_PNG_DATA_URL}})
        assert code == 200 and len(exp["svg_files"]) == 4 and exp["png_files"] == ["charts/roc_curve.png"]

        code, pg = _http_json(base + "/api/eval/purge", {})
        assert code == 200 and pg["purged"] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
