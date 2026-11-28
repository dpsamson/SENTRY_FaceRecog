"""Unit and scenario tests for Phase 5A new-user face registration."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pytest

from face_recognition.detection import FaceDetection, FakeDetector
from face_recognition.embeddings import Embedding, EmbeddingSpec, FakeEmbedder
from face_recognition.preprocessing import PreprocessingConfig
from face_recognition.registration import (
    SYNTHETIC_CONSENT_REF,
    FileConsentRegistry,
    InMemoryConsentRegistry,
    PoseBinConfig,
    RegistrationConfig,
    RegistrationError,
    RegistrationService,
    classify_pose_bin,
)
from face_recognition.template_store import LocalProtectedTemplateStore, generate_store_key
from face_recognition.utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
ENTRY_CONFIG = REPO_ROOT / "configs" / "entry.example.yaml"
START = datetime(2026, 11, 24, 2, 0, 0, tzinfo=timezone.utc)
ALL_POSES = ("frontal", "slight_left", "far_left", "slight_right", "far_right", "up", "down")


def _good_frame(seed: int = 0, size: int = 240) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((size, size, 3), 128, dtype=np.uint8)
    noise = rng.integers(-45, 46, size=(size, size, 3), dtype=np.int16)
    img = np.clip(base.astype(np.int16) + noise, 25, 230).astype(np.uint8)
    for k in range(30, size - 30, 14):
        cv2.line(img, (k, 30), (k, size - 30), (60, 180, 120), 1)
        cv2.line(img, (30, k), (size - 30, k), (180, 80, 160), 1)
    return img


def _det_for_pose(pose_bin: str) -> FaceDetection:
    left_eye = np.array([92.0, 96.0], dtype=np.float32)
    right_eye = np.array([148.0, 96.0], dtype=np.float32)
    eye_dist = 56.0
    vertical = 56.0
    yaw = {
        "frontal": 0.0,
        "left": 0.20,
        "right": -0.20,
        "slight_left": 0.18,
        "far_left": 0.32,
        "slight_right": -0.18,
        "far_right": -0.32,
        "up": 0.0,
        "down": 0.0,
    }[pose_bin]
    pitch = {
        "frontal": 0.54,
        "left": 0.54,
        "right": 0.54,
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
            [120.0 + yaw * eye_dist, 96.0 + pitch * vertical],
            [98.0, 152.0],
            [142.0, 152.0],
        ],
        dtype=np.float32,
    )
    return FaceDetection(box=(60.0, 56.0, 120.0, 132.0), landmarks=lm, score=0.98)


class SequencedDetector:
    def __init__(self, responses: Sequence[Sequence[FaceDetection]]):
        self._responses = list(responses)
        self._idx = 0

    def detect(self, image_bgr: np.ndarray) -> Sequence[FaceDetection]:
        res = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return list(res)


class ScriptedEmbedder:
    """Returns a scripted sequence of Embedding objects for deterministic unit tests."""

    def __init__(self, embeddings: Sequence[Embedding], spec: EmbeddingSpec):
        self._embeddings = list(embeddings)
        self._spec = spec
        self._idx = 0

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    def embed(self, aligned_bgr: np.ndarray) -> Embedding:
        emb = self._embeddings[min(self._idx, len(self._embeddings) - 1)]
        self._idx += 1
        return emb

    def embed_batch(self, aligned_bgrs: Sequence[np.ndarray]) -> list[Embedding]:
        return [self.embed(img) for img in aligned_bgrs]


@pytest.fixture
def merged_cfg():
    return load_config(ENTRY_CONFIG)


@pytest.fixture
def preproc_cfg(merged_cfg):
    return PreprocessingConfig.from_config(merged_cfg)


@pytest.fixture
def reg_cfg(merged_cfg):
    return replace(
        RegistrationConfig.from_config(merged_cfg),
        min_samples=7,
        min_samples_per_pose_bin=1,
        min_frame_spacing_seconds=0.5,
        min_embedding_distance=0.02,
    )


@pytest.fixture
def base_embedder(preproc_cfg):
    return FakeEmbedder(preprocessing_version=preproc_cfg.version)


@pytest.fixture
def store_key():
    return generate_store_key()


@pytest.fixture
def template_store(tmp_path, base_embedder, store_key):
    return LocalProtectedTemplateStore(
        tmp_path / "private_templates",
        spec=base_embedder.spec,
        key=store_key,
        demo_mode=True,
        model_sha256="b" * 64,
    )


def _register_user(
    service: RegistrationService,
    user_code: str,
    consent_ref: str = SYNTHETIC_CONSENT_REF,
    clock_box: list[datetime] | None = None,
    count: int = 7,
):
    now = clock_box[0] if clock_box else START
    session = service.start_session(user_code, consent_ref, "op-01")
    for i in range(count):
        t = now + timedelta(seconds=float(i + 1))
        if clock_box is not None:
            clock_box[0] = t
        res = service.submit_frame(session, _good_frame(seed=i + 1), t)
        assert res.accepted, f"expected frame {i} accepted, got {res.reason}"
    reg = service.finalize(session)
    assert reg.status == "ready_for_verification", f"finalize failed: {reg}"
    ver = service.verify(session, [_good_frame(seed=90), _good_frame(seed=91)])
    assert ver.verified, f"verify failed: {ver}"
    return service.activate(session)


def _best_gallery_match(store: LocalProtectedTemplateStore, query: np.ndarray) -> tuple[str | None, float]:
    best_code = None
    best_sim = -1.0
    for rec in store.active_templates():
        sims = [float(np.dot(query, rec.vector))] + [float(np.dot(query, ex)) for ex in rec.exemplars]
        score = max(sims)
        if score > best_sim:
            best_sim = score
            best_code = rec.user_code
    return best_code, best_sim


# --------------------------------------------------------------- unit checks
def test_pose_bin_assignment():
    # Legacy 5-bin mode (unmirrored IP camera: subject turns left -> yaw > 0)
    cfg5 = PoseBinConfig(yaw_threshold=0.12, yaw_far_threshold=None, pitch_up_threshold=0.43, pitch_down_threshold=0.57)
    assert classify_pose_bin(0.0, 0.50, cfg5) == "frontal"
    assert classify_pose_bin(0.18, 0.50, cfg5) == "left"
    assert classify_pose_bin(-0.18, 0.50, cfg5) == "right"
    assert classify_pose_bin(0.02, 0.38, cfg5) == "up"
    assert classify_pose_bin(-0.02, 0.62, cfg5) == "down"

    # 7-bin mode with slight & far left/right
    cfg7 = PoseBinConfig(yaw_threshold=0.12, yaw_far_threshold=0.24, pitch_up_threshold=0.49, pitch_down_threshold=0.59)
    assert classify_pose_bin(0.0, 0.54, cfg7) == "frontal"
    assert classify_pose_bin(0.18, 0.54, cfg7) == "slight_left"
    assert classify_pose_bin(0.30, 0.54, cfg7) == "far_left"
    assert classify_pose_bin(-0.18, 0.54, cfg7) == "slight_right"
    assert classify_pose_bin(-0.30, 0.54, cfg7) == "far_right"
    assert classify_pose_bin(0.0, 0.45, cfg7) == "up"
    assert classify_pose_bin(0.0, 0.62, cfg7) == "down"


def test_consent_refusal_and_webcam_blocks_synthetic_fixture(
    tmp_path, preproc_cfg, reg_cfg, base_embedder, template_store
):
    det = FakeDetector([_det_for_pose("frontal")])
    emb = ScriptedEmbedder([base_embedder.synthetic_embedding("U008")], base_embedder.spec)

    # Webcam mode must refuse synthetic-fixture
    webcam_svc = RegistrationService(
        detector=det,
        embedder=emb,
        preprocessing=preproc_cfg,
        template_store=template_store,
        consent_registry=InMemoryConsentRegistry([
            {"user_code": "U008", "consent_ref": SYNTHETIC_CONSENT_REF, "purpose": "registration", "status": "active"}
        ]),
        config=reg_cfg,
        clock=lambda: START,
        mode="webcam",
    )
    with pytest.raises(RegistrationError, match="synthetic-fixture"):
        webcam_svc.start_session("U008", SYNTHETIC_CONSENT_REF, "op-1")

    # Wrong purpose ("training" != "registration") or unknown ref must be refused
    reg_file = tmp_path / "consent.json"
    reg_file.write_text(
        json.dumps({
            "records": [
                {"user_code": "U008", "consent_ref": "c-train", "purpose": "training", "status": "active"},
                {"user_code": "U008", "consent_ref": "c-revoked", "purpose": "registration", "status": "revoked"},
                {"user_code": "U008", "consent_ref": "c-valid", "purpose": "registration", "status": "active"},
            ]
        }),
        encoding="utf-8",
    )
    svc = RegistrationService(
        detector=det,
        embedder=emb,
        preprocessing=preproc_cfg,
        template_store=template_store,
        consent_registry=FileConsentRegistry(reg_file),
        config=reg_cfg,
        clock=lambda: START,
        mode="webcam",
    )
    with pytest.raises(RegistrationError):
        svc.start_session("U008", "c-train", "op-1")
    with pytest.raises(RegistrationError):
        svc.start_session("U008", "c-revoked", "op-1")
    with pytest.raises(RegistrationError):
        svc.start_session("U008", "unknown-ref", "op-1")
    ok_session = svc.start_session("U008", "c-valid", "op-1")
    assert ok_session.state == "capturing"


def test_spacing_and_duplicate_frame_rejection(preproc_cfg, reg_cfg, base_embedder, template_store):
    identical = base_embedder.synthetic_embedding("U008", sample=1, noise=0.0)
    distinct = base_embedder.synthetic_embedding("U008", sample=2, noise=0.35)
    det = FakeDetector([_det_for_pose("frontal")])
    emb = ScriptedEmbedder([identical, identical, distinct], base_embedder.spec)
    svc = RegistrationService(
        detector=det,
        embedder=emb,
        preprocessing=preproc_cfg,
        template_store=template_store,
        config=reg_cfg,
        clock=lambda: START,
    )
    session = svc.start_session("U008", SYNTHETIC_CONSENT_REF, "op-1")

    r1 = svc.submit_frame(session, _good_frame(1), START + timedelta(seconds=1.0))
    assert r1.accepted and r1.pose_bin == "frontal"

    # Same pose bin too close in time (< 0.5s) -> rejected
    r_soon = svc.submit_frame(session, _good_frame(2), START + timedelta(seconds=1.1))
    assert not r_soon.accepted and r_soon.reason == "frame_spacing_too_short"

    # Enough time elapsed, but identical embedding -> rejected as duplicate_frame
    r_dup = svc.submit_frame(session, _good_frame(3), START + timedelta(seconds=2.0))
    assert not r_dup.accepted and r_dup.reason == "duplicate_frame"

    # Enough time elapsed AND distinct embedding -> accepted
    r_ok = svc.submit_frame(session, _good_frame(4), START + timedelta(seconds=3.0))
    assert r_ok.accepted and r_ok.accepted_count == 2


def test_minimum_count_and_pose_coverage_failures(preproc_cfg, reg_cfg, base_embedder, template_store):
    # Only 3 frames (below min_samples=5) -> rejected
    det = SequencedDetector([[_det_for_pose(p)] for p in ("frontal", "left", "right")])
    emb = ScriptedEmbedder(
        [base_embedder.synthetic_embedding("U008", sample=i, noise=0.25) for i in range(1, 6)],
        base_embedder.spec,
    )
    svc = RegistrationService(
        detector=det, embedder=emb, preprocessing=preproc_cfg, template_store=template_store,
        config=reg_cfg, clock=lambda: START,
    )
    s1 = svc.start_session("U008", SYNTHETIC_CONSENT_REF, "op-1")
    for i in range(3):
        svc.submit_frame(s1, _good_frame(i), START + timedelta(seconds=i + 1))
    res1 = svc.finalize(s1)
    assert res1.status == "rejected" and res1.reason == "insufficient_samples"

    # 7 frames all frontal (with per-pose cap disabled) -> missing other pose bins
    det2 = FakeDetector([_det_for_pose("frontal")])
    emb2 = ScriptedEmbedder(
        [base_embedder.synthetic_embedding("U008", sample=i, noise=0.25) for i in range(10, 18)],
        base_embedder.spec,
    )
    svc2 = RegistrationService(
        detector=det2, embedder=emb2, preprocessing=preproc_cfg, template_store=template_store,
        config=replace(reg_cfg, max_samples_per_pose_bin=None), clock=lambda: START,
    )
    s2 = svc2.start_session("U008", SYNTHETIC_CONSENT_REF, "op-1")
    for i in range(7):
        svc2.submit_frame(s2, _good_frame(i), START + timedelta(seconds=i + 1))
    res2 = svc2.finalize(s2)
    assert res2.status == "rejected" and res2.reason is not None and res2.reason.startswith("missing_pose_bins:")


def test_outlier_bystander_dropped_and_template_normalized(preproc_cfg, reg_cfg, base_embedder, template_store):
    # 7 consistent U008 samples + 1 bystander (U002) sample -> bystander dropped, 7 kept
    poses = list(ALL_POSES) + ["frontal", "frontal", "frontal"]
    u8_samples = [base_embedder.synthetic_embedding("U008", sample=i, noise=0.25) for i in range(1, 8)]
    bystander = base_embedder.synthetic_embedding("U002", sample=99, noise=0.05)
    probes = [base_embedder.synthetic_embedding("U008", sample=i, noise=0.2) for i in range(50, 52)]

    det = SequencedDetector([[_det_for_pose(p)] for p in poses])
    emb = ScriptedEmbedder(u8_samples + [bystander] + probes, base_embedder.spec)
    svc = RegistrationService(
        detector=det, embedder=emb, preprocessing=preproc_cfg, template_store=template_store,
        config=reg_cfg, clock=lambda: START,
    )
    session = svc.start_session("U008", SYNTHETIC_CONSENT_REF, "op-1")
    for i in range(8):
        assert svc.submit_frame(session, _good_frame(i), START + timedelta(seconds=i + 1)).accepted
    reg = svc.finalize(session)
    assert reg.status == "ready_for_verification"
    assert reg.outliers_dropped == 1 and reg.samples_kept == 7
    ver = svc.verify(session, [_good_frame(80), _good_frame(81)])
    assert ver.verified
    receipt = svc.activate(session)
    assert receipt.template_version == 1

    rec = template_store.active_for_user("U008")
    assert rec is not None
    assert abs(float(np.linalg.norm(rec.vector)) - 1.0) < 1e-3
    assert float(np.dot(rec.vector, base_embedder.synthetic_embedding("U008").vector)) > 0.9


def test_model_dimension_mismatch_rejected(preproc_cfg, reg_cfg, template_store):
    wrong_embedder = FakeEmbedder(dim=128, preprocessing_version=preproc_cfg.version)
    det = FakeDetector([_det_for_pose("frontal")])
    emb = ScriptedEmbedder([wrong_embedder.synthetic_embedding("U008")], wrong_embedder.spec)
    svc = RegistrationService(
        detector=det, embedder=emb, preprocessing=preproc_cfg, template_store=template_store,
        config=reg_cfg, clock=lambda: START,
    )
    session = svc.start_session("U008", SYNTHETIC_CONSENT_REF, "op-1")
    res = svc.submit_frame(session, _good_frame(1), START + timedelta(seconds=1))
    assert not res.accepted and res.reason == "embedding_failed:EmbeddingError"


# ------------------------------------------------------- matching interaction
def test_new_user_matches_existing_not_shadowed_and_near_duplicate_flagged(
    preproc_cfg, reg_cfg, base_embedder, template_store
):
    poses = list(ALL_POSES) + ["frontal", "frontal", "frontal"]

    # Register existing user U001
    u1_embs = [base_embedder.synthetic_embedding("U001", sample=i, noise=0.25) for i in range(1, 9)]
    svc1 = RegistrationService(
        detector=SequencedDetector([[_det_for_pose(p)] for p in poses]),
        embedder=ScriptedEmbedder(u1_embs, base_embedder.spec),
        preprocessing=preproc_cfg,
        template_store=template_store,
        config=reg_cfg,
        clock=lambda: START,
    )
    _register_user(svc1, "U001")

    # Register new user U008
    u8_embs = [base_embedder.synthetic_embedding("U008", sample=i, noise=0.25) for i in range(1, 9)]
    svc8 = RegistrationService(
        detector=SequencedDetector([[_det_for_pose(p)] for p in poses]),
        embedder=ScriptedEmbedder(u8_embs, base_embedder.spec),
        preprocessing=preproc_cfg,
        template_store=template_store,
        config=reg_cfg,
        clock=lambda: START,
    )
    _register_user(svc8, "U008")

    # Fresh probe for U008 matches U008; fresh probe for U001 still matches U001 (not shadowed)
    code8, sim8 = _best_gallery_match(template_store, base_embedder.synthetic_embedding("U008", sample=77, noise=0.15).vector)
    code1, sim1 = _best_gallery_match(template_store, base_embedder.synthetic_embedding("U001", sample=77, noise=0.15).vector)
    assert code8 == "U008" and sim8 > 0.85
    assert code1 == "U001" and sim1 > 0.85

    # Attempt to register U009 using U001's face -> near-duplicate flagged for review & blocked
    dup_embs = [base_embedder.synthetic_embedding("U001", sample=20 + i, noise=0.2) for i in range(1, 9)]
    svc_dup = RegistrationService(
        detector=SequencedDetector([[_det_for_pose(p)] for p in poses]),
        embedder=ScriptedEmbedder(dup_embs, base_embedder.spec),
        preprocessing=preproc_cfg,
        template_store=template_store,
        config=reg_cfg,
        clock=lambda: START,
    )
    s_dup = svc_dup.start_session("U009", SYNTHETIC_CONSENT_REF, "op-1")
    for i in range(7):
        assert svc_dup.submit_frame(s_dup, _good_frame(i), START + timedelta(seconds=i + 1)).accepted
    dup_res = svc_dup.finalize(s_dup)
    assert dup_res.status == "review_required"
    assert dup_res.reason == "duplicate_identity_detected"
    assert dup_res.duplicate_candidate_code == "U001"
    with pytest.raises(RegistrationError):
        svc_dup.activate(s_dup)
    assert template_store.active_for_user("U009") is None


# ----------------------------------------------------------- session & privacy
def test_no_face_multiple_faces_timeout_and_cancel_leave_nothing_on_disk(
    preproc_cfg, reg_cfg, base_embedder, template_store
):
    one = _det_for_pose("frontal")
    two = [one, _det_for_pose("right")]
    det = SequencedDetector([[], two, [one]])
    emb = ScriptedEmbedder([base_embedder.synthetic_embedding("U008", sample=1)], base_embedder.spec)
    svc = RegistrationService(
        detector=det, embedder=emb, preprocessing=preproc_cfg, template_store=template_store,
        config=reg_cfg, clock=lambda: START,
    )
    session = svc.start_session("U008", SYNTHETIC_CONSENT_REF, "op-1")
    r_none = svc.submit_frame(session, _good_frame(1), START + timedelta(seconds=1))
    assert not r_none.accepted and r_none.reason == "no_face"

    r_multi = svc.submit_frame(session, _good_frame(2), START + timedelta(seconds=2))
    assert not r_multi.accepted and r_multi.reason == "multiple_faces"

    r_ok = svc.submit_frame(session, _good_frame(3), START + timedelta(seconds=3))
    assert r_ok.accepted

    # Cancel mid-session clears biometrics and leaves no templates or raw frames on disk
    svc.cancel(session)
    assert session.state == "cancelled" and session.accepted_count == 0
    assert list((template_store.root / "templates").rglob("*")) == []
    assert list(template_store.root.rglob("*.jpg")) == []
    assert list(template_store.root.rglob("*.png")) == []

    # Timeout rejects session
    s_to = svc.start_session("U008", SYNTHETIC_CONSENT_REF, "op-1")
    r_to = svc.submit_frame(
        s_to,
        _good_frame(4),
        START + timedelta(seconds=reg_cfg.session_timeout_seconds + 5),
    )
    assert not r_to.accepted and r_to.reason == "session_timeout"
    assert s_to.state == "rejected"


def test_scenarios_t26_unknown_t32_withdrawal_and_u007_two_vehicles(
    tmp_path, preproc_cfg, reg_cfg, base_embedder, store_key
):
    root = tmp_path / "scenario_store"
    store = LocalProtectedTemplateStore(root, spec=base_embedder.spec, key=store_key, demo_mode=True)
    poses = list(ALL_POSES) + ["frontal", "frontal", "frontal"]

    # Register U007 once
    u7_embs = [base_embedder.synthetic_embedding("U007", sample=i, noise=0.25) for i in range(1, 9)]
    svc = RegistrationService(
        detector=SequencedDetector([[_det_for_pose(p)] for p in poses]),
        embedder=ScriptedEmbedder(u7_embs, base_embedder.spec),
        preprocessing=preproc_cfg,
        template_store=store,
        config=reg_cfg,
        clock=lambda: START,
    )
    receipt = _register_user(svc, "U007")
    assert receipt.user_code == "U007" and receipt.template_version == 1
    # Privacy check: receipt and session contain no biometrics
    assert not {"vector", "embedding", "image"} & set(receipt.to_dict())

    # U007 entry with V007 and later entry with V008 both resolve to the single U007 identity
    v007_probe = base_embedder.synthetic_embedding("U007", sample=101, noise=0.2).vector
    v008_probe = base_embedder.synthetic_embedding("U007", sample=102, noise=0.2).vector
    assert _best_gallery_match(store, v007_probe)[0] == "U007"
    assert _best_gallery_match(store, v008_probe)[0] == "U007"
    assert len(store.active_templates()) == 1

    # T26: Unknown person (unregistered U099) stays well below acceptance threshold
    _, unknown_sim = _best_gallery_match(store, base_embedder.synthetic_embedding("U099", sample=1).vector)
    assert unknown_sim < reg_cfg.verify_min_similarity

    # T32: Withdrawal removes template immediately and leaves no match after restart
    w_receipt = svc.withdraw("U007", approval_ref="t32-withdrawal")
    assert w_receipt.status == "withdrawn"
    assert store.active_templates() == []
    restarted = LocalProtectedTemplateStore(root, spec=base_embedder.spec, key=store_key, demo_mode=True)
    assert restarted.active_templates() == []
    assert restarted.is_revoked("U007")


# ------------------------------------------------------------------ CLI tests
def _load_register_cli():
    script = REPO_ROOT / "scripts" / "register_face.py"
    spec = importlib.util.spec_from_file_location("register_face_cli", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_register_face_cli_synthetic_end_to_end(tmp_path, capsys, monkeypatch):
    cli = _load_register_cli()
    key_file = tmp_path / "k.key"
    key_file.write_text(generate_store_key().hex(), encoding="utf-8")
    monkeypatch.setenv("TEMPLATE_STORE_KEY_REF", f"file:{key_file}")

    store_root = tmp_path / "cli_templates"
    rc = cli.main([
        "--mode", "synthetic",
        "--user-code", "U008",
        "--consent-ref", "synthetic-fixture",
        "--backend-mode", "mock",
        "--store-root", str(store_root),
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["action"] == "register"
    assert out["receipt"]["user_code"] == "U008"
    assert out["receipt"]["template_version"] == 1
    assert out["receipt"]["status"] == "staged_demo"
    assert (store_root / "templates" / "U008" / "v1.enc").is_file()
    assert str(store_root) not in json.dumps(out)


@pytest.mark.parametrize("argv", [
    ["--mode", "webcam", "--user-code", "U008", "--consent-ref", "synthetic-fixture", "--backend-mode", "mock"],
    ["--mode", "synthetic", "--user-code", "U008", "--consent-ref", "synthetic-fixture", "--backend-mode", "real"],
])
def test_register_face_cli_refusals(argv, capsys):
    cli = _load_register_cli()
    assert cli.main(argv) == 2
    assert "Refused:" in capsys.readouterr().err


def test_per_pose_cap_and_retake_pose(preproc_cfg, reg_cfg, base_embedder, template_store):
    det = FakeDetector([_det_for_pose("frontal")])
    emb = ScriptedEmbedder(
        [base_embedder.synthetic_embedding("U008", sample=i, noise=0.3) for i in range(1, 10)],
        base_embedder.spec,
    )
    svc = RegistrationService(
        detector=det, embedder=emb, preprocessing=preproc_cfg, template_store=template_store,
        config=replace(reg_cfg, max_samples_per_pose_bin=2), clock=lambda: START,
    )
    session = svc.start_session("U008", SYNTHETIC_CONSENT_REF, "op-1")
    assert svc.submit_frame(session, _good_frame(1), START + timedelta(seconds=1)).accepted
    assert svc.submit_frame(session, _good_frame(2), START + timedelta(seconds=2)).accepted
    # 3rd frontal frame is rejected by per-pose cap so other poses still have room
    r3 = svc.submit_frame(session, _good_frame(3), START + timedelta(seconds=3))
    assert not r3.accepted and r3.reason == "pose_bin_full:frontal"
    assert session.pose_bin_counts == {"frontal": 2}

    # Retaking 'frontal' clears its samples and allows fresh frontal capture
    assert svc.retake_pose(session, "frontal") == 2
    assert session.accepted_count == 0
    # Frame that does not match expected_pose_bin is automatically discarded
    r_wrong = svc.submit_frame(session, _good_frame(4), START + timedelta(seconds=4), expected_pose_bin="up")
    assert not r_wrong.accepted and r_wrong.reason == "wrong_pose:expected_up_got_frontal"
    assert session.accepted_count == 0
    assert svc.submit_frame(session, _good_frame(5), START + timedelta(seconds=5), expected_pose_bin="frontal").accepted
    assert session.pose_bin_counts == {"frontal": 1}
