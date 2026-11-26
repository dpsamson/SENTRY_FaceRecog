"""Unit tests for Phase 6 face identification and matching (`matching.py`)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import yaml

from face_recognition.embeddings import Embedding, EmbeddingSpec, FakeEmbedder, l2_normalize
from face_recognition.matching import (
    STATUS_MATCHED,
    STATUS_MULTIPLE_FACES,
    STATUS_NO_FACE,
    STATUS_UNCERTAIN,
    STATUS_UNKNOWN,
    FaceMatcher,
    FrameEvidence,
    MatchingError,
    RecognitionPolicy,
)
from face_recognition.synthetic import template_uuid, user_uuid
from face_recognition.templates import InMemoryTemplateStore, TemplateRecord

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_YAML = REPO_ROOT / "configs" / "recognition_policy.yaml"
NOW = datetime(2026, 11, 24, 2, 0, tzinfo=timezone.utc)


def _basis(dim: int, *weights: tuple[int, float]) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for idx, val in weights:
        v[idx] = val
    return l2_normalize(v)


def _record(
    spec: EmbeddingSpec,
    code: str,
    n: int,
    vec: np.ndarray,
    *,
    version: int = 1,
    exemplars: tuple[np.ndarray, ...] = (),
) -> TemplateRecord:
    return TemplateRecord(
        template_id=template_uuid(n),
        user_id=user_uuid(n),
        user_code=code,
        version=version,
        spec=spec,
        vector=vec,
        source_image_ids=(f"{code}-img-{version}",),
        approval_ref="synthetic-fixture",
        source_kind="synthetic",
        operation_id=f"op-{code}-{version}",
        created_at=NOW,
        exemplars=exemplars,
    )


@pytest.fixture
def spec():
    return EmbeddingSpec(model_version="fake-embedder-1", dim=8, preprocessing_version="preproc-1")


@pytest.fixture
def policy():
    return RecognitionPolicy(
        threshold_config_version="face-policy-1",
        accept_threshold=0.70,
        reject_threshold=0.45,
        runner_up_margin=0.10,
        min_face_quality=0.5,
        frame_budget=5,
        min_consistent_frames=2,
    )


def test_shipped_policy_yaml_loads_and_invalid_policies_rejected():
    raw = yaml.safe_load(POLICY_YAML.read_text(encoding="utf-8"))
    pol = RecognitionPolicy.from_config(raw)
    assert pol.threshold_config_version == "face-policy-1"
    assert pol.thresholds_calibrated is False

    with pytest.raises(MatchingError):
        RecognitionPolicy(
            threshold_config_version="p1",
            accept_threshold=0.5,
            reject_threshold=0.7,  # reject > accept
            runner_up_margin=0.05,
        )
    with pytest.raises(MatchingError):
        RecognitionPolicy(
            threshold_config_version="p1",
            accept_threshold=0.7,
            reject_threshold=0.4,
            runner_up_margin=-0.1,
        )
    with pytest.raises(MatchingError):
        RecognitionPolicy.from_config({"policy": {"threshold_config_version": "p1"}})


def test_genuine_impostor_and_threshold_boundaries(spec, policy):
    store = InMemoryTemplateStore(spec)
    u1_vec = _basis(8, (0, 1.0))
    u2_vec = _basis(8, (1, 1.0))
    store.activate(_record(spec, "U001", 1, u1_vec))
    store.activate(_record(spec, "U002", 2, u2_vec))
    matcher = FaceMatcher(store, policy, spec=spec)

    # Clear genuine match (cosine = 1.0, runner_up = 0.0)
    res = matcher.match_embedding(Embedding(u1_vec, spec))
    assert res.recognition_status == STATUS_MATCHED
    assert res.user_code == "U001"
    assert res.user_id == user_uuid(1)
    assert res.face_template_id == template_uuid(1)
    assert res.face_count == 1
    assert res.similarity_score == pytest.approx(1.0, abs=1e-5)
    assert res.runner_up_score == pytest.approx(0.0, abs=1e-5)

    # Just above accept_threshold edge -> matched; just below -> uncertain
    above_accept = _basis(8, (0, 0.701), (2, float(np.sqrt(1.0 - 0.701**2))))
    res_above = matcher.match_embedding(Embedding(above_accept, spec))
    assert res_above.recognition_status == STATUS_MATCHED and res_above.user_code == "U001"

    below_accept = _basis(8, (0, 0.699), (2, float(np.sqrt(1.0 - 0.699**2))))
    res_below = matcher.match_embedding(Embedding(below_accept, spec))
    assert res_below.recognition_status == STATUS_UNCERTAIN and res_below.user_id is None

    # Between reject (0.45) and accept (0.70) -> uncertain, null IDs
    mid_vec = _basis(8, (0, 0.55), (2, float(np.sqrt(1.0 - 0.55**2))))
    res_mid = matcher.match_embedding(Embedding(mid_vec, spec))
    assert res_mid.recognition_status == STATUS_UNCERTAIN
    assert res_mid.user_id is None and res_mid.face_template_id is None and res_mid.user_code is None
    assert res_mid.reason == "between_reject_and_accept"

    # Below reject_threshold (0.45) -> unknown, null IDs, finite measured score
    imp_vec = _basis(8, (3, 1.0))  # orthogonal to both U001 and U002 -> sim = 0.0
    res_unk = matcher.match_embedding(Embedding(imp_vec, spec))
    assert res_unk.recognition_status == STATUS_UNKNOWN
    assert res_unk.user_id is None and res_unk.face_template_id is None and res_unk.user_code is None
    assert res_unk.similarity_score == pytest.approx(0.0, abs=1e-5)


def test_near_tie_and_margin_rejection(spec, policy):
    store = InMemoryTemplateStore(spec)
    # Two users placed close enough that a query between them scores >= 0.70 for both with margin < 0.10
    u1_vec = _basis(8, (0, 0.75), (1, 0.66))
    u2_vec = _basis(8, (0, 0.72), (1, 0.69))
    store.activate(_record(spec, "U001", 1, u1_vec))
    store.activate(_record(spec, "U002", 2, u2_vec))
    matcher = FaceMatcher(store, policy, spec=spec)

    query = _basis(8, (0, 0.74), (1, 0.67))
    res = matcher.match_embedding(Embedding(query, spec))
    assert res.recognition_status == STATUS_UNCERTAIN
    assert res.reason == "ambiguous_margin"
    assert res.user_id is None and res.face_template_id is None
    assert res.margin is not None and res.margin < policy.runner_up_margin


def test_one_user_gallery_has_no_runner_up(spec, policy):
    store = InMemoryTemplateStore(spec)
    u1_vec = _basis(8, (0, 1.0))
    store.activate(_record(spec, "U001", 1, u1_vec))
    matcher = FaceMatcher(store, policy, spec=spec)

    res = matcher.match_embedding(Embedding(u1_vec, spec))
    assert res.recognition_status == STATUS_MATCHED
    assert res.user_code == "U001"
    assert res.runner_up_score is None and res.margin is None


def test_multiple_templates_of_one_user_do_not_compete(spec, policy):
    # Port returning TWO active records + exemplars for the SAME user U001
    class MultiTemplatePort:
        cache_version = 1

        def active_templates(self):
            v1 = _basis(8, (0, 1.0))
            v2 = _basis(8, (0, 0.99), (1, 0.14))
            return [
                _record(spec, "U001", 1, v1, version=1, exemplars=(v1,)),
                _record(spec, "U001", 1, v2, version=2, exemplars=(v2,)),
            ]

    matcher = FaceMatcher(MultiTemplatePort(), policy, spec=spec)
    res = matcher.match_embedding(Embedding(_basis(8, (0, 1.0)), spec))
    assert res.recognition_status == STATUS_MATCHED
    assert res.user_code == "U001"
    assert res.runner_up_score is None  # only ONE distinct user in gallery


def test_empty_revoked_and_unavailable_gallery_fail_closed(spec, policy):
    store = InMemoryTemplateStore(spec)
    matcher = FaceMatcher(store, policy, spec=spec)
    q = Embedding(_basis(8, (0, 1.0)), spec)

    # Empty gallery -> uncertain, null IDs/score
    res_empty = matcher.match_embedding(q)
    assert res_empty.recognition_status == STATUS_UNCERTAIN
    assert res_empty.reason == "empty_gallery"
    assert res_empty.user_id is None and res_empty.similarity_score is None

    # Activate then revoke -> cache_version bump invalidates matcher cache immediately
    store.activate(_record(spec, "U001", 1, q.vector))
    assert matcher.match_embedding(q).recognition_status == STATUS_MATCHED
    store.revoke_user("U001")
    res_revoked = matcher.match_embedding(q)
    assert res_revoked.recognition_status == STATUS_UNCERTAIN
    assert res_revoked.user_id is None

    # Unavailable port -> uncertain, gallery_unavailable
    class BrokenPort:
        @property
        def cache_version(self):
            raise ConnectionError("store down")

        def active_templates(self):
            raise ConnectionError("store down")

    res_down = FaceMatcher(BrokenPort(), policy, spec=spec).match_embedding(q)
    assert res_down.recognition_status == STATUS_UNCERTAIN
    assert res_down.reason == "gallery_unavailable"
    assert res_down.user_id is None and res_down.similarity_score is None


def test_poor_quality_and_incompatible_spec_fail_closed(spec, policy):
    store = InMemoryTemplateStore(spec)
    u1_vec = _basis(8, (0, 1.0))
    store.activate(_record(spec, "U001", 1, u1_vec))
    matcher = FaceMatcher(store, policy, spec=spec)

    res_q = matcher.match_embedding(Embedding(u1_vec, spec), quality_passed=False)
    assert res_q.recognition_status == STATUS_UNCERTAIN and res_q.reason == "poor_quality"
    assert res_q.user_id is None and res_q.similarity_score is None

    res_low_q = matcher.match_embedding(Embedding(u1_vec, spec), quality_score=0.2)
    assert res_low_q.recognition_status == STATUS_UNCERTAIN and res_low_q.reason == "poor_quality"

    wrong_spec = EmbeddingSpec(model_version="other-model", dim=8, preprocessing_version="preproc-1")
    res_spec = matcher.match_embedding(Embedding(u1_vec, wrong_spec))
    assert res_spec.recognition_status == STATUS_UNCERTAIN
    assert res_spec.reason == "incompatible_embedding_spec"
    assert res_spec.user_id is None


def test_multiframe_no_face_multiple_faces_consistent_and_conflicting(spec, policy):
    store = InMemoryTemplateStore(spec)
    u1 = _basis(8, (0, 1.0))
    u2 = _basis(8, (1, 1.0))
    store.activate(_record(spec, "U001", 1, u1))
    store.activate(_record(spec, "U002", 2, u2))
    matcher = FaceMatcher(store, policy, spec=spec)

    # no_face
    r0 = matcher.match_frames([FrameEvidence(face_count=0), FrameEvidence(face_count=0)])
    assert r0.recognition_status == STATUS_NO_FACE and r0.face_count == 0 and r0.similarity_score is None

    # multiple_faces -> never selects largest face
    r2 = matcher.match_frames([FrameEvidence(face_count=1, embedding=Embedding(u1, spec)), FrameEvidence(face_count=2)])
    assert r2.recognition_status == STATUS_MULTIPLE_FACES and r2.face_count == 2
    assert r2.user_id is None and r2.similarity_score is None

    # consistent frames -> matched
    rc = matcher.match_frames([
        FrameEvidence(face_count=1, embedding=Embedding(u1, spec)),
        FrameEvidence(face_count=1, embedding=Embedding(u1, spec)),
    ])
    assert rc.recognition_status == STATUS_MATCHED and rc.user_code == "U001"

    # conflicting identities across frames -> uncertain, null IDs
    r_conflict = matcher.match_frames([
        FrameEvidence(face_count=1, embedding=Embedding(u1, spec)),
        FrameEvidence(face_count=1, embedding=Embedding(u2, spec)),
    ])
    assert r_conflict.recognition_status == STATUS_UNCERTAIN
    assert r_conflict.reason == "conflicting_frames"
    assert r_conflict.user_id is None


def test_all_seven_synthetic_identities_and_u007_single_identity():
    emb = FakeEmbedder()
    store = InMemoryTemplateStore(emb.spec)
    for n in range(1, 8):
        code = f"U{n:03d}"
        store.activate(_record(emb.spec, code, n, emb.synthetic_embedding(code, sample=0).vector))

    pol = RecognitionPolicy(
        threshold_config_version="face-policy-1",
        accept_threshold=0.65,
        reject_threshold=0.45,
        runner_up_margin=0.08,
    )
    matcher = FaceMatcher(store, pol, spec=emb.spec)
    for n in range(1, 8):
        code = f"U{n:03d}"
        q = emb.synthetic_embedding(code, sample=50, noise=0.25)
        res = matcher.match_embedding(q)
        assert res.recognition_status == STATUS_MATCHED and res.user_code == code

    # U007 resolves identically for V007 and V008 queries
    q_v7 = emb.synthetic_embedding("U007", sample=70, noise=0.2)
    q_v8 = emb.synthetic_embedding("U007", sample=80, noise=0.2)
    assert matcher.match_embedding(q_v7).user_id == user_uuid(7)
    assert matcher.match_embedding(q_v8).user_id == user_uuid(7)
