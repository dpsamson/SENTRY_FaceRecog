from dataclasses import replace
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from face_recognition.embeddings import EmbeddingError, FakeEmbedder
from face_recognition.enrollment import (
    EnrollmentError, EnrollmentNotApprovedError, EnrollmentSample, EnrollmentService,
    MockEnrollmentPort,
)
from face_recognition.synthetic import user_uuid
from face_recognition.templates import InMemoryTemplateStore

NOW = datetime(2026, 11, 24, 2, 0, tzinfo=timezone.utc)
CODES = [f"U{n:03d}" for n in range(1, 8)]
USER_MAP = {c: user_uuid(int(c[1:])) for c in CODES}


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def port():
    return MockEnrollmentPort()


@pytest.fixture
def store(embedder):
    return InMemoryTemplateStore(embedder.spec)


@pytest.fixture
def service(store, port):
    return EnrollmentService(store=store, port=port, user_map=USER_MAP, clock=lambda: NOW)


def samples(embedder, code, n=4, noise=0.3, start=0, quality=0.9, prefix=None):
    prefix = prefix or code
    return [
        EnrollmentSample(
            image_id=f"{prefix}-img-{i}", user_code=code, quality=quality,
            embedding=embedder.synthetic_embedding(code, sample=i, noise=noise),
            approval_ref="synthetic-fixture",
        )
        for i in range(start, start + n)
    ]


def cosine(a, b):
    return float(np.dot(a, b))


def test_real_mode_is_refused(store, port):
    with pytest.raises(EnrollmentNotApprovedError):
        EnrollmentService(store=store, port=port, user_map=USER_MAP, clock=lambda: NOW, mode="real")


def test_enroll_all_seven_users_one_template_each(service, store, embedder):
    for code in CODES:
        res = service.enroll(code, samples(embedder, code))
        assert res.state == "activated" and res.version == 1
    active = store.active_templates()
    assert sorted(r.user_code for r in active) == CODES
    assert len({r.template_id for r in active}) == 7
    # U007 owns V007 and V008 but is still exactly one identity/template
    assert [r.user_code for r in active].count("U007") == 1


def test_template_resembles_its_identity_not_others(service, store, embedder):
    service.enroll("U001", samples(embedder, "U001"))
    service.enroll("U002", samples(embedder, "U002"))
    t1 = store.active_for_user("U001").vector
    assert cosine(t1, embedder.synthetic_embedding("U001").vector) > 0.9
    assert abs(cosine(t1, embedder.synthetic_embedding("U002").vector)) < 0.2
    assert abs(np.linalg.norm(t1) - 1.0) < 1e-3


def test_staged_metadata_has_no_biometrics(service, port, embedder):
    res = service.enroll("U007", samples(embedder, "U007"))
    meta = port.staged[res.operation_id]
    assert meta["user_id"] == USER_MAP["U007"] and meta["face_template_id"] == res.template_id
    assert meta["vector_dimension"] == 512 and meta["status"] == "pending_activation"
    assert meta["prepared_at"] == "2026-11-24T02:00:00Z"
    assert not {"vector", "embedding", "image"} & set(meta)
    assert all(not isinstance(v, (bytes, np.ndarray)) for v in meta.values())


def test_port_rejects_biometric_fields(port):
    with pytest.raises(ValueError):
        port.stage("op", {"user_code": "U001", "embedding": [0.1, 0.2]})
    with pytest.raises(ValueError):
        port.stage("op", {"nested": {"vector": [1]}})
    assert port.accepted_count == 0


@pytest.mark.parametrize("code", ["U999", "U008", "", "ADMIN"])
def test_unmapped_user_refused(service, embedder, code):
    with pytest.raises(EnrollmentError):
        service.enroll(code, [replace(s, user_code=code) for s in samples(embedder, "U001")])


def test_sample_for_other_user_refused(service, embedder, store):
    bad = samples(embedder, "U001")
    bad[1] = replace(bad[1], user_code="U002")
    with pytest.raises(EnrollmentError):
        service.enroll("U001", bad)
    assert store.active_templates() == []


@pytest.mark.parametrize("change", [
    {"split": "calibration"},
    {"split": "evaluation"},
    {"approved_usage_scope": ("pipeline_test",)},
    {"approved_usage_scope": ("training",)},
    {"source_kind": "consented_participant"},
    {"source_kind": "licensed_sample"},
    {"approval_ref": ""},
])
def test_unapproved_samples_refused(service, embedder, store, port, change):
    bad = samples(embedder, "U003")
    bad[0] = replace(bad[0], **change)
    with pytest.raises(EnrollmentError):
        service.enroll("U003", bad)
    assert store.active_templates() == [] and port.accepted_count == 0


def test_mixed_approval_refs_refused(service, embedder):
    mixed = samples(embedder, "U001")
    mixed[0] = replace(mixed[0], approval_ref="another-ref")
    with pytest.raises(EnrollmentError):
        service.enroll("U001", mixed)


def test_duplicate_image_id_refused(service, embedder):
    dup = samples(embedder, "U001")
    dup[1] = replace(dup[1], image_id=dup[0].image_id)
    with pytest.raises(EnrollmentError):
        service.enroll("U001", dup)


def test_low_quality_samples_excluded_and_minimum_enforced(service, embedder, store):
    mixed = samples(embedder, "U001", n=3) + samples(embedder, "U001", n=2, start=10, quality=0.2)
    res = service.enroll("U001", mixed)
    assert res.samples_used == 3 and res.samples_rejected_low_quality == 2
    too_few = samples(embedder, "U002", n=2) + samples(embedder, "U002", n=3, start=10, quality=0.1)
    with pytest.raises(EnrollmentError):
        service.enroll("U002", too_few)
    assert store.active_for_user("U002") is None


@pytest.mark.parametrize("quality", [float("nan"), float("inf"), -0.1, 1.5])
def test_invalid_quality_refused(service, embedder, quality):
    bad = samples(embedder, "U001")
    bad[0] = replace(bad[0], quality=quality)
    with pytest.raises(EnrollmentError):
        service.enroll("U001", bad)


def test_incompatible_embedding_spec_refused(service, store):
    other = FakeEmbedder(dim=128)
    with pytest.raises(EmbeddingError):
        service.enroll("U001", samples(other, "U001"))
    assert store.active_templates() == []


def test_no_samples_refused(service):
    with pytest.raises(EnrollmentError):
        service.enroll("U001", [])


def test_same_preparation_twice_creates_no_duplicate(service, store, port, embedder):
    first = service.enroll("U001", samples(embedder, "U001"))
    second = service.enroll("U001", samples(embedder, "U001"))
    assert second.state == "already_enrolled"
    assert second.template_id == first.template_id and second.version == 1
    assert len(store.active_templates()) == 1 and port.accepted_count == 1


def test_reenrollment_creates_version_two_and_supersedes(service, store, embedder):
    v1 = service.enroll("U001", samples(embedder, "U001"))
    before = store.cache_version
    v2 = service.enroll("U001", samples(embedder, "U001", start=20, prefix="U001-s2"))
    assert v2.version == 2 and v2.template_id != v1.template_id
    assert [r.version for r in store.active_templates()] == [2]
    assert store.cache_version > before


def test_port_unavailable_activates_nothing(service, store, port, embedder):
    port.available = False
    with pytest.raises(ConnectionError):
        service.enroll("U001", samples(embedder, "U001"))
    assert store.active_templates() == [] and store.cache_version == 0
    port.available = True
    assert service.enroll("U001", samples(embedder, "U001")).state == "activated"


def test_timeout_after_acceptance_then_retry_reuses_operation(service, store, port, embedder):
    port.drop_next_ack = True
    with pytest.raises(TimeoutError):
        service.enroll("U004", samples(embedder, "U004"))
    assert store.active_templates() == [] and port.accepted_count == 1
    res = service.enroll("U004", samples(embedder, "U004"))
    assert res.state == "activated"
    assert port.accepted_count == 1  # replayed, not staged twice
    assert len(store.active_templates()) == 1


def test_wrong_acknowledgment_is_not_activated(service, store, embedder):
    class WrongAck(MockEnrollmentPort):
        def stage(self, operation_id, metadata):
            return {"operation_id": "something-else", "state": "enrollment_staged"}

    svc = EnrollmentService(store=store, port=WrongAck(), user_map=USER_MAP, clock=lambda: NOW)
    with pytest.raises(EnrollmentError):
        svc.enroll("U001", samples(embedder, "U001"))
    assert store.active_templates() == []


def test_withdraw_blocks_matching_and_reenrollment(service, store, embedder):
    service.enroll("U005", samples(embedder, "U005"))
    service.enroll("U006", samples(embedder, "U006"))
    before = store.cache_version
    receipt = service.withdraw("U005", "withdrawal-ref-1")
    assert receipt["state"] == "revoked_acknowledged" and receipt["templates_invalidated"] == 1
    assert receipt["cache_version"] > before
    assert [r.user_code for r in store.active_templates()] == ["U006"]
    with pytest.raises(EnrollmentError):
        service.enroll("U005", samples(embedder, "U005", start=50, prefix="again"))
    assert not {"vector", "embedding"} & set(receipt)


def test_withdraw_when_owner_unreachable_still_blocks_then_acknowledges(service, store, port, embedder):
    service.enroll("U005", samples(embedder, "U005"))
    port.available = False
    receipt = service.withdraw("U005", "ref")
    assert receipt["state"] == "revoked_ack_pending"
    assert store.active_templates() == []
    port.available = True
    assert service.withdraw("U005", "ref")["state"] == "revoked_acknowledged"
    assert service.withdraw("U005", "ref")["templates_invalidated"] == 0


def test_revocation_survives_restart(service, store, embedder):
    service.enroll("U007", samples(embedder, "U007"))
    service.withdraw("U007", "ref")
    restored = InMemoryTemplateStore.restore(store.snapshot())
    assert restored.active_templates() == [] and restored.is_revoked("U007")


def test_withdraw_requires_mapping_and_reference(service):
    with pytest.raises(EnrollmentError):
        service.withdraw("U999", "ref")
    with pytest.raises(EnrollmentError):
        service.withdraw("U001", "")


def test_new_user_code_accepted_when_mapped_by_owner(store, port, embedder):
    extended_map = {**USER_MAP, "U008": user_uuid(8), "U00012345": user_uuid(12345)}
    svc = EnrollmentService(store=store, port=port, user_map=extended_map, clock=lambda: NOW)
    res = svc.enroll("U008", samples(embedder, "U008"))
    assert res.state == "activated" and res.user_code == "U008" and res.version == 1
    assert store.active_for_user("U008") is not None


@pytest.mark.parametrize("bad_code", ["", "ADMIN", "U1", "U12", "U123456789", "V007"])
def test_invalid_user_code_in_map_refused(store, port, bad_code):
    with pytest.raises(EnrollmentError):
        EnrollmentService(
            store=store,
            port=port,
            user_map={bad_code: user_uuid(1)},
            clock=lambda: NOW,
        )


def _load_enroll_cli():
    script = Path(__file__).resolve().parents[2] / "scripts" / "enroll_faces.py"
    spec = importlib.util.spec_from_file_location("enroll_faces_cli", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_enroll_faces_cli_synthetic_and_withdraw(capsys):
    cli = _load_enroll_cli()
    rc = cli.main(["--mode", "synthetic", "--backend-mode", "mock", "--withdraw", "U005"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["source"] == "builtin_synthetic"
    assert len(out["enrolled"]) == 7
    assert out["active_templates"] == 6
    assert out["withdrawals"][0]["user_code"] == "U005"
    assert out["withdrawals"][0]["state"] == "revoked_acknowledged"


@pytest.mark.parametrize("argv", [
    ["--mode", "real", "--backend-mode", "mock"],
    ["--mode", "synthetic", "--backend-mode", "real"],
])
def test_enroll_faces_cli_refuses_real_mode(argv, capsys):
    cli = _load_enroll_cli()
    assert cli.main(argv) == 2
    assert "Refused:" in capsys.readouterr().err


def test_enroll_faces_cli_manifest_mode(tmp_path, capsys):
    cli = _load_enroll_cli()
    records = [
        {
            "image_id": f"00000000-0000-4000-8000-{idx:012d}",
            "user_code": "U008",
            "capture_session": "session_001",
            "captured_at": "2026-11-24T02:00:00Z",
            "relative_path": f"raw/U008/session_001/00{idx}.jpg",
            "sha256": "a" * 64,
            "capture_conditions": {"lighting": "normal", "pose": "frontal", "camera_alias": "cam-1"},
            "processing_status": "aligned",
            "split": "enrollment",
            "source_kind": "synthetic",
            "approval_ref": "synthetic-fixture",
            "approved_usage_scope": ["enrollment"],
        }
        for idx in range(1, 5)
    ]
    manifest = tmp_path / "dataset_manifest.synthetic.json"
    manifest.write_text(json.dumps({"manifest_version": "face-private-1", "records": records}), encoding="utf-8")

    rc = cli.main(["--mode", "synthetic", "--manifest", str(manifest), "--backend-mode", "mock"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["source"] == "manifest"
    assert [e["user_code"] for e in out["enrolled"]] == ["U008"]
    assert out["active_templates"] == 1
    assert str(tmp_path) not in json.dumps(out)
