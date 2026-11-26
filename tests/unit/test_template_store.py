"""Unit tests for LocalProtectedTemplateStore (AES-256-GCM, Phase 5A)."""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pytest

from face_recognition.embeddings import EmbeddingError, EmbeddingSpec, FakeEmbedder
from face_recognition.enrollment import EnrollmentConflict
from face_recognition.synthetic import template_uuid, user_uuid
from face_recognition.template_store import (
    ACTIVE_OFFICIAL,
    STAGED_DEMO,
    LocalProtectedTemplateStore,
    TemplateStoreError,
    generate_store_key,
    load_key_from_ref,
)

NOW = datetime(2026, 11, 24, 2, 0, tzinfo=timezone.utc)


@pytest.fixture
def embedder():
    return FakeEmbedder(preprocessing_version="arcface-112-1")


@pytest.fixture
def key():
    return generate_store_key()


@pytest.fixture
def store(tmp_path, embedder, key):
    return LocalProtectedTemplateStore(
        tmp_path / "private_templates",
        spec=embedder.spec,
        key=key,
        demo_mode=True,
        model_sha256="a" * 64,
    )


def test_aes256_gcm_round_trip_and_non_biometric_index(store, embedder):
    emb = embedder.synthetic_embedding("U008", sample=0)
    ex1 = embedder.synthetic_embedding("U008", sample=1, noise=0.15).vector
    meta = store.save_template(
        registration_id="reg-008-1",
        user_code="U008",
        vector=emb.vector,
        exemplars=[ex1],
        spec=emb.spec,
        sample_count=8,
        consent_ref="synthetic-fixture",
        created_at=NOW,
    )
    assert meta["template_version"] == 1
    assert meta["status"] == STAGED_DEMO
    assert meta["user_id"] is None and meta["face_template_id"] is None

    enc_path = store.root / "templates" / "U008" / "v1.enc"
    assert enc_path.is_file()
    # Ciphertext must not contain plaintext JSON keys
    assert b"vector" not in enc_path.read_bytes()

    # index.json must never contain vectors or embeddings
    index_text = (store.root / "index.json").read_text(encoding="utf-8")
    assert "vector" not in index_text and "embedding" not in index_text

    loaded = store.active_for_user("U008")
    assert loaded is not None
    assert loaded.user_code == "U008" and loaded.version == 1
    assert np.allclose(loaded.vector, emb.vector, atol=1e-6)
    assert len(loaded.exemplars) == 1
    assert np.allclose(loaded.exemplars[0], ex1, atol=1e-6)


def test_wrong_key_and_tampered_ciphertext_fail(tmp_path, embedder, key):
    root = tmp_path / "private_templates"
    store = LocalProtectedTemplateStore(root, spec=embedder.spec, key=key, demo_mode=True)
    emb = embedder.synthetic_embedding("U008")
    store.save_template(
        registration_id="reg-1",
        user_code="U008",
        vector=emb.vector,
        spec=emb.spec,
        sample_count=5,
        consent_ref="synthetic-fixture",
        created_at=NOW,
    )

    # Wrong key must fail closed on decrypt
    wrong_store = LocalProtectedTemplateStore(
        root, spec=embedder.spec, key=generate_store_key(), demo_mode=True
    )
    with pytest.raises(TemplateStoreError, match="decryption failed"):
        wrong_store.active_templates()

    # Tampered ciphertext must also fail closed
    enc_path = root / "templates" / "U008" / "v1.enc"
    raw = bytearray(enc_path.read_bytes())
    raw[-1] ^= 0xFF
    enc_path.write_bytes(bytes(raw))
    with pytest.raises(TemplateStoreError, match="decryption failed"):
        store.active_for_user("U008")


def test_key_ref_env_and_file_resolution(tmp_path):
    raw_key = generate_store_key()
    b64_key = base64.urlsafe_b64encode(raw_key).decode("ascii")
    assert load_key_from_ref("env:MY_KEY", env={"MY_KEY": b64_key}) == raw_key

    key_file = tmp_path / "store.key"
    key_file.write_text(raw_key.hex(), encoding="utf-8")
    assert load_key_from_ref(f"file:{key_file}") == raw_key

    with pytest.raises(TemplateStoreError):
        load_key_from_ref("", env={})
    with pytest.raises(TemplateStoreError):
        load_key_from_ref("env:MISSING_KEY", env={})


def test_refuses_store_inside_git_repo(embedder, key):
    repo_root = Path(__file__).resolve().parents[2]
    assert (repo_root / ".git").exists()
    with pytest.raises(TemplateStoreError, match="outside any Git repository"):
        LocalProtectedTemplateStore(repo_root / "outputs" / "forbidden_store", spec=embedder.spec, key=key)


def test_staged_demo_hidden_in_real_mode_but_official_active_loads(tmp_path, embedder, key):
    root = tmp_path / "private_templates"
    demo_store = LocalProtectedTemplateStore(root, spec=embedder.spec, key=key, demo_mode=True)
    demo_store.save_template(
        registration_id="reg-demo",
        user_code="U008",
        vector=embedder.synthetic_embedding("U008").vector,
        spec=embedder.spec,
        sample_count=6,
        consent_ref="synthetic-fixture",
        created_at=NOW,
        status=STAGED_DEMO,
    )
    demo_store.save_template(
        registration_id="reg-official",
        user_code="U001",
        vector=embedder.synthetic_embedding("U001").vector,
        spec=embedder.spec,
        sample_count=6,
        consent_ref="consent-u001",
        created_at=NOW,
        user_id=user_uuid(1),
        face_template_id=template_uuid(1),
        status=ACTIVE_OFFICIAL,
    )

    assert sorted(r.user_code for r in demo_store.active_templates()) == ["U001", "U008"]

    # Real mode must NOT load staged_demo templates
    real_store = LocalProtectedTemplateStore(root, spec=embedder.spec, key=key, demo_mode=False)
    assert [r.user_code for r in real_store.active_templates()] == ["U001"]


def test_incompatible_model_or_dimension_never_matches(tmp_path, embedder, key):
    root = tmp_path / "private_templates"
    store_v1 = LocalProtectedTemplateStore(root, spec=embedder.spec, key=key, demo_mode=True)
    store_v1.save_template(
        registration_id="reg-1",
        user_code="U008",
        vector=embedder.synthetic_embedding("U008").vector,
        spec=embedder.spec,
        sample_count=5,
        consent_ref="synthetic-fixture",
        created_at=NOW,
    )

    # Saving with wrong spec fails closed
    other_dim = FakeEmbedder(dim=128, preprocessing_version="arcface-112-1")
    with pytest.raises(EmbeddingError):
        store_v1.save_template(
            registration_id="reg-bad",
            user_code="U009",
            vector=other_dim.synthetic_embedding("U009").vector,
            spec=other_dim.spec,
            sample_count=5,
            consent_ref="synthetic-fixture",
            created_at=NOW,
        )

    # Opening the same store with a different model version never loads incompatible templates
    other_spec = EmbeddingSpec(
        model_version="other-model-2", dim=512, preprocessing_version="arcface-112-1"
    )
    store_v2 = LocalProtectedTemplateStore(root, spec=other_spec, key=key, demo_mode=True)
    assert store_v2.active_templates() == []


def test_reregistration_supersedes_and_withdrawal_survives_restart(tmp_path, embedder, key):
    root = tmp_path / "private_templates"
    store = LocalProtectedTemplateStore(root, spec=embedder.spec, key=key, demo_mode=True)
    v1 = store.save_template(
        registration_id="reg-v1",
        user_code="U008",
        vector=embedder.synthetic_embedding("U008", sample=1).vector,
        spec=embedder.spec,
        sample_count=5,
        consent_ref="synthetic-fixture",
        created_at=NOW,
    )
    v2 = store.save_template(
        registration_id="reg-v2",
        user_code="U008",
        vector=embedder.synthetic_embedding("U008", sample=2).vector,
        spec=embedder.spec,
        sample_count=6,
        consent_ref="synthetic-fixture",
        created_at=NOW,
    )
    assert v1["template_version"] == 1 and v2["template_version"] == 2
    assert not (root / "templates" / "U008" / "v1.enc").exists()
    assert (root / "templates" / "U008" / "v2.enc").is_file()
    assert [r.version for r in store.active_templates()] == [2]

    # Withdraw deletes encrypted files and survives restart
    before_ver = store.cache_version
    assert store.revoke_user("U008", revoked_at=NOW) == 1
    assert store.cache_version > before_ver
    assert not (root / "templates" / "U008" / "v2.enc").exists()
    assert store.active_templates() == []

    restarted = LocalProtectedTemplateStore(root, spec=embedder.spec, key=key, demo_mode=True)
    assert restarted.is_revoked("U008")
    assert restarted.active_templates() == []
    with pytest.raises(TemplateStoreError, match="revoked"):
        restarted.save_template(
            registration_id="reg-v3",
            user_code="U008",
            vector=embedder.synthetic_embedding("U008", sample=3).vector,
            spec=embedder.spec,
            sample_count=5,
            consent_ref="synthetic-fixture",
            created_at=NOW,
        )


def test_enrollment_port_idempotency_and_biometric_guard(store):
    ack1 = store.stage("op-1", {"user_code": "U008", "status": "staged_demo"})
    ack2 = store.stage("op-1", {"user_code": "U008", "status": "staged_demo"})
    assert ack1["replayed"] is False and ack2["replayed"] is True
    assert store.accepted_count == 1
    with pytest.raises(EnrollmentConflict):
        store.stage("op-1", {"user_code": "U008", "status": "different"})
    with pytest.raises(ValueError):
        store.stage("op-2", {"user_code": "U008", "embedding": [0.1, 0.2]})
