from datetime import datetime, timezone

import numpy as np
import pytest

from face_recognition.embeddings import EmbeddingError, EmbeddingSpec, FakeEmbedder
from face_recognition.templates import InMemoryTemplateStore, TemplateError, TemplateRecord

NOW = datetime(2026, 11, 24, 2, 0, tzinfo=timezone.utc)


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def store(embedder):
    return InMemoryTemplateStore(embedder.spec)


def make(embedder, code="U001", version=1, template_id=None, op="op-1", spec=None, vec=None):
    emb = embedder.synthetic_embedding(code)
    return TemplateRecord(
        template_id=template_id or f"t-{code}-{version}",
        user_id="10000000-0000-4000-8000-000000000001",
        user_code=code, version=version, spec=spec or emb.spec,
        vector=emb.vector if vec is None else vec,
        source_image_ids=("img-1",), approval_ref="synthetic-fixture",
        source_kind="synthetic", operation_id=op, created_at=NOW,
    )


def test_activate_and_list(store, embedder):
    rec = make(embedder)
    store.activate(rec)
    assert [r.template_id for r in store.active_templates()] == ["t-U001-1"]
    assert store.cache_version == 1


def test_vector_is_read_only_and_hidden_from_repr(embedder):
    rec = make(embedder)
    assert not rec.vector.flags.writeable
    assert "array" not in repr(rec).lower()


def test_incompatible_spec_refused(store, embedder):
    other = FakeEmbedder(dim=128)
    with pytest.raises(EmbeddingError):
        store.activate(make(other))
    assert store.active_templates() == []
    assert store.cache_version == 0


def test_bad_vector_refused_at_construction(embedder):
    with pytest.raises(EmbeddingError):
        make(embedder, vec=np.zeros(512, dtype=np.float32))


def test_newer_version_supersedes(store, embedder):
    store.activate(make(embedder, version=1, op="a"))
    store.activate(make(embedder, version=2, op="b"))
    active = store.active_templates()
    assert [r.version for r in active] == [2]
    assert store.latest_version("U001") == 2


def test_older_or_equal_version_refused(store, embedder):
    store.activate(make(embedder, version=2, op="a"))
    with pytest.raises(TemplateError):
        store.activate(make(embedder, version=2, template_id="t-other", op="b"))
    with pytest.raises(TemplateError):
        store.activate(make(embedder, version=1, template_id="t-older", op="c"))
    assert [r.version for r in store.active_templates()] == [2]


def test_duplicate_template_id_refused(store, embedder):
    store.activate(make(embedder, version=1))
    with pytest.raises(TemplateError):
        store.activate(make(embedder, version=2, template_id="t-U001-1"))


def test_revoke_removes_vectors_and_bumps_cache(store, embedder):
    store.activate(make(embedder))
    before = store.cache_version
    assert store.revoke_user("U001") == 1
    assert store.active_templates() == []
    assert store.cache_version > before
    assert store.is_revoked("U001")


def test_revoke_is_idempotent_and_blocks_reactivation(store, embedder):
    store.activate(make(embedder))
    store.revoke_user("U001")
    version = store.cache_version
    assert store.revoke_user("U001") == 0
    assert store.cache_version == version
    with pytest.raises(TemplateError):
        store.activate(make(embedder, version=2, template_id="t-new", op="n"))


def test_revocation_survives_restart(store, embedder):
    rec = make(embedder)
    store.activate(rec)
    store.revoke_user("U001")
    restored = InMemoryTemplateStore.restore(store.snapshot())
    assert restored.active_templates() == []
    assert restored.is_revoked("U001")
    with pytest.raises(TemplateError):
        restored.activate(rec)
    assert restored.cache_version > store.cache_version


def test_restore_never_resurrects_revoked_vector(store, embedder):
    store.activate(make(embedder))
    state = store.snapshot()
    state["revoked_users"].add("U001")  # tampered/stale snapshot
    assert InMemoryTemplateStore.restore(state).active_templates() == []


def test_one_user_does_not_affect_another(store, embedder):
    store.activate(make(embedder, "U001"))
    store.activate(make(embedder, "U002", template_id="t-U002-1", op="o2"))
    store.revoke_user("U001")
    assert [r.user_code for r in store.active_templates()] == ["U002"]