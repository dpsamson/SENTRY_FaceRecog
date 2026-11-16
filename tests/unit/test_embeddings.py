import numpy as np
import pytest

from face_recognition.embeddings import (
    SYNTHETIC_USER_CODES,
    Embedder,
    Embedding,
    EmbeddingError,
    EmbeddingSpec,
    FakeEmbedder,
    l2_normalize,
    validate_vector,
)


@pytest.fixture
def fake():
    return FakeEmbedder()


def cos(a: Embedding, b: Embedding) -> float:
    return float(np.dot(a.vector, b.vector))


def test_fake_satisfies_embedder_port(fake):
    assert isinstance(fake, Embedder)


def test_seven_codes_deterministic_and_distinct(fake):
    assert SYNTHETIC_USER_CODES == tuple(f"U00{n}" for n in range(1, 8))
    first = {c: fake.synthetic_embedding(c) for c in SYNTHETIC_USER_CODES}
    again = {c: fake.synthetic_embedding(c) for c in SYNTHETIC_USER_CODES}
    for c in SYNTHETIC_USER_CODES:
        assert np.array_equal(first[c].vector, again[c].vector)
    for i, a in enumerate(SYNTHETIC_USER_CODES):
        for b in SYNTHETIC_USER_CODES[i + 1:]:
            assert abs(cos(first[a], first[b])) < 0.25


def test_same_identity_samples_are_similar(fake):
    a = fake.synthetic_embedding("U007", sample=0, noise=0.3)
    b = fake.synthetic_embedding("U007", sample=1, noise=0.3)
    other = fake.synthetic_embedding("U003", sample=0, noise=0.3)
    assert cos(a, b) > 0.8
    assert cos(a, other) < 0.3
    assert not np.array_equal(a.vector, b.vector)


def test_u007_is_one_identity_regardless_of_vehicle(fake):
    # Vehicles V007/V008 must not change the face identity.
    assert np.array_equal(
        fake.synthetic_embedding("U007").vector, fake.synthetic_embedding("U007").vector
    )


def test_embed_same_pixels_same_vector(fake):
    img = np.arange(112 * 112 * 3, dtype=np.uint8).reshape(112, 112, 3)
    assert np.array_equal(fake.embed(img).vector, fake.embed(img.copy()).vector)
    assert not np.array_equal(fake.embed(img).vector, fake.embed(img + 1).vector)


@pytest.mark.parametrize("bad", [None, np.array([]), np.zeros(5), "face"])
def test_embed_rejects_bad_input(fake, bad):
    with pytest.raises(EmbeddingError):
        fake.embed(bad)


def test_embed_rejects_nan_input(fake):
    img = np.zeros((8, 8), dtype=np.float32)
    img[0, 0] = np.nan
    with pytest.raises(EmbeddingError):
        fake.embed(img)


def test_batch_failure_returns_nothing(fake):
    good = np.ones((8, 8), dtype=np.uint8)
    with pytest.raises(EmbeddingError):
        fake.embed_batch([good, np.array([])])
    assert len(fake.embed_batch([good, good + 1])) == 2


def test_wrong_dimension_rejected():
    spec = EmbeddingSpec("m", 4)
    with pytest.raises(EmbeddingError):
        validate_vector(l2_normalize(np.ones(5)), spec)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_rejected(value):
    spec = EmbeddingSpec("m", 4, normalized=False)
    v = np.array([1, 0, 0, value], dtype=np.float32)
    with pytest.raises(EmbeddingError):
        validate_vector(v, spec)


def test_zero_norm_rejected():
    with pytest.raises(EmbeddingError):
        validate_vector(np.zeros(4, dtype=np.float32), EmbeddingSpec("m", 4, normalized=False))
    with pytest.raises(EmbeddingError):
        l2_normalize(np.zeros(4))


def test_unnormalized_rejected_when_spec_requires_it():
    v = np.array([2, 0, 0, 0], dtype=np.float32)
    with pytest.raises(EmbeddingError):
        validate_vector(v, EmbeddingSpec("m", 4, normalized=True))
    validate_vector(v, EmbeddingSpec("m", 4, normalized=False))


def test_wrong_dtype_and_shape_rejected():
    spec = EmbeddingSpec("m", 4, normalized=False)
    with pytest.raises(EmbeddingError):
        validate_vector(np.ones(4, dtype=np.int32), spec)
    with pytest.raises(EmbeddingError):
        validate_vector(np.ones((2, 2), dtype=np.float32), spec)
    with pytest.raises(EmbeddingError):
        validate_vector([1.0, 0, 0, 0], spec)


def test_embedding_is_read_only(fake):
    e = fake.synthetic_embedding("U001")
    with pytest.raises(ValueError):
        e.vector[0] = 0.0


def test_incompatible_specs_fail_closed():
    base = EmbeddingSpec("model-a", 512, "pre-1")
    base.require_compatible(EmbeddingSpec("model-a", 512, "pre-1"))
    for other in (
        EmbeddingSpec("model-b", 512, "pre-1"),
        EmbeddingSpec("model-a", 128, "pre-1"),
        EmbeddingSpec("model-a", 512, "pre-2"),
        EmbeddingSpec("model-a", 512, "pre-1", metric="euclidean"),
    ):
        with pytest.raises(EmbeddingError):
            base.require_compatible(other)


def test_invalid_spec_rejected():
    with pytest.raises(EmbeddingError):
        EmbeddingSpec("", 512)
    with pytest.raises(EmbeddingError):
        EmbeddingSpec("m", 0)


def test_synthetic_embedding_argument_checks(fake):
    with pytest.raises(EmbeddingError):
        fake.synthetic_embedding("")
    with pytest.raises(EmbeddingError):
        fake.synthetic_embedding("U001", noise=-0.1)
