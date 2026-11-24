from phase3_fixtures import cfg, make_face, noise_image, raw_config, template  # noqa: F401  (fixtures)
import numpy as np
import pytest

from face_recognition.alignment import (
    AlignmentError,
    align_face,
    estimate_similarity_transform,
    validate_landmarks,
)


def _similarity(scale, deg, t):
    a = np.deg2rad(deg)
    A = scale * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return A, np.asarray(t, dtype=np.float64)


def test_identity(template):
    m = estimate_similarity_transform(template, template)
    assert np.allclose(m, [[1, 0, 0], [0, 1, 0]], atol=1e-9)


def test_recovers_known_transform(template):
    A, t = _similarity(1.6, 10, (70, 60))
    src = template @ A.T + t                      # landmarks as they appear in the photo
    expected = np.hstack([np.linalg.inv(A), (-np.linalg.inv(A) @ t)[:, None]])
    m = estimate_similarity_transform(src, template)
    assert np.allclose(m, expected, atol=1e-8)
    mapped = src @ m[:, :2].T + m[:, 2]
    assert np.allclose(mapped, template, atol=1e-6)


def test_no_reflection(template):
    mirrored = template.copy()
    mirrored[:, 0] = 112 - mirrored[:, 0]
    m = estimate_similarity_transform(mirrored, template)
    assert np.linalg.det(m[:, :2]) > 0


def test_output_shape_dtype_and_determinism(template, noise_image):
    A, t = _similarity(1.5, -8, (80, 70))
    lm = template @ A.T + t
    a = align_face(noise_image, lm, template, 112)
    b = align_face(noise_image, lm, template, 112)
    assert a.image.shape == (112, 112, 3) and a.image.dtype == np.uint8
    assert np.array_equal(a.image, b.image) and np.array_equal(a.matrix, b.matrix)


def test_aligned_output_matches_embedder_contract(template, noise_image):
    from face_recognition.arcface_onnx import to_model_input
    from face_recognition.embeddings import FakeEmbedder

    aligned = align_face(noise_image, template * 1.6 + (70, 60), template, 112)
    tensor = to_model_input(aligned.image)
    assert tensor.shape == (1, 3, 112, 112) and tensor.dtype == np.float32
    FakeEmbedder().embed(aligned.image)


@pytest.mark.parametrize("mutate", [
    lambda lm: lm[:4],                              # wrong shape
    lambda lm: np.where(np.arange(10).reshape(5, 2) == 3, np.nan, lm),
    lambda lm: lm[[1, 0, 2, 3, 4]],                 # eyes swapped
    lambda lm: lm[:, ::-1],                         # x/y swapped -> eyes not ordered
    lambda lm: np.zeros_like(lm),                   # degenerate
    lambda lm: lm * np.array([1, -1]),              # upside down
])
def test_invalid_landmarks_rejected(template, noise_image, mutate):
    with pytest.raises(AlignmentError):
        align_face(noise_image, mutate(template * 1.6 + (70, 60)), template, 112)


def test_bad_inputs_rejected(template):
    lm = template * 1.6 + (70, 60)
    with pytest.raises(AlignmentError):
        align_face(np.zeros((10, 10), np.uint8), lm, template, 112)
    with pytest.raises(AlignmentError):
        align_face(np.zeros((200, 200, 3), np.float32), lm, template, 112)
    with pytest.raises(AlignmentError):
        align_face(np.zeros((200, 200, 3), np.uint8), lm, template, 0)
    with pytest.raises(AlignmentError):
        validate_landmarks("nope")
