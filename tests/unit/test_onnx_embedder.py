import hashlib
from pathlib import Path

import numpy as np
import pytest

from face_recognition.embeddings import (
    ARCFACE_EMBEDDING_DIM,
    Embedder,
    EmbeddingError,
    OnnxArcFaceEmbedder,
    sha256_file,
)


class _Meta:
    def __init__(self, name, shape):
        self.name, self.shape = name, shape


class FakeSession:
    """Stands in for onnxruntime.InferenceSession. No weights needed."""

    def __init__(self, out_fn=None, in_shape=("None", 3, 112, 112), out_shape=(1, 512)):
        self._in = [_Meta("input.1", list(in_shape))]
        self._out = [_Meta("683", list(out_shape))]
        self.calls = []
        self._out_fn = out_fn or (
            lambda x: np.tile(np.arange(1, ARCFACE_EMBEDDING_DIM + 1, dtype=np.float32), (x.shape[0], 1))
        )

    def get_inputs(self):
        return self._in

    def get_outputs(self):
        return self._out

    def run(self, _names, feed):
        x = feed["input.1"]
        self.calls.append(x)
        return [self._out_fn(x)]


def face(value=100):
    return np.full((112, 112, 3), value, dtype=np.uint8)


@pytest.fixture
def emb():
    return OnnxArcFaceEmbedder(session=FakeSession())


def test_satisfies_embedder_port(emb):
    assert isinstance(emb, Embedder)
    assert emb.spec.dim == 512 and emb.spec.metric == "cosine_similarity"


def test_output_is_unit_length_and_read_only(emb):
    e = emb.embed(face())
    assert e.vector.shape == (512,) and e.vector.dtype == np.float32
    assert abs(float(np.linalg.norm(e.vector)) - 1.0) < 1e-3
    with pytest.raises(ValueError):
        e.vector[0] = 0.0


def test_preprocessing_bgr_to_rgb_scaled_nchw():
    sess = FakeSession()
    e = OnnxArcFaceEmbedder(session=sess)
    img = np.zeros((112, 112, 3), dtype=np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = 0, 127, 255  # B, G, R
    e.embed(img)
    x = sess.calls[0]
    assert x.shape == (1, 3, 112, 112) and x.dtype == np.float32
    # channel 0 must be R (255 -> 1.0), channel 2 must be B (0 -> -1.0)
    assert x[0, 0, 0, 0] == pytest.approx(1.0)
    assert x[0, 1, 0, 0] == pytest.approx((127 - 127.5) / 127.5)
    assert x[0, 2, 0, 0] == pytest.approx(-1.0)


def test_from_config_uses_preprocessing_version_and_transform(tmp_path):
    model_cfg = tmp_path / "model.yaml"
    preproc_cfg = tmp_path / "preprocessing.yaml"
    model_cfg.write_text(
        "model:\n  model_version: test-model\n  embedding_dim: 512\n  metric: cosine_distance\n  sha256: null\n",
        encoding="utf-8",
    )
    preproc_cfg.write_text(
        "preprocessing:\n  version: test-preproc-v2\n  crop_size: 64\n  mean: 100\n  std: 50\n",
        encoding="utf-8",
    )
    session = FakeSession(in_shape=("None", 3, 64, 64))

    embedder = OnnxArcFaceEmbedder.from_config(model_cfg, None, session=session)
    sample = np.zeros((64, 64, 3), dtype=np.uint8)
    embedder.embed(sample)

    assert embedder.spec.model_version == "test-model"
    assert embedder.spec.preprocessing_version == "test-preproc-v2"
    assert embedder.spec.metric == "cosine_distance"
    assert session.calls[0].shape == (1, 3, 64, 64)
    np.testing.assert_allclose(session.calls[0], -2.0)


def test_repository_configs_produce_matching_preprocessing_spec():
    config_dir = Path(__file__).resolve().parents[2] / "configs"
    embedder = OnnxArcFaceEmbedder.from_config(
        config_dir / "model.yaml", None, session=FakeSession()
    )

    assert embedder.spec.model_version == "buffalo_l-w600k_r50-1"
    assert embedder.spec.preprocessing_version == "arcface-112-1"
    assert embedder.spec.metric == "cosine_similarity"


def test_batch_runs_once_and_keeps_order():
    sess = FakeSession(out_fn=lambda x: np.stack([np.eye(512, dtype=np.float32)[i] for i in range(x.shape[0])]))
    e = OnnxArcFaceEmbedder(session=sess)
    out = e.embed_batch([face(1), face(2), face(3)])
    assert len(sess.calls) == 1 and sess.calls[0].shape[0] == 3
    assert [int(np.argmax(v.vector)) for v in out] == [0, 1, 2]
    assert e.embed_batch([]) == []


def test_bad_face_in_batch_produces_nothing_and_no_inference(emb):
    with pytest.raises(EmbeddingError):
        emb.embed_batch([face(), np.zeros((50, 50, 3), dtype=np.uint8)])
    assert emb._session.calls == []


@pytest.mark.parametrize(
    "bad",
    [None, "face", np.zeros((112, 112), dtype=np.uint8), np.zeros((112, 112, 3), dtype=np.float32),
     np.zeros((160, 160, 3), dtype=np.uint8)],
)
def test_rejects_wrong_input(emb, bad):
    with pytest.raises(EmbeddingError):
        emb.embed(bad)


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: np.zeros((x.shape[0], 512), dtype=np.float32),             # zero norm
        lambda x: np.full((x.shape[0], 512), np.nan, dtype=np.float32),      # NaN
        lambda x: np.full((x.shape[0], 512), np.inf, dtype=np.float32),      # Inf
        lambda x: np.ones((x.shape[0], 128), dtype=np.float32),              # wrong dim
        lambda x: np.ones((x.shape[0] + 1, 512), dtype=np.float32),          # wrong count
    ],
)
def test_bad_model_output_fails_closed(fn):
    e = OnnxArcFaceEmbedder(session=FakeSession(out_fn=fn))
    with pytest.raises(EmbeddingError):
        e.embed(face())


def test_inference_exception_is_wrapped():
    def boom(_x):
        raise RuntimeError("secret path /x/y")

    e = OnnxArcFaceEmbedder(session=FakeSession(out_fn=boom))
    with pytest.raises(EmbeddingError) as ei:
        e.embed(face())
    assert "secret" not in str(ei.value)


def test_rejects_wrong_model_io_shapes():
    with pytest.raises(EmbeddingError):
        OnnxArcFaceEmbedder(session=FakeSession(in_shape=("None", 3, 224, 224)))
    with pytest.raises(EmbeddingError):
        OnnxArcFaceEmbedder(session=FakeSession(out_shape=(1, 128)))


def test_missing_path_or_file_fails():
    with pytest.raises(EmbeddingError):
        OnnxArcFaceEmbedder(None, "a" * 64)
    with pytest.raises(EmbeddingError):
        OnnxArcFaceEmbedder("does/not/exist.onnx", "a" * 64)


def test_missing_checksum_refuses_to_load(tmp_path):
    f = tmp_path / "m.onnx"
    f.write_bytes(b"not a model")
    with pytest.raises(EmbeddingError):
        OnnxArcFaceEmbedder(f, None)


def test_checksum_mismatch_refuses_to_load(tmp_path):
    f = tmp_path / "m.onnx"
    f.write_bytes(b"not a model")
    with pytest.raises(EmbeddingError, match="checksum"):
        OnnxArcFaceEmbedder(f, "0" * 64)


def test_sha256_file_matches_hashlib(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc" * 1000)
    assert sha256_file(f) == hashlib.sha256(b"abc" * 1000).hexdigest()


def test_matching_checksum_but_invalid_onnx_fails_cleanly(tmp_path):
    pytest.importorskip("onnxruntime")
    f = tmp_path / "m.onnx"
    f.write_bytes(b"not a model")
    with pytest.raises(EmbeddingError):
        OnnxArcFaceEmbedder(f, sha256_file(f))


def test_real_session_load_with_tiny_stand_in_model(tmp_path):
    """Loads a tiny generated ONNX file through the real onnxruntime path."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(rng.standard_normal((3, 512)).astype(np.float32), "W")
    graph = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["input.1"], ["p"]),
            helper.make_node("Flatten", ["p"], ["f"], axis=1),
            helper.make_node("MatMul", ["f", "W"], ["683"]),
        ],
        "tiny",
        [helper.make_tensor_value_info("input.1", TensorProto.FLOAT, [None, 3, 112, 112])],
        [helper.make_tensor_value_info("683", TensorProto.FLOAT, [None, 512])],
        initializer=[w],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    f = tmp_path / "tiny.onnx"
    onnx.save(model, str(f))

    e = OnnxArcFaceEmbedder(f, sha256_file(f))
    a = e.embed(face(40))
    assert a.vector.shape == (512,)
    assert np.array_equal(a.vector, e.embed(face(40)).vector)  # deterministic
    assert len(e.embed_batch([face(10), face(200)])) == 2
