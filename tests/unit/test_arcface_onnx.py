from pathlib import Path

import numpy as np
import pytest

from face_recognition.arcface_onnx import (
    ArcFaceOnnxEmbedder,
    ModelLoadError,
    create_embedder,
    file_sha256,
    to_model_input,
)
from face_recognition.embeddings import Embedder, EmbeddingError, EmbeddingSpec
from face_recognition.utils import load_config

ENTRY = Path(__file__).resolve().parents[2] / "configs" / "entry.example.yaml"
SPEC = EmbeddingSpec("test-model", 512, "arcface-112-1")


class _Input:
    name = "data"


class FakeSession:
    """Stands in for onnxruntime. Output depends on the input so results vary."""

    def __init__(self, out_dim=512, fail=False, nan=False):
        self.out_dim, self.fail, self.nan = out_dim, fail, nan
        self.calls = []

    def get_inputs(self):
        return [_Input()]

    def run(self, _outputs, feed):
        x = feed["data"]
        self.calls.append(x)
        if self.fail:
            raise RuntimeError("boom")
        seed = int(abs(float(x.sum())) * 1000) % (2**32)
        out = np.random.default_rng(seed).standard_normal((1, self.out_dim)).astype(np.float32)
        if self.nan:
            out[0, 0] = np.nan
        return [out]


def face(value=0, shape=(112, 112, 3)):
    return np.full(shape, value, dtype=np.uint8)


def test_to_model_input_layout_order_and_scale():
    f = np.zeros((112, 112, 3), dtype=np.uint8)
    f[..., 0], f[..., 1], f[..., 2] = 0, 127, 255  # B, G, R
    x = to_model_input(f)
    assert x.shape == (1, 3, 112, 112) and x.dtype == np.float32
    # Channel 0 of the tensor must be RED (255 -> 1.0), channel 2 BLUE (0 -> -1.0).
    assert np.allclose(x[0, 0], 1.0)
    assert np.allclose(x[0, 1], (127 - 127.5) / 127.5)
    assert np.allclose(x[0, 2], -1.0)


@pytest.mark.parametrize("bad", [None, "x", np.zeros((112, 112, 3), np.float32),
                                 np.zeros((100, 100, 3), np.uint8), np.zeros((112, 112), np.uint8)])
def test_to_model_input_rejects_bad_faces(bad):
    with pytest.raises(EmbeddingError):
        to_model_input(bad)


def test_embedder_returns_valid_unit_embedding():
    emb = ArcFaceOnnxEmbedder(FakeSession(), SPEC)
    assert isinstance(emb, Embedder)
    e = emb.embed(face(10))
    assert e.vector.shape == (512,)
    assert abs(float(np.linalg.norm(e.vector)) - 1.0) < 1e-3
    assert e.spec == SPEC
    assert np.array_equal(e.vector, emb.embed(face(10)).vector)
    assert not np.array_equal(e.vector, emb.embed(face(200)).vector)


def test_session_receives_nchw_float32():
    s = FakeSession()
    ArcFaceOnnxEmbedder(s, SPEC).embed(face(5))
    assert s.calls[-1].shape == (1, 3, 112, 112) and s.calls[-1].dtype == np.float32


def test_wrong_model_output_size_rejected_at_load():
    with pytest.raises(ModelLoadError):
        ArcFaceOnnxEmbedder(FakeSession(out_dim=128), SPEC)


def test_inference_failure_and_nan_fail_closed():
    with pytest.raises(ModelLoadError):
        ArcFaceOnnxEmbedder(FakeSession(fail=True), SPEC)
    s = FakeSession()
    emb = ArcFaceOnnxEmbedder(s, SPEC)
    s.fail = True
    with pytest.raises(EmbeddingError):
        emb.embed(face(1))
    s.fail, s.nan = False, True
    with pytest.raises(EmbeddingError):
        emb.embed(face(1))


def test_batch_is_all_or_nothing():
    s = FakeSession()
    emb = ArcFaceOnnxEmbedder(s, SPEC)
    before = len(s.calls)
    with pytest.raises(EmbeddingError):
        emb.embed_batch([face(1), face(2, shape=(50, 50, 3))])
    assert len(s.calls) == before  # nothing was run
    assert len(emb.embed_batch([face(1), face(2)])) == 2


def test_from_model_file_guards(tmp_path):
    f = tmp_path / "m.onnx"
    f.write_bytes(b"not a real model")
    with pytest.raises(ModelLoadError):
        ArcFaceOnnxEmbedder.from_model_file(tmp_path / "missing.onnx", "abc", SPEC)
    with pytest.raises(ModelLoadError):
        ArcFaceOnnxEmbedder.from_model_file(f, None, SPEC)
    with pytest.raises(ModelLoadError):
        ArcFaceOnnxEmbedder.from_model_file(f, "0" * 64, SPEC)
    with pytest.raises(ModelLoadError):  # right checksum, but not a valid ONNX file
        ArcFaceOnnxEmbedder.from_model_file(f, file_sha256(f), SPEC)


def test_create_embedder_refuses_unset_config(monkeypatch):
    monkeypatch.delenv("MODEL_PATH", raising=False)
    cfg = load_config(ENTRY)
    with pytest.raises(ModelLoadError):  # MODEL_PATH missing
        create_embedder(cfg)
    cfg["preprocessing"]["mean"] = None
    with pytest.raises(ModelLoadError):  # null config value
        create_embedder(cfg, "somewhere.onnx")


def test_shipped_config_is_complete_except_checksum():
    cfg = load_config(ENTRY)
    assert cfg["model"]["embedding_dim"] == 512
    sha = cfg["model"]["sha256"]
    assert sha is None or (len(sha) == 64 and all(c in "0123456789abcdef" for c in sha.lower()))
    assert cfg["preprocessing"]["crop_size"] == 112
    assert len(cfg["preprocessing"]["landmark_template_112"]) == 5


def _tiny_onnx(path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    inp = helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, 3, 112, 112])
    out = helper.make_tensor_value_info("fc1", TensorProto.FLOAT, [1, 512])
    w = numpy_helper.from_array(
        np.random.default_rng(0).standard_normal((3, 512)).astype(np.float32), "w")
    nodes = [
        helper.make_node("GlobalAveragePool", ["data"], ["p"]),
        helper.make_node("Flatten", ["p"], ["f"], axis=1),
        helper.make_node("MatMul", ["f", "w"], ["fc1"]),
    ]
    model = helper.make_model(helper.make_graph(nodes, "tiny", [inp], [out], [w]),
                              opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def test_real_onnxruntime_load_path(tmp_path):
    pytest.importorskip("onnxruntime")
    p = tmp_path / "tiny.onnx"
    _tiny_onnx(p)
    emb = ArcFaceOnnxEmbedder.from_model_file(p, file_sha256(p), SPEC)
    rng = np.random.default_rng(1)
    a = emb.embed(rng.integers(0, 256, (112, 112, 3), dtype=np.uint8))
    b = emb.embed(rng.integers(0, 256, (112, 112, 3), dtype=np.uint8))
    assert a.vector.shape == (512,)
    assert abs(float(np.linalg.norm(a.vector)) - 1.0) < 1e-3
    assert not np.array_equal(a.vector, b.vector)
    with pytest.raises(ModelLoadError):  # wrong checksum is refused
        ArcFaceOnnxEmbedder.from_model_file(p, "f" * 64, SPEC)


def test_create_embedder_end_to_end_with_tiny_model(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    p = tmp_path / "tiny.onnx"
    _tiny_onnx(p)
    cfg = load_config(ENTRY)
    cfg["model"]["sha256"] = file_sha256(p)
    monkeypatch.setenv("MODEL_PATH", str(p))
    emb = create_embedder(cfg)
    assert emb.spec.model_version == "buffalo_l-w600k_r50-1"
    assert emb.embed(face(30)).vector.shape == (512,)
