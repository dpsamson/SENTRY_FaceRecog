"""Embedding interface, validation and a deterministic fake embedder.

An embedding is a protected biometric derivative. It is neither a user nor an
authorization. Every embedding carries the spec (model/preprocessing version,
dimension, metric) it was made with, and incompatible specs fail closed.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

FAKE_EMBEDDING_DIM = 512
FAKE_MODEL_VERSION = "fake-embedder-1"
SYNTHETIC_USER_CODES = tuple(f"U{n:03d}" for n in range(1, 8))  # U001-U007
_NORM_TOLERANCE = 1e-3


class EmbeddingError(ValueError):
    """Raised when an embedding cannot be generated, validated or compared."""


@dataclass(frozen=True)
class EmbeddingSpec:
    """Everything needed to decide whether two embeddings are comparable."""

    model_version: str
    dim: int
    preprocessing_version: str = "preproc-unset"
    metric: str = "cosine_similarity"
    normalized: bool = True

    def __post_init__(self) -> None:
        if not self.model_version:
            raise EmbeddingError("model_version is required")
        if not isinstance(self.dim, int) or self.dim <= 0:
            raise EmbeddingError("dim must be a positive integer")

    def require_compatible(self, other: "EmbeddingSpec") -> None:
        for field in ("model_version", "dim", "preprocessing_version", "metric", "normalized"):
            if getattr(self, field) != getattr(other, field):
                raise EmbeddingError(
                    f"Incompatible embedding specs: {field} "
                    f"{getattr(self, field)!r} != {getattr(other, field)!r}"
                )


@dataclass(frozen=True)
class Embedding:
    """A validated vector plus the spec that produced it."""

    vector: np.ndarray
    spec: EmbeddingSpec

    def __post_init__(self) -> None:
        validate_vector(self.vector, self.spec)
        self.vector.setflags(write=False)


def validate_vector(vector: np.ndarray, spec: EmbeddingSpec) -> None:
    """Reject anything that is not a usable embedding for `spec`."""
    if not isinstance(vector, np.ndarray) or vector.ndim != 1:
        raise EmbeddingError("Embedding must be a 1-D numpy array")
    if vector.shape[0] != spec.dim:
        raise EmbeddingError(f"Wrong dimension: expected {spec.dim}, got {vector.shape[0]}")
    if not np.issubdtype(vector.dtype, np.floating):
        raise EmbeddingError("Embedding must be floating point")
    if not np.all(np.isfinite(vector)):
        raise EmbeddingError("Embedding contains NaN or Inf")
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise EmbeddingError("Embedding has zero norm")
    if spec.normalized and abs(norm - 1.0) > _NORM_TOLERANCE:
        raise EmbeddingError(f"Embedding is not L2-normalized (norm={norm:.4f})")


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Return a unit-length float32 copy. Raises on zero or non-finite input."""
    v = np.asarray(vector, dtype=np.float32)
    if not np.all(np.isfinite(v)):
        raise EmbeddingError("Cannot normalize NaN or Inf")
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        raise EmbeddingError("Cannot normalize a zero vector")
    return (v / norm).astype(np.float32)


@runtime_checkable
class Embedder(Protocol):
    """Port implemented by the fake embedder now and the real model later.

    `embed` takes one aligned, preprocessed face and returns a validated
    Embedding, or raises EmbeddingError. A failure never yields a partial result.
    """

    @property
    def spec(self) -> EmbeddingSpec: ...

    def embed(self, face: np.ndarray) -> Embedding: ...

    def embed_batch(self, faces: Sequence[np.ndarray]) -> list[Embedding]: ...


def _seeded_unit_vector(seed_bytes: bytes, dim: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(seed_bytes).digest()[:8], "big")
    return l2_normalize(np.random.default_rng(seed).standard_normal(dim))


class FakeEmbedder:
    """Deterministic embedder for tests. Needs no weights, camera or network.

    * `embed(face)`: same pixels always give the same vector.
    * `synthetic_embedding(label, sample, noise)`: stable per-identity vectors.
      Different labels are near-orthogonal; samples of one label are similar,
      with similarity controlled by `noise`.

    Results only exercise code paths. They say nothing about real accuracy.
    """

    def __init__(self, dim: int = FAKE_EMBEDDING_DIM, preprocessing_version: str = "preproc-fake"):
        self._spec = EmbeddingSpec(
            model_version=FAKE_MODEL_VERSION,
            dim=dim,
            preprocessing_version=preprocessing_version,
        )

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    def embed(self, face: np.ndarray) -> Embedding:
        if not isinstance(face, np.ndarray) or face.size == 0 or face.ndim not in (2, 3):
            raise EmbeddingError("Face input must be a non-empty 2-D or 3-D array")
        if not np.all(np.isfinite(face)):
            raise EmbeddingError("Face input contains NaN or Inf")
        seed = face.tobytes() + str(face.shape).encode()
        return Embedding(_seeded_unit_vector(seed, self._spec.dim), self._spec)

    def embed_batch(self, faces: Sequence[np.ndarray]) -> list[Embedding]:
        # Build everything first so one bad item produces no partial output.
        return [self.embed(f) for f in faces]

    def synthetic_embedding(self, label: str, sample: int = 0, noise: float = 0.0) -> Embedding:
        """Stable vector for an identity label (e.g. 'U007' or 'UNKNOWN-1')."""
        if not label:
            raise EmbeddingError("label is required")
        if noise < 0:
            raise EmbeddingError("noise must be >= 0")
        base = _seeded_unit_vector(f"identity:{label}".encode(), self._spec.dim)
        if noise > 0:
            jitter = _seeded_unit_vector(f"sample:{label}:{sample}".encode(), self._spec.dim)
            base = l2_normalize(base + noise * jitter)
        return Embedding(base, self._spec)


# --------------------------------------------------------------------------
# Real model: InsightFace buffalo_l recognition model (w600k_r50.onnx)
# --------------------------------------------------------------------------
# LICENSE: code is MIT, but the pretrained weights are NON-COMMERCIAL RESEARCH
# ONLY. Weights stay outside Git; the path comes from MODEL_PATH in a private .env.
ARCFACE_INPUT_SIZE = (112, 112)  # (height, width) of an already aligned face
ARCFACE_EMBEDDING_DIM = 512
ARCFACE_MODEL_VERSION = "buffalo_l-w600k_r50-1"
ARCFACE_PREPROCESSING_VERSION = "arcface-112-1"
_CHUNK = 1024 * 1024


def sha256_file(path: str | Path) -> str:
    """Stream a file through SHA-256 so large weights are not read into memory."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


class OnnxArcFaceEmbedder:
    """ArcFace-compatible embedder backed by an ONNX Runtime CPU session.

    Input to `embed` is one ALIGNED 112x112 BGR uint8 face (the output of
    alignment.py). Nothing is resized here, because silently rescaling would
    hide an alignment bug. Preprocessing matches the model artifact:
    BGR -> RGB, (x - 127.5) / 127.5, NCHW float32. The raw model output is not
    unit length, so each vector is L2-normalized and then validated.

    Fails closed: missing file, checksum mismatch, wrong input/output shape or any
    bad output raises EmbeddingError and never yields a partial result.

    Tests inject `session` (anything with get_inputs/get_outputs/run) so no
    weights are needed. When `session` is None the file is verified first.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        expected_sha256: str | None = None,
        *,
        model_version: str = ARCFACE_MODEL_VERSION,
        preprocessing_version: str = ARCFACE_PREPROCESSING_VERSION,
        dim: int = ARCFACE_EMBEDDING_DIM,
        metric: str = "cosine_similarity",
        input_size: int = ARCFACE_INPUT_SIZE[0],
        mean: float = 127.5,
        std: float = 127.5,
        session: Any = None,
    ):
        if not isinstance(input_size, int) or input_size <= 0:
            raise EmbeddingError("input_size must be a positive integer")
        if not np.isfinite([mean, std]).all() or std <= 0:
            raise EmbeddingError("preprocessing mean/std must be finite and std must be positive")
        self._spec = EmbeddingSpec(
            model_version=model_version,
            dim=dim,
            preprocessing_version=preprocessing_version,
            metric=metric,
        )
        self._input_size = input_size
        self._mean = float(mean)
        self._std = float(std)
        if session is None:
            session = self._open_verified_session(model_path, expected_sha256)
        self._session = session
        self._input_name = self._check_io(session, dim, input_size)

    @staticmethod
    def _open_verified_session(model_path, expected_sha256):
        if not model_path:
            raise EmbeddingError("MODEL_PATH is not set")
        path = Path(model_path)
        if not path.is_file():
            raise EmbeddingError(f"Model file not found: {path.name}")
        if not expected_sha256:
            raise EmbeddingError("expected sha256 is required to load real weights")
        actual = sha256_file(path)
        if actual.lower() != expected_sha256.lower():
            raise EmbeddingError("Model checksum mismatch; refusing to load weights")
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise EmbeddingError("onnxruntime is not installed in this environment") from exc
        try:
            return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        except Exception as exc:  # onnxruntime raises several unrelated types
            raise EmbeddingError(f"Could not load model: {type(exc).__name__}") from exc

    @staticmethod
    def _check_io(session: Any, dim: int, input_size: int = ARCFACE_INPUT_SIZE[0]) -> str:
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise EmbeddingError("Model must have exactly one input and one output")
        shape = list(inputs[0].shape)
        if len(shape) != 4 or shape[1:] != [3, input_size, input_size]:
            raise EmbeddingError(f"Unexpected model input shape: {shape}")
        out_shape = list(outputs[0].shape)
        if not out_shape or out_shape[-1] != dim:
            raise EmbeddingError(f"Unexpected model output shape: {out_shape}")
        return inputs[0].name

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    def _preprocess(self, face: np.ndarray) -> np.ndarray:
        h = w = self._input_size
        if not isinstance(face, np.ndarray) or face.dtype != np.uint8:
            raise EmbeddingError("Face must be a uint8 numpy array")
        if face.shape != (h, w, 3):
            raise EmbeddingError(f"Face must be an aligned {h}x{w}x3 BGR image, got {face.shape}")
        rgb = face[:, :, ::-1].astype(np.float32)
        return ((rgb - self._mean) / self._std).transpose(2, 0, 1)  # HWC -> CHW

    def embed(self, face: np.ndarray) -> Embedding:
        return self.embed_batch([face])[0]

    def embed_batch(self, faces: Sequence[np.ndarray]) -> list[Embedding]:
        if len(faces) == 0:
            return []
        # Preprocess everything first so one bad face produces no output at all.
        batch = np.stack([self._preprocess(f) for f in faces]).astype(np.float32)
        try:
            raw = self._session.run(None, {self._input_name: batch})[0]
        except Exception as exc:
            raise EmbeddingError(f"Inference failed: {type(exc).__name__}") from exc
        raw = np.asarray(raw)
        if raw.shape != (len(faces), self._spec.dim):
            raise EmbeddingError(f"Unexpected output shape: {raw.shape}")
        return [Embedding(l2_normalize(row), self._spec) for row in raw]

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        model_path: str | Path | None,
        *,
        preprocessing_config_path: str | Path | None = None,
        session: Any = None,
    ) -> "OnnxArcFaceEmbedder":
        """Build from model/preprocessing YAML; weights normally come from MODEL_PATH."""
        import yaml

        config_path = Path(config_path)
        try:
            model_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))["model"]
            preprocessing_path = (
                Path(preprocessing_config_path)
                if preprocessing_config_path
                else config_path.with_name("preprocessing.yaml")
            )
            preprocessing_cfg = yaml.safe_load(preprocessing_path.read_text(encoding="utf-8"))["preprocessing"]
            preprocessing_version = preprocessing_cfg["version"]
            input_size = int(preprocessing_cfg["crop_size"])
            mean = float(preprocessing_cfg["mean"])
            std = float(preprocessing_cfg["std"])
        except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
            raise EmbeddingError("Model or preprocessing config is missing or invalid") from exc
        if not isinstance(preprocessing_version, str) or not preprocessing_version.strip():
            raise EmbeddingError("preprocessing.version must be a non-empty string")
        return cls(
            model_path,
            model_cfg.get("sha256"),
            model_version=model_cfg["model_version"],
            preprocessing_version=preprocessing_version,
            dim=int(model_cfg["embedding_dim"]),
            metric=model_cfg.get("metric", "cosine_similarity"),
            input_size=input_size,
            mean=mean,
            std=std,
            session=session,
        )
