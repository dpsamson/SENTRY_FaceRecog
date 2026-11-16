"""Embedding interface, validation and a deterministic fake embedder.

An embedding is a protected biometric derivative. It is neither a user nor an
authorization. Every embedding carries the spec (model/preprocessing version,
dimension, metric) it was made with, and incompatible specs fail closed.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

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
