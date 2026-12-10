"""ArcFace-compatible ONNX embedder (InsightFace buffalo_l recognition model).

Runs the recognition network only (w600k_r50.onnx). It expects an ALREADY
ALIGNED 112x112 BGR uint8 face (alignment is a separate step) and turns it into
a validated, L2-normalized Embedding. It uses onnxruntime directly, so the
`insightface` package is not required.

License note: the InsightFace pretrained weights are non-commercial research only.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .embeddings import Embedding, EmbeddingError, EmbeddingSpec, l2_normalize


class ModelLoadError(EmbeddingError):
    """Raised when the model file, checksum, runtime or config is unusable."""


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_model_input(face_bgr: np.ndarray, size: int = 112, mean: float = 127.5, std: float = 127.5) -> np.ndarray:
    """Aligned BGR uint8 (size, size, 3) -> float32 NCHW tensor, RGB, (x - mean) / std."""
    if not isinstance(face_bgr, np.ndarray):
        raise EmbeddingError("Face input must be a numpy array")
    if face_bgr.dtype != np.uint8:
        raise EmbeddingError("Face input must be uint8 BGR")
    if face_bgr.shape != (size, size, 3):
        raise EmbeddingError(f"Face input must be aligned {size}x{size}x3, got {face_bgr.shape}")
    rgb = face_bgr[:, :, ::-1].astype(np.float32)
    x = (rgb - mean) / std
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...], dtype=np.float32)


class ArcFaceOnnxEmbedder:
    """Implements the Embedder port on top of an ONNX inference session."""

    def __init__(self, session: Any, spec: EmbeddingSpec, input_size: int = 112,
                 mean: float = 127.5, std: float = 127.5):
        self._session = session
        self._spec = spec
        self._size = input_size
        self._mean = mean
        self._std = std
        try:
            self._input_name = session.get_inputs()[0].name
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError("Cannot read model input definition") from exc
        probe = np.zeros((1, 3, input_size, input_size), dtype=np.float32)
        try:
            out = np.asarray(session.run(None, {self._input_name: probe})[0])
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError("Model failed a dry run") from exc
        if out.reshape(-1).shape[0] != spec.dim:
            raise ModelLoadError(
                f"Model outputs {out.reshape(-1).shape[0]} values, config expects {spec.dim}"
            )

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    @classmethod
    def from_model_file(cls, model_path: str | Path, expected_sha256: str | None, spec: EmbeddingSpec,
                        input_size: int = 112, mean: float = 127.5, std: float = 127.5):
        path = Path(model_path)
        if not path.is_file():
            raise ModelLoadError(f"Model file not found: {path}")
        if not expected_sha256:
            raise ModelLoadError(
                "model.sha256 is not set in configs/model.yaml. "
                "Compute it with scripts/model_checksum.py and record it after the license review."
            )
        actual = file_sha256(path)
        if actual.lower() != str(expected_sha256).lower():
            raise ModelLoadError("Model checksum mismatch; refusing to load")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ModelLoadError('onnxruntime is not installed. Run: pip install -e ".[model]"') from exc
        try:
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError("onnxruntime could not load the model") from exc
        return cls(session, spec, input_size=input_size, mean=mean, std=std)

    def embed(self, face: np.ndarray) -> Embedding:
        return self._run(to_model_input(face, self._size, self._mean, self._std))

    def embed_batch(self, faces: Sequence[np.ndarray]) -> list[Embedding]:
        # Validate every input first so one bad face produces no partial output.
        tensors = [to_model_input(f, self._size, self._mean, self._std) for f in faces]
        return [self._run(t) for t in tensors]

    def _run(self, tensor: np.ndarray) -> Embedding:
        try:
            raw = self._session.run(None, {self._input_name: tensor})[0]
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError("Model inference failed") from exc
        vec = np.asarray(raw, dtype=np.float32).reshape(-1)
        if vec.shape[0] != self._spec.dim:
            raise EmbeddingError(f"Wrong output size: expected {self._spec.dim}, got {vec.shape[0]}")
        return Embedding(l2_normalize(vec), self._spec)


def create_embedder(config: dict, model_path: str | Path | None = None) -> ArcFaceOnnxEmbedder:
    """Build the real embedder from merged config. Model path comes from MODEL_PATH."""
    m = config.get("model") or {}
    p = config.get("preprocessing") or {}
    for section, data, key in (("model", m, "model_version"), ("model", m, "embedding_dim"),
                               ("preprocessing", p, "version"), ("preprocessing", p, "crop_size"),
                               ("preprocessing", p, "mean"), ("preprocessing", p, "std")):
        if data.get(key) is None:
            raise ModelLoadError(f"{section}.{key} is not set in config")
    path = model_path or os.environ.get("MODEL_PATH")
    if not path:
        raise ModelLoadError("MODEL_PATH environment variable is not set (point it at the .onnx file)")
    resolved_path = Path(path)
    if not resolved_path.is_absolute() and not resolved_path.is_file():
        repo_candidate = Path(__file__).resolve().parents[2] / resolved_path
        if repo_candidate.is_file():
            resolved_path = repo_candidate
    spec = EmbeddingSpec(
        model_version=m["model_version"],
        dim=int(m["embedding_dim"]),
        preprocessing_version=p["version"],
        metric=m.get("metric", "cosine_similarity"),
    )
    return ArcFaceOnnxEmbedder.from_model_file(
        resolved_path, m.get("sha256"), spec,
        input_size=int(p["crop_size"]), mean=float(p["mean"]), std=float(p["std"]),
    )
