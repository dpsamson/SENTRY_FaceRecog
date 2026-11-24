"""Phase 3 pipeline: safe image reading -> detection -> quality -> alignment.

Output of an accepted image is a 112x112 BGR uint8 face, exactly what the
embedder expects (it converts BGR -> RGB and applies (x - mean) / std itself).

Everything is driven by configs/preprocessing.yaml. `config_hash` fingerprints
the settings that affect the output so results can be traced to a config.
This module never identifies anyone and never selects among several faces.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import yaml

from .alignment import AlignedFace, AlignmentError, align_face
from .detection import (
    DetectionStatus,
    FaceDetector,
    QualityPolicy,
    QualityReport,
    assess_quality,
    detect_faces,
)


class PreprocessingConfigError(ValueError):
    """Raised when preprocessing configuration is missing or invalid."""


class ImageRejected(Exception):
    """Raised by read_image with a short machine-readable reason code."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class ImageLimits:
    max_file_bytes: int
    max_pixels: int
    allowed_extensions: tuple[str, ...]


@dataclass(frozen=True)
class PreprocessingConfig:
    version: str
    crop_size: int
    mean: float
    std: float
    template: np.ndarray
    quality: QualityPolicy
    limits: ImageLimits
    config_hash: str

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "PreprocessingConfig":
        for section in ("preprocessing", "quality", "image_limits"):
            if not isinstance(config.get(section), Mapping):
                raise PreprocessingConfigError(f"'{section}' section is missing from config")
        p = config["preprocessing"]
        for key in ("version", "crop_size", "mean", "std", "landmark_template_112"):
            if p.get(key) in (None, ""):
                raise PreprocessingConfigError(f"preprocessing.{key} is not set")
        try:
            crop = int(p["crop_size"])
            mean, std = float(p["mean"]), float(p["std"])
            template = np.array(p["landmark_template_112"], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise PreprocessingConfigError("preprocessing values must be numeric") from exc
        if crop <= 0 or std <= 0:
            raise PreprocessingConfigError("crop_size and std must be positive")
        if template.shape != (5, 2) or not np.all(np.isfinite(template)):
            raise PreprocessingConfigError("landmark_template_112 must be 5 finite [x, y] points")
        # The template is defined for a 112 crop; scale it if crop_size differs.
        template = template * (crop / 112.0)
        template.setflags(write=False)

        lim = config["image_limits"]
        try:
            limits = ImageLimits(
                max_file_bytes=int(lim["max_file_bytes"]),
                max_pixels=int(lim["max_pixels"]),
                allowed_extensions=tuple(str(e).lower() for e in lim["allowed_extensions"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise PreprocessingConfigError("image_limits is incomplete or invalid") from exc
        if limits.max_file_bytes <= 0 or limits.max_pixels <= 0 or not limits.allowed_extensions:
            raise PreprocessingConfigError("image_limits values must be positive")

        try:
            quality = QualityPolicy.from_config(config["quality"])
        except ValueError as exc:
            raise PreprocessingConfigError(str(exc)) from exc

        fingerprint = {k: config[k] for k in ("preprocessing", "detection", "quality", "image_limits") if k in config}
        digest = hashlib.sha256(
            json.dumps(fingerprint, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return cls(str(p["version"]), crop, mean, std, template, quality, limits, digest)


def load_raw_config(path: str | Path) -> dict:
    """Read a YAML config file into a dict (use with PreprocessingConfig / create_detector)."""
    p = Path(path)
    if not p.is_file():
        raise PreprocessingConfigError(f"Config file not found: {p}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise PreprocessingConfigError(f"Invalid YAML in {p}") from exc
    if not isinstance(data, dict):
        raise PreprocessingConfigError("Config must be a mapping")
    return data


# --------------------------------------------------------------------------
# Safe image reading
# --------------------------------------------------------------------------
_SOF_MARKERS = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def _sniff(data: bytes) -> str | None:
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    return None


def _peek_dimensions(data: bytes, kind: str) -> tuple[int, int] | None:
    """(width, height) from the header, so huge images are rejected BEFORE decoding."""
    if kind == "png":
        if len(data) < 24 or data[12:16] != b"IHDR":
            return None
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    i, n = 2, len(data)
    while i + 9 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker == 0xFF:
            i += 1
            continue
        if marker == 0xD8 or marker == 0x01 or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        if marker in _SOF_MARKERS:
            return int.from_bytes(data[i + 7:i + 9], "big"), int.from_bytes(data[i + 5:i + 7], "big")
        i += 2 + int.from_bytes(data[i + 2:i + 4], "big")
    return None


_EXT_KIND = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png"}


def read_image(path: str | Path, limits: ImageLimits) -> np.ndarray:
    """Decode a file to BGR uint8 or raise ImageRejected(reason). Never crashes on bad files."""
    p = Path(path)
    if not p.is_file():
        raise ImageRejected("file_missing")
    ext = p.suffix.lower()
    if ext not in limits.allowed_extensions or ext not in _EXT_KIND:
        raise ImageRejected("extension_not_allowed")
    size = p.stat().st_size
    if size == 0:
        raise ImageRejected("empty_file")
    if size > limits.max_file_bytes:
        raise ImageRejected("file_too_large")
    data = p.read_bytes()
    kind = _sniff(data)
    if kind is None:
        raise ImageRejected("unsupported_content")
    if kind != _EXT_KIND[ext]:
        raise ImageRejected("extension_mismatch")
    dims = _peek_dimensions(data, kind)
    if dims is None:
        raise ImageRejected("undecodable")
    width, height = dims
    if width <= 0 or height <= 0:
        raise ImageRejected("undecodable")
    if width * height > limits.max_pixels:
        raise ImageRejected("image_too_large")
    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        image = None
    if image is None:
        raise ImageRejected("undecodable")
    return image


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
class ProcessStatus(str, Enum):
    ACCEPTED = "accepted"
    NO_FACE = "no_face"
    MULTIPLE_FACES = "multiple_faces"
    INVALID_IMAGE = "invalid_image"
    QUALITY_REJECTED = "quality_rejected"


@dataclass(frozen=True)
class ProcessResult:
    status: ProcessStatus
    reasons: tuple[str, ...]
    face_count: int
    aligned: AlignedFace | None
    quality: QualityReport | None
    preprocessing_version: str
    config_hash: str


def process_image(image: np.ndarray, detector: FaceDetector, cfg: PreprocessingConfig) -> ProcessResult:
    """Detect -> quality-check -> align. `aligned` is set only when status is ACCEPTED."""

    def result(status, reasons, count=0, aligned=None, quality=None):
        return ProcessResult(status, tuple(reasons), count, aligned, quality, cfg.version, cfg.config_hash)

    det = detect_faces(image, detector, max_pixels=cfg.limits.max_pixels)
    if det.status is DetectionStatus.INVALID_IMAGE:
        return result(ProcessStatus.INVALID_IMAGE, [det.reason or "invalid_image"])
    if det.status is DetectionStatus.NO_FACE:
        return result(ProcessStatus.NO_FACE, ["no_face"])
    if det.status is DetectionStatus.MULTIPLE_FACES:
        # Deliberately NOT picking the largest face. The caller must re-capture.
        return result(ProcessStatus.MULTIPLE_FACES, ["multiple_faces"], det.face_count)

    face = det.faces[0]
    quality = assess_quality(image, face, cfg.quality)
    if not quality.passed:
        return result(ProcessStatus.QUALITY_REJECTED, quality.reasons, 1, None, quality)
    try:
        aligned = align_face(image, face.landmarks, cfg.template, cfg.crop_size)
    except AlignmentError:
        return result(ProcessStatus.QUALITY_REJECTED, ["alignment_failed"], 1, None, quality)
    return result(ProcessStatus.ACCEPTED, [], 1, aligned, quality)


def process_file(path: str | Path, detector: FaceDetector, cfg: PreprocessingConfig) -> ProcessResult:
    """Read an image file safely, then run the pipeline."""
    try:
        image = read_image(path, cfg.limits)
    except ImageRejected as exc:
        return ProcessResult(ProcessStatus.INVALID_IMAGE, (exc.reason,), 0, None, None, cfg.version, cfg.config_hash)
    return process_image(image, detector, cfg)
