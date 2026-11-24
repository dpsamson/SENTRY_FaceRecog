"""Face detection and quality gating (Phase 3).

Detection answers "where are the faces and how many", never "who". It does not
identify anyone and it never picks a face on its own: zero faces, several faces
and poor quality are reported explicitly so no later stage can silently use the
"largest" face.

Design:
* `FaceDetector` is a port. Tests inject `FakeDetector`; no weights, GPU or
  camera are needed. The default adapter is OpenCV YuNet (`YuNetDetector`).
* Missing or unverified detector weights raise `DetectorLoadError`. Nothing is
  ever fabricated.
* Quality thresholds come from configs/preprocessing.yaml (`quality:`), not code.
  They are starting values to be tuned on CALIBRATION sessions only.

Limits (be honest in reports): blur, exposure, size and pose are measured.
Occlusion is NOT measured directly; detector confidence and "face cut off by the
frame edge" are only proxies for it.

Landmark order (same as YuNet and the ArcFace template): the eye that appears on
the image LEFT first, then the image-right eye, nose tip, image-left mouth
corner, image-right mouth corner.
"""
from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import cv2
import numpy as np

LANDMARK_COUNT = 5


class DetectionError(ValueError):
    """Raised for invalid detector output or configuration."""


class DetectorLoadError(DetectionError):
    """Raised when detector weights are missing, unverified or unusable."""


class DetectionStatus(str, Enum):
    OK = "ok"                        # exactly one face
    NO_FACE = "no_face"
    MULTIPLE_FACES = "multiple_faces"
    INVALID_IMAGE = "invalid_image"


@dataclass(frozen=True)
class FaceDetection:
    """One detected face. `box` is (x, y, w, h) in pixels; landmarks are (5, 2)."""

    box: tuple[float, float, float, float]
    landmarks: np.ndarray
    score: float

    def __post_init__(self) -> None:
        lm = np.array(self.landmarks, dtype=np.float32)  # private copy
        if lm.shape != (LANDMARK_COUNT, 2) or not np.all(np.isfinite(lm)):
            raise DetectionError("landmarks must be a finite (5, 2) array")
        box = tuple(float(v) for v in self.box)
        if len(box) != 4 or not all(math.isfinite(v) for v in box) or box[2] <= 0 or box[3] <= 0:
            raise DetectionError("box must be finite (x, y, w, h) with positive w and h")
        score = float(self.score)
        if not math.isfinite(score):
            raise DetectionError("score must be finite")
        lm.setflags(write=False)
        object.__setattr__(self, "landmarks", lm)
        object.__setattr__(self, "box", box)
        object.__setattr__(self, "score", score)


@dataclass(frozen=True)
class DetectionResult:
    status: DetectionStatus
    faces: tuple[FaceDetection, ...] = ()
    reason: str | None = None

    @property
    def face_count(self) -> int:
        return len(self.faces)


@runtime_checkable
class FaceDetector(Protocol):
    """Port: BGR uint8 image -> every face found (any order, possibly empty)."""

    def detect(self, image_bgr: np.ndarray) -> Sequence[FaceDetection]: ...


class FakeDetector:
    """Returns a preset list of faces. For tests only; says nothing about accuracy."""

    def __init__(self, faces: Sequence[FaceDetection] = ()):
        self._faces = list(faces)

    def detect(self, image_bgr: np.ndarray) -> Sequence[FaceDetection]:
        return list(self._faces)


def validate_image_array(image: Any, max_pixels: int | None = None) -> str | None:
    """Return a reason code if `image` is not a usable BGR uint8 image, else None."""
    if not isinstance(image, np.ndarray):
        return "not_an_array"
    if image.ndim != 3 or image.shape[2] != 3:
        return "not_bgr_image"
    if image.dtype != np.uint8:
        return "not_uint8"
    if image.shape[0] < 2 or image.shape[1] < 2:
        return "empty_image"
    if max_pixels is not None and image.shape[0] * image.shape[1] > max_pixels:
        return "image_too_large"
    return None


def detect_faces(image: np.ndarray, detector: FaceDetector, *, max_pixels: int | None = None) -> DetectionResult:
    """Run `detector` and classify the outcome. Never selects a face for the caller."""
    reason = validate_image_array(image, max_pixels)
    if reason:
        return DetectionResult(DetectionStatus.INVALID_IMAGE, (), reason)
    try:
        found = tuple(detector.detect(image))
    except (cv2.error, DetectionError):
        return DetectionResult(DetectionStatus.INVALID_IMAGE, (), "detector_error")
    # Deterministic order for reports: best score first, then left to right.
    faces = tuple(sorted(found, key=lambda f: (-f.score, f.box[0], f.box[1])))
    if not faces:
        return DetectionResult(DetectionStatus.NO_FACE, (), "no_face")
    if len(faces) > 1:
        return DetectionResult(DetectionStatus.MULTIPLE_FACES, faces, "multiple_faces")
    return DetectionResult(DetectionStatus.OK, faces, None)


# --------------------------------------------------------------------------
# OpenCV YuNet adapter (default detector)
# --------------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class YuNetDetector:
    """OpenCV YuNet face detector (box + 5 landmarks). CPU only.

    Needs the YuNet .onnx weights file, kept OUTSIDE Git. Check its license and
    record the checksum before use.
    """

    def __init__(self, model_path: str | Path | None, *, score_threshold: float = 0.7,
                 nms_threshold: float = 0.3, top_k: int = 20):
        if not model_path:
            raise DetectorLoadError("Detector weights path is not set")
        path = Path(model_path)
        if not path.is_file():
            raise DetectorLoadError(f"Detector weights not found: {path.name}")
        if not hasattr(cv2, "FaceDetectorYN"):
            raise DetectorLoadError("This OpenCV build has no FaceDetectorYN (need OpenCV >= 4.5.4)")
        try:
            self._det = cv2.FaceDetectorYN.create(
                str(path), "", (320, 320), float(score_threshold), float(nms_threshold), int(top_k)
            )
        except cv2.error as exc:
            raise DetectorLoadError("OpenCV could not load the detector weights") from exc

    def detect(self, image_bgr: np.ndarray) -> Sequence[FaceDetection]:
        h, w = image_bgr.shape[:2]
        self._det.setInputSize((w, h))
        _, rows = self._det.detect(image_bgr)
        if rows is None:
            return []
        return [
            FaceDetection(box=tuple(r[0:4]), landmarks=np.asarray(r[4:14]).reshape(5, 2), score=float(r[14]))
            for r in rows
        ]


def create_detector(config: Mapping[str, Any], weights_path: str | Path | None = None) -> YuNetDetector:
    """Build the real detector from the merged config's `detection:` section.

    The weights path comes from the env var named in the config (outside Git).
    A checksum is required, mirroring how the embedding model is loaded.
    """
    d = config.get("detection")
    if not isinstance(d, Mapping):
        raise DetectorLoadError("detection section is missing from config")
    path = weights_path or os.environ.get(str(d.get("weights_env_var", "")))
    if not path:
        raise DetectorLoadError(f"{d.get('weights_env_var')} is not set (point it at the detector .onnx file)")
    expected = d.get("weights_sha256")
    if not expected:
        raise DetectorLoadError(
            "detection.weights_sha256 is empty. Run scripts/model_checksum.py on the weights "
            "after the license review and record it."
        )
    p = Path(path)
    if not p.is_file():
        raise DetectorLoadError(f"Detector weights not found: {p.name}")
    if _sha256_file(p).lower() != str(expected).lower():
        raise DetectorLoadError("Detector checksum mismatch; refusing to load")
    return YuNetDetector(
        p,
        score_threshold=float(d["score_threshold"]),
        nms_threshold=float(d["nms_threshold"]),
        top_k=int(d["top_k"]),
    )


# --------------------------------------------------------------------------
# Quality gating
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class QualityPolicy:
    min_face_px: float
    min_detector_score: float
    border_tolerance_px: float
    blur_eval_size: int
    blur_min_laplacian_var: float
    exposure_mean_min: float
    exposure_mean_max: float
    max_clipped_fraction: float
    max_roll_deg: float
    max_yaw_ratio: float
    pitch_ratio_min: float
    pitch_ratio_max: float

    def __post_init__(self) -> None:
        if self.blur_eval_size < 16:
            raise DetectionError("blur_eval_size must be >= 16")
        if not 0 < self.max_clipped_fraction <= 1:
            raise DetectionError("max_clipped_fraction must be in (0, 1]")
        if self.exposure_mean_min >= self.exposure_mean_max:
            raise DetectionError("exposure_mean_min must be < exposure_mean_max")
        if self.pitch_ratio_min >= self.pitch_ratio_max:
            raise DetectionError("pitch_ratio_min must be < pitch_ratio_max")
        for name in ("min_face_px", "min_detector_score", "border_tolerance_px",
                     "blur_min_laplacian_var", "max_roll_deg", "max_yaw_ratio"):
            if getattr(self, name) < 0:
                raise DetectionError(f"{name} must be >= 0")

    @classmethod
    def from_config(cls, section: Mapping[str, Any]) -> "QualityPolicy":
        names = list(cls.__dataclass_fields__)
        missing = [n for n in names if n not in section]
        if missing:
            raise DetectionError(f"quality config is missing: {missing}")
        try:
            values = {n: (int(section[n]) if n == "blur_eval_size" else float(section[n])) for n in names}
        except (TypeError, ValueError) as exc:
            raise DetectionError("quality config values must be numbers") from exc
        return cls(**values)


@dataclass(frozen=True)
class QualityReport:
    passed: bool
    reasons: tuple[str, ...]
    metrics: dict


def assess_quality(image: np.ndarray, face: FaceDetection, policy: QualityPolicy) -> QualityReport:
    """Measure one detected face. Returns every failed check, not just the first."""
    reason = validate_image_array(image)
    if reason:
        return QualityReport(False, (reason,), {})

    h, w = image.shape[:2]
    x, y, bw, bh = face.box
    lm = face.landmarks.astype(np.float64)
    reasons: list[str] = []
    metrics: dict[str, float] = {}

    def fail(code: str) -> None:
        if code not in reasons:
            reasons.append(code)

    metrics["face_size_px"] = float(min(bw, bh))
    metrics["detector_score"] = float(face.score)
    if min(bw, bh) < policy.min_face_px:
        fail("face_too_small")
    if face.score < policy.min_detector_score:
        fail("low_detector_confidence")

    tol = policy.border_tolerance_px
    box_inside = x >= -tol and y >= -tol and x + bw <= w + tol and y + bh <= h + tol
    lm_inside = bool(np.all((lm[:, 0] >= 0) & (lm[:, 0] <= w) & (lm[:, 1] >= 0) & (lm[:, 1] <= h)))
    if not (box_inside and lm_inside):
        fail("face_cut_off")

    # ---- pose proxies from landmarks ----
    left_eye, right_eye, nose, mouth_l, mouth_r = lm
    eye_vec = right_eye - left_eye
    eye_dist = float(np.hypot(eye_vec[0], eye_vec[1]))
    eye_mid = (left_eye + right_eye) / 2.0
    mouth_mid = (mouth_l + mouth_r) / 2.0
    vertical = float(mouth_mid[1] - eye_mid[1])
    if eye_vec[0] <= 0 or eye_dist < 1e-3 or vertical <= 0:
        fail("invalid_landmarks")
        return QualityReport(False, tuple(reasons), metrics)

    roll = math.degrees(math.atan2(eye_vec[1], eye_vec[0]))
    yaw_ratio = float((nose[0] - eye_mid[0]) / eye_dist)
    pitch_ratio = float((nose[1] - eye_mid[1]) / vertical)
    metrics.update(roll_deg=roll, yaw_ratio=yaw_ratio, pitch_ratio=pitch_ratio)
    if abs(roll) > policy.max_roll_deg:
        fail("pose_roll")
    if abs(yaw_ratio) > policy.max_yaw_ratio:
        fail("pose_yaw")
    if not policy.pitch_ratio_min <= pitch_ratio <= policy.pitch_ratio_max:
        fail("pose_pitch")

    # ---- pixel measurements on the face crop ----
    x0, y0 = max(0, int(math.floor(x))), max(0, int(math.floor(y)))
    x1, y1 = min(w, int(math.ceil(x + bw))), min(h, int(math.ceil(y + bh)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        fail("face_too_small")
        return QualityReport(False, tuple(reasons), metrics)

    gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    s = policy.blur_eval_size
    gray = cv2.resize(gray, (s, s), interpolation=cv2.INTER_AREA)  # fixed size => comparable blur score

    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean = float(gray.mean())
    clipped = float(np.mean((gray <= 5) | (gray >= 250)))
    metrics.update(laplacian_var=blur, mean_intensity=mean, clipped_fraction=clipped)
    if blur < policy.blur_min_laplacian_var:
        fail("blurry")
    if mean < policy.exposure_mean_min:
        fail("too_dark")
    if mean > policy.exposure_mean_max:
        fail("too_bright")
    if clipped > policy.max_clipped_fraction:
        fail("exposure_clipped")

    return QualityReport(not reasons, tuple(reasons), metrics)
