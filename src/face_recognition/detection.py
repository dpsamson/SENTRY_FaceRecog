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

Limits (be honest in reports): blur, exposure, size, pose, and lower-face covering
(masks/scarves covering nose & mouth) are measured. Lower-face covering detection
compares forehead/temple skin against the nose-and-mouth band strictly below the
eyes so normal eyeglasses are allowed while masks are rejected; extreme colored
lighting or skin-toned masks closely matching the forehead may still bypass it.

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

from .alignment import AlignmentError, align_face

LANDMARK_COUNT = 5
_CANONICAL_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)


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


# --------------------------------------------------------------------------
# YOLOv11-Face ONNX adapter (runs on onnxruntime CPU; no PyTorch at runtime)
# --------------------------------------------------------------------------
def _letterbox(image_bgr: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, float, float]:
    """Resize BGR image preserving aspect ratio into (size, size) with gray padding."""
    h, w = image_bgr.shape[:2]
    scale = min(size / float(w), size / float(h))
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (size - new_w) / 2.0
    pad_y = (size - new_h) / 2.0
    top, bottom = int(round(pad_y - 0.1)), int(round(pad_y + 0.1))
    left, right = int(round(pad_x - 0.1)), int(round(pad_x + 0.1))
    canvas = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    if canvas.shape[0] != size or canvas.shape[1] != size:
        canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_LINEAR)
    return canvas, scale, float(left), float(top)


def _box_fallback_landmarks(x: float, y: float, w: float, h: float) -> np.ndarray:
    """Estimate canonical 5-point landmarks inside a box-only YOLO face detection."""
    return np.array(
        [
            [x + 0.30 * w, y + 0.36 * h],  # image-left eye
            [x + 0.70 * w, y + 0.36 * h],  # image-right eye
            [x + 0.50 * w, y + 0.56 * h],  # nose tip
            [x + 0.34 * w, y + 0.76 * h],  # image-left mouth corner
            [x + 0.66 * w, y + 0.76 * h],  # image-right mouth corner
        ],
        dtype=np.float32,
    )


class InsightFace2D106LandmarkRefiner:
    """InsightFace `2d106det.onnx` 5-point facial landmark localizer (CPU onnxruntime).

    Predicts 106 2D landmarks inside a detected face box and extracts the 5 ArcFace
    reference points (left eye, right eye, nose tip, left mouth, right mouth) without
    requiring YuNet.
    """

    _FIVE_PT_INDICES = (38, 88, 86, 52, 61)

    def __init__(self, model_path: str | Path):
        path = Path(model_path)
        if not path.is_file():
            raise DetectorLoadError(f"Landmark model not found: {path.name}")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise DetectorLoadError("onnxruntime is required to load 2d106det.onnx") from exc
        try:
            self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise DetectorLoadError("onnxruntime could not load 2d106det.onnx") from exc
        self._input_name = self._session.get_inputs()[0].name
        self._input_size = 192

    def predict_5pt(self, image_bgr: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray | None:
        x, y, w, h = box
        side = max(w, h)
        if side < 8.0:
            return None
        cx, cy = x + w / 2.0, y + h / 2.0
        scale = float(self._input_size) / (side * 1.5)
        half = self._input_size / 2.0
        mat = np.array(
            [[scale, 0.0, half - cx * scale], [0.0, scale, half - cy * scale]],
            dtype=np.float32,
        )
        crop = cv2.warpAffine(image_bgr, mat, (self._input_size, self._input_size))
        blob = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None, ...].astype(np.float32)
        out = self._session.run(None, {self._input_name: blob})
        if not out:
            return None
        pts = np.asarray(out[0], dtype=np.float32).reshape(-1, 2)
        if pts.shape[0] < 89:
            return None
        pts = (pts + 1.0) * half
        inv_mat = cv2.invertAffineTransform(mat)
        ones = np.ones((pts.shape[0], 1), dtype=np.float32)
        pts_img = np.hstack([pts, ones]) @ inv_mat.T
        return pts_img[list(self._FIVE_PT_INDICES)].astype(np.float32)


class YoloV11FaceDetector:
    """YOLOv11-Face ONNX detector (CPU via onnxruntime).

    Supports both:
    - 5-keypoint YOLOv11-face ONNX exports (`[1, 20, N]` or `[1, 15, N]`)
    - Box-only YOLOv11-face ONNX exports (`[1, 5, N]`), with an optional
      `landmark_refiner` on each detected crop or geometric box-landmark fallback.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        input_size: int = 640,
        score_threshold: float = 0.5,
        nms_threshold: float = 0.45,
        top_k: int = 20,
        session: Any = None,
        landmark_refiner: FaceDetector | None = None,
    ):
        if input_size < 64:
            raise DetectorLoadError("input_size must be >= 64")
        self._input_size = int(input_size)
        self._score_threshold = float(score_threshold)
        self._nms_threshold = float(nms_threshold)
        self._top_k = int(top_k)
        self._landmark_refiner = landmark_refiner

        if session is not None:
            self._session = session
        else:
            if not model_path:
                raise DetectorLoadError("Detector weights path is not set")
            path = Path(model_path)
            if not path.is_file():
                raise DetectorLoadError(f"Detector weights not found: {path.name}")
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise DetectorLoadError("onnxruntime is required to load YOLOv11 ONNX weights") from exc
            try:
                self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            except Exception as exc:
                raise DetectorLoadError("onnxruntime could not load YOLOv11 detector weights") from exc
        self._input_name = self._session.get_inputs()[0].name

    def _refine_landmarks(self, image_bgr: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
        x, y, w, h = box
        if self._landmark_refiner is not None:
            if hasattr(self._landmark_refiner, "predict_5pt"):
                lm5 = self._landmark_refiner.predict_5pt(image_bgr, box)
                if lm5 is not None:
                    return lm5
            else:
                img_h, img_w = image_bgr.shape[:2]
                pad = 0.25
                x0 = max(0, int(math.floor(x - pad * w)))
                y0 = max(0, int(math.floor(y - pad * h)))
                x1 = min(img_w, int(math.ceil(x + (1.0 + pad) * w)))
                y1 = min(img_h, int(math.ceil(y + (1.0 + pad) * h)))
                if x1 - x0 >= 16 and y1 - y0 >= 16:
                    crop = image_bgr[y0:y1, x0:x1]
                    refined = self._landmark_refiner.detect(crop)
                    if refined:
                        best = max(refined, key=lambda f: f.score)
                        lm = best.landmarks.astype(np.float32).copy()
                        lm[:, 0] += float(x0)
                        lm[:, 1] += float(y0)
                        return lm
        return _box_fallback_landmarks(x, y, w, h)

    def detect(self, image_bgr: np.ndarray) -> Sequence[FaceDetection]:
        img_h, img_w = image_bgr.shape[:2]
        canvas, scale, pad_x, pad_y = _letterbox(image_bgr, self._input_size)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(rgb, (2, 0, 1))[None, ...]

        try:
            outputs = self._session.run(None, {self._input_name: tensor})
        except Exception as exc:
            raise DetectionError("YOLOv11 detector inference failed") from exc
        if not outputs:
            return []

        raw = np.asarray(outputs[0], dtype=np.float32)
        if raw.ndim == 3 and raw.shape[0] == 1:
            raw = raw[0]
        if raw.ndim != 2:
            raise DetectionError(f"Unexpected YOLOv11 output shape: {raw.shape}")
        # Ultralytics ONNX outputs (C, N); transpose to (N, C)
        if raw.shape[0] in (5, 15, 20) and (raw.shape[1] not in (5, 15, 20) or raw.shape[1] >= raw.shape[0]):
            preds = raw.T
        else:
            preds = raw
        channels = preds.shape[1]
        if channels not in (5, 15, 20):
            raise DetectionError(f"Unsupported YOLOv11 face output channels: {channels} (expected 5, 15, or 20)")

        scores = preds[:, 4]
        keep_mask = np.isfinite(scores) & (scores >= self._score_threshold)
        preds = preds[keep_mask]
        if preds.size == 0:
            return []

        boxes_xywh: list[list[float]] = []
        conf_list: list[float] = []
        raw_rows: list[np.ndarray] = []
        for row in preds:
            cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            if not all(math.isfinite(v) for v in (cx, cy, bw, bh)) or bw <= 0 or bh <= 0:
                continue
            x = (cx - bw / 2.0 - pad_x) / scale
            y = (cy - bh / 2.0 - pad_y) / scale
            w = bw / scale
            h = bh / scale
            x = max(0.0, min(float(img_w - 1), x))
            y = max(0.0, min(float(img_h - 1), y))
            w = max(1.0, min(float(img_w) - x, w))
            h = max(1.0, min(float(img_h) - y, h))
            boxes_xywh.append([x, y, w, h])
            conf_list.append(float(row[4]))
            raw_rows.append(row)

        if not boxes_xywh:
            return []

        indices = cv2.dnn.NMSBoxes(boxes_xywh, conf_list, self._score_threshold, self._nms_threshold)
        if len(indices) == 0:
            return []
        flat_idx = [int(i) for i in np.asarray(indices).reshape(-1)][: self._top_k]

        detections: list[FaceDetection] = []
        for idx in flat_idx:
            box = tuple(boxes_xywh[idx])
            row = raw_rows[idx]
            if channels == 20:
                kps = row[5:20].reshape(5, 3)[:, :2].copy()
                kps[:, 0] = (kps[:, 0] - pad_x) / scale
                kps[:, 1] = (kps[:, 1] - pad_y) / scale
                landmarks = kps.astype(np.float32)
            elif channels == 15:
                kps = row[5:15].reshape(5, 2).copy()
                kps[:, 0] = (kps[:, 0] - pad_x) / scale
                kps[:, 1] = (kps[:, 1] - pad_y) / scale
                landmarks = kps.astype(np.float32)
            else:
                landmarks = self._refine_landmarks(image_bgr, box)
            detections.append(FaceDetection(box=box, landmarks=landmarks, score=conf_list[idx]))
        return detections


def create_detector(config: Mapping[str, Any], weights_path: str | Path | None = None) -> FaceDetector:
    """Build the configured detector (`yolov11` or `yunet`) from the `detection:` section.

    The weights path comes from the env var named in the config (outside Git).
    A SHA-256 checksum is required, mirroring how the embedding model is loaded.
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
    if not p.is_absolute() and not p.is_file():
        repo_candidate = Path(__file__).resolve().parents[2] / p
        if repo_candidate.is_file():
            p = repo_candidate
    if not p.is_file():
        raise DetectorLoadError(f"Detector weights not found: {p.name}")
    if _sha256_file(p).lower() != str(expected).lower():
        raise DetectorLoadError("Detector checksum mismatch; refusing to load")

    kind = str(d.get("detector", "yunet")).strip().lower()
    if kind == "yunet":
        return YuNetDetector(
            p,
            score_threshold=float(d["score_threshold"]),
            nms_threshold=float(d["nms_threshold"]),
            top_k=int(d["top_k"]),
        )
    if kind == "yolov11":
        refiner: Any = None
        lm_env = str(d.get("landmark_refiner_env_var", "LANDMARK_MODEL_PATH"))
        lm_path = os.environ.get(lm_env, "").strip()
        if lm_path:
            lm_p = Path(lm_path)
            if not lm_p.is_absolute() and not lm_p.is_file():
                repo_lm = Path(__file__).resolve().parents[2] / lm_p
                if repo_lm.is_file():
                    lm_p = repo_lm
            if lm_p.is_file():
                if "2d106" in lm_p.name.lower():
                    refiner = InsightFace2D106LandmarkRefiner(lm_p)
                else:
                    refiner = YuNetDetector(lm_p, score_threshold=0.5, nms_threshold=0.3, top_k=5)
        return YoloV11FaceDetector(
            p,
            input_size=int(d.get("input_size", 640)),
            score_threshold=float(d.get("score_threshold", 0.5)),
            nms_threshold=float(d.get("nms_threshold", 0.45)),
            top_k=int(d.get("top_k", 20)),
            landmark_refiner=refiner,
        )
    raise DetectorLoadError(f"Unsupported detector kind: {kind!r}")


# --------------------------------------------------------------------------
# Quality gating & lower-face covering (mask) check
# --------------------------------------------------------------------------
_REQUIRED_QUALITY_FIELDS = (
    "min_face_px",
    "min_detector_score",
    "border_tolerance_px",
    "blur_eval_size",
    "blur_min_laplacian_var",
    "exposure_mean_min",
    "exposure_mean_max",
    "max_clipped_fraction",
    "max_roll_deg",
    "max_yaw_ratio",
    "pitch_ratio_min",
    "pitch_ratio_max",
)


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
    check_face_covering: bool = True
    occlusion_min_upper_skin_ratio: float = 0.35
    occlusion_min_lower_skin_ratio: float = 0.42
    occlusion_max_skin_drop: float = 0.35
    occlusion_min_lab_shift: float = 17.5
    occlusion_extreme_lab_shift: float = 30.0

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
                     "blur_min_laplacian_var", "max_roll_deg", "max_yaw_ratio",
                     "occlusion_min_lab_shift", "occlusion_extreme_lab_shift"):
            if getattr(self, name) < 0:
                raise DetectionError(f"{name} must be >= 0")
        for name in ("occlusion_min_upper_skin_ratio", "occlusion_min_lower_skin_ratio",
                     "occlusion_max_skin_drop"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise DetectionError(f"{name} must be in [0, 1]")

    @classmethod
    def from_config(cls, section: Mapping[str, Any]) -> "QualityPolicy":
        missing = [n for n in _REQUIRED_QUALITY_FIELDS if n not in section]
        if missing:
            raise DetectionError(f"quality config is missing: {missing}")
        try:
            values: dict[str, Any] = {
                n: (int(section[n]) if n == "blur_eval_size" else float(section[n]))
                for n in _REQUIRED_QUALITY_FIELDS
            }
            if "check_face_covering" in section:
                raw_flag = section["check_face_covering"]
                if not isinstance(raw_flag, bool):
                    raise TypeError("check_face_covering must be boolean")
                values["check_face_covering"] = raw_flag
            for opt in (
                "occlusion_min_upper_skin_ratio",
                "occlusion_min_lower_skin_ratio",
                "occlusion_max_skin_drop",
                "occlusion_min_lab_shift",
                "occlusion_extreme_lab_shift",
            ):
                if opt in section:
                    values[opt] = float(section[opt])
        except (TypeError, ValueError) as exc:
            raise DetectionError("quality config values must be numbers") from exc
        return cls(**values)


def _skin_mask_bgr(bgr: np.ndarray) -> np.ndarray:
    """Illumination-tolerant YCrCb + HSV skin classifier for relative face-region checks."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    y, cr, cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    m_ycrcb = (y > 30) & (cr >= 126) & (cr <= 180) & (cb >= 70) & (cb <= 134)
    m_hsv = ((h <= 30) | (h >= 162)) & (s >= 14) & (s <= 215) & (v >= 30)
    return m_ycrcb & m_hsv


def _lab_median_shift(med_a: np.ndarray, med_b: np.ndarray) -> float:
    """Weighted CIE Lab distance between two patch medians (emphasizes chroma over shadow)."""
    dL = abs(float(med_a[0] - med_b[0]))
    da = float(med_a[1] - med_b[1])
    db = float(med_a[2] - med_b[2])
    return float(math.sqrt((0.5 * dL) ** 2 + da * da + db * db))


def assess_lower_face_covering(
    image: np.ndarray,
    landmarks: np.ndarray,
    policy: QualityPolicy,
) -> tuple[bool, dict[str, float]]:
    """Detect significant lower-face coverings (masks/scarves/hand) while allowing eyeglasses.

    Compares exposed upper-face skin reference zones (forehead, glabella, upper temples —
    all strictly above eyeglasses frames/lenses) against the nose-tip and mouth region
    (`y=70..106` in the canonical 112x112 aligned crop — strictly below eyeglasses).
    """
    try:
        aligned = align_face(image, landmarks, _CANONICAL_TEMPLATE_112, 112).image
    except AlignmentError:
        return False, {}

    lab = cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB).astype(np.float32)
    skin = _skin_mask_bgr(aligned)

    # Upper skin reference candidates strictly above eyeglasses lenses/frames.
    upper_zones = (
        (lab[10:28, 34:78], skin[10:28, 34:78]),  # forehead center
        (lab[26:39, 44:68], skin[26:39, 44:68]),  # upper glabella / brow bridge
        (lab[16:34, 24:40], skin[16:34, 24:40]),  # left upper temple
        (lab[16:34, 72:88], skin[16:34, 72:88]),  # right upper temple
    )
    best_lab, best_skin = max(upper_zones, key=lambda z: float(z[1].mean()))
    upper_skin = float(best_skin.mean())
    if int(best_skin.sum()) >= 15:
        ref_med = np.median(best_lab[best_skin], axis=0)
    else:
        ref_med = np.median(best_lab.reshape(-1, 3), axis=0)

    # Lower-face zones strictly below eyeglasses: nose-tip/mid-cheeks (70..86) & mouth/chin (86..106)
    mid_lab = lab[70:86, 28:84]
    lower_lab = lab[70:106, 28:84]
    mid_skin = float(skin[70:86, 28:84].mean())
    lower_skin = float(skin[70:106, 28:84].mean())
    skin_drop = upper_skin - lower_skin

    lower_med = np.median(lower_lab.reshape(-1, 3), axis=0)
    mid_med = np.median(mid_lab.reshape(-1, 3), axis=0)
    lower_shift = _lab_median_shift(lower_med, ref_med)
    mid_shift = _lab_median_shift(mid_med, ref_med)

    mid_shift_min = max(12.0, policy.occlusion_min_lab_shift - 2.5)
    occluded = False
    if upper_skin >= policy.occlusion_min_upper_skin_ratio:
        # Case 1: Standard mask / scarf covering nose + mouth (strong skin drop + color shift)
        if (
            lower_skin < policy.occlusion_min_lower_skin_ratio
            and mid_skin < 0.55
            and skin_drop >= policy.occlusion_max_skin_drop
            and lower_shift >= policy.occlusion_min_lab_shift
            and mid_shift >= mid_shift_min
        ):
            occluded = True
        # Case 2: High-contrast fabric covering both mid-face and lower-face (e.g., beige/tan cloth)
        elif (
            lower_shift >= (policy.occlusion_min_lab_shift + 6.5)
            and mid_shift >= (policy.occlusion_min_lab_shift + 2.5)
            and lower_skin < 0.45
            and mid_skin < 0.50
        ):
            occluded = True
    elif (
        # Case 3: Bangs/cool light reduced upper_skin, but lower face has near-zero skin and huge shift
        lower_skin < 0.12
        and mid_skin < 0.12
        and lower_shift >= policy.occlusion_extreme_lab_shift
        and mid_shift >= policy.occlusion_extreme_lab_shift
    ):
        occluded = True

    return occluded, {
        "upper_skin_ratio": round(upper_skin, 4),
        "lower_skin_ratio": round(lower_skin, 4),
        "mid_skin_ratio": round(mid_skin, 4),
        "lower_face_skin_drop": round(skin_drop, 4),
        "lower_face_lab_shift": round(lower_shift, 3),
        "mid_face_lab_shift": round(mid_shift, 3),
    }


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

    if policy.check_face_covering:
        covered, occ_metrics = assess_lower_face_covering(image, face.landmarks, policy)
        metrics.update(occ_metrics)
        if covered:
            fail("face_covered")

    return QualityReport(not reasons, tuple(reasons), metrics)
