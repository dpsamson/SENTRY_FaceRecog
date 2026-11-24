"""Landmark-based face alignment (Phase 3).

Maps a detected face onto the fixed ArcFace reference template so the embedder
always receives the same geometry. Alignment does not identify anyone.

The transform is a closed-form least-squares similarity transform (Umeyama:
rotation + uniform scale + translation, no reflection). It is deterministic, with
no random sampling, so the same input and config always give the same pixels.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


class AlignmentError(ValueError):
    """Raised when landmarks or inputs cannot be aligned safely."""


@dataclass(frozen=True)
class AlignedFace:
    """Aligned crop (crop_size x crop_size x 3, BGR uint8) and the 2x3 matrix used."""

    image: np.ndarray
    matrix: np.ndarray


def validate_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Return a float64 (5, 2) copy, or raise AlignmentError."""
    try:
        lm = np.array(landmarks, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise AlignmentError("landmarks must be numeric") from exc
    if lm.shape != (5, 2):
        raise AlignmentError(f"landmarks must have shape (5, 2), got {lm.shape}")
    if not np.all(np.isfinite(lm)):
        raise AlignmentError("landmarks contain NaN or Inf")
    left_eye, right_eye, nose, mouth_l, mouth_r = lm
    if right_eye[0] - left_eye[0] <= 1e-3:
        raise AlignmentError("eyes are not ordered left-to-right (flipped or degenerate landmarks)")
    eye_mid = (left_eye + right_eye) / 2.0
    mouth_mid = (mouth_l + mouth_r) / 2.0
    if mouth_mid[1] <= eye_mid[1]:
        raise AlignmentError("mouth is not below the eyes (upside-down or degenerate landmarks)")
    return lm


def estimate_similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """2x3 matrix M such that M @ [src, 1] best matches dst (Umeyama, with scale)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 2:
        raise AlignmentError("src and dst must be matching (n, 2) arrays with n >= 2")
    n = src.shape[0]
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    sc, dc = src - mu_s, dst - mu_d
    var_s = float((sc ** 2).sum() / n)
    if var_s < 1e-12:
        raise AlignmentError("landmarks are degenerate (all points coincide)")
    cov = dc.T @ sc / n
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1.0  # forbid reflection
    rot = u @ np.diag(d) @ vt
    scale = float((s * d).sum() / var_s)
    if not np.isfinite(scale) or scale <= 0:
        raise AlignmentError("could not estimate a valid scale")
    trans = mu_d - scale * rot @ mu_s
    return np.hstack([scale * rot, trans[:, None]])


def align_face(image_bgr: np.ndarray, landmarks: np.ndarray, template: np.ndarray, crop_size: int) -> AlignedFace:
    """Warp `image_bgr` so its landmarks land on `template` inside a square crop."""
    if not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3 or image_bgr.shape[2] != 3 \
            or image_bgr.dtype != np.uint8 or image_bgr.shape[0] < 2 or image_bgr.shape[1] < 2:
        raise AlignmentError("image must be a non-empty BGR uint8 array")
    if not isinstance(crop_size, int) or crop_size <= 0:
        raise AlignmentError("crop_size must be a positive integer")
    tpl = np.asarray(template, dtype=np.float64)
    if tpl.shape != (5, 2) or not np.all(np.isfinite(tpl)):
        raise AlignmentError("template must be a finite (5, 2) array")
    lm = validate_landmarks(landmarks)
    matrix = estimate_similarity_transform(lm, tpl)
    out = cv2.warpAffine(
        image_bgr, matrix, (crop_size, crop_size),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )
    out = np.ascontiguousarray(out, dtype=np.uint8)
    out.setflags(write=False)
    matrix.setflags(write=False)
    return AlignedFace(image=out, matrix=matrix)
