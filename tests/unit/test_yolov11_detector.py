"""Unit tests for YoloV11FaceDetector (5-keypoint and box-only ONNX layouts)."""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from face_recognition.detection import (
    DetectionStatus,
    DetectorLoadError,
    FaceDetection,
    FakeDetector,
    YoloV11FaceDetector,
    create_detector,
    detect_faces,
)


class _FakeOrtSession:
    def __init__(self, output: np.ndarray):
        self._output = output
        self.last_shape = None

    def get_inputs(self):
        return [SimpleNamespace(name="images")]

    def run(self, _out_names, feed):
        arr = feed["images"]
        self.last_shape = arr.shape
        return [self._output]


def _make_20ch_pred(cx, cy, w, h, conf, kps5):
    row = np.zeros(20, dtype=np.float32)
    row[0:5] = [cx, cy, w, h, conf]
    for i, (kx, ky) in enumerate(kps5):
        row[5 + i * 3 : 5 + i * 3 + 3] = [kx, ky, 0.99]
    return row


def test_yolov11_20ch_5keypoint_decode_and_unletterbox():
    # 640x640 input image -> scale = 1.0, pad = (0, 0)
    img = np.full((640, 640, 3), 128, dtype=np.uint8)
    kps = [(250.0, 260.0), (350.0, 260.0), (300.0, 310.0), (260.0, 360.0), (340.0, 360.0)]
    r1 = _make_20ch_pred(300.0, 310.0, 180.0, 200.0, 0.95, kps)
    # Overlapping lower-confidence box -> suppressed by NMS
    r2 = _make_20ch_pred(304.0, 312.0, 180.0, 200.0, 0.60, kps)
    # Low-confidence noise -> filtered out
    r3 = _make_20ch_pred(50.0, 50.0, 40.0, 40.0, 0.10, kps)

    out = np.stack([r1, r2, r3], axis=1)[None, ...]  # (1, 20, 3)
    sess = _FakeOrtSession(out)
    det = YoloV11FaceDetector(session=sess, input_size=640, score_threshold=0.5, nms_threshold=0.45)

    res = detect_faces(img, det)
    assert sess.last_shape == (1, 3, 640, 640)
    assert res.status == DetectionStatus.OK and res.face_count == 1
    face = res.faces[0]
    assert face.box == pytest.approx((210.0, 210.0, 180.0, 200.0), abs=1.0)
    assert face.landmarks[2] == pytest.approx([300.0, 310.0], abs=1.0)


def test_yolov11_15ch_and_multiple_faces():
    img = np.full((640, 640, 3), 128, dtype=np.uint8)
    row1 = np.array([150, 200, 100, 120, 0.92, 130, 180, 170, 180, 150, 200, 135, 225, 165, 225], dtype=np.float32)
    row2 = np.array([450, 200, 100, 120, 0.88, 430, 180, 470, 180, 450, 200, 435, 225, 465, 225], dtype=np.float32)
    out = np.stack([row1, row2], axis=1)[None, ...]  # (1, 15, 2)
    det = YoloV11FaceDetector(session=_FakeOrtSession(out), input_size=640)

    res = detect_faces(img, det)
    assert res.status == DetectionStatus.MULTIPLE_FACES and res.face_count == 2


def test_yolov11_5ch_box_only_with_refiner_and_fallback():
    img = np.full((640, 640, 3), 128, dtype=np.uint8)
    row = np.array([320.0, 320.0, 160.0, 180.0, 0.91], dtype=np.float32)
    out = row[:, None][None, ...]  # (1, 5, 1)

    # Without refiner -> geometric fallback landmarks inside the box
    det_fb = YoloV11FaceDetector(session=_FakeOrtSession(out), input_size=640)
    r_fb = detect_faces(img, det_fb)
    assert r_fb.status == DetectionStatus.OK
    assert r_fb.faces[0].landmarks.shape == (5, 2)

    # With refiner -> uses refined 5-point landmarks mapped back to full image coordinates
    crop_lm = np.array([[40, 50], [90, 50], [65, 80], [45, 110], [85, 110]], dtype=np.float32)
    refiner = FakeDetector([FaceDetection(box=(10, 10, 120, 140), landmarks=crop_lm, score=0.99)])
    det_ref = YoloV11FaceDetector(session=_FakeOrtSession(out), input_size=640, landmark_refiner=refiner)
    r_ref = detect_faces(img, det_ref)
    assert r_ref.status == DetectionStatus.OK
    # Crop origin is x0 = 240 - 0.25*160 = 200, y0 = 230 - 0.25*180 = 185
    assert r_ref.faces[0].landmarks[2] == pytest.approx([200.0 + 65.0, 185.0 + 80.0], abs=1.0)


def test_yolov11_no_face_and_create_detector_checksum(tmp_path):
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    empty = np.zeros((1, 5, 10), dtype=np.float32)
    det = YoloV11FaceDetector(session=_FakeOrtSession(empty), input_size=640)
    assert detect_faces(img, det).status == DetectionStatus.NO_FACE

    fake_onnx = tmp_path / "yolov11n-face.onnx"
    fake_onnx.write_bytes(b"not-valid-onnx")
    sha = hashlib.sha256(b"not-valid-onnx").hexdigest()
    cfg = {
        "detection": {
            "detector": "yolov11",
            "weights_env_var": "DETECTOR_MODEL_PATH",
            "weights_sha256": sha,
            "input_size": 640,
            "score_threshold": 0.5,
            "nms_threshold": 0.45,
            "top_k": 20,
        }
    }
    # Checksum matches, then onnxruntime rejects invalid ONNX cleanly
    with pytest.raises(DetectorLoadError, match="onnxruntime"):
        create_detector(cfg, fake_onnx)
