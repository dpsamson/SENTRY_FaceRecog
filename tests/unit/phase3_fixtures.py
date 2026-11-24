"""Fixtures shared by the Phase 3 tests. Synthetic data only: no real faces."""
from pathlib import Path

import numpy as np
import pytest

from face_recognition.detection import FaceDetection
from face_recognition.preprocessing import PreprocessingConfig, load_raw_config

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "preprocessing.yaml"


@pytest.fixture(scope="session")
def raw_config():
    return load_raw_config(CONFIG_PATH)


@pytest.fixture(scope="session")
def cfg(raw_config):
    return PreprocessingConfig.from_config(raw_config)


@pytest.fixture
def template(raw_config):
    return np.array(raw_config["preprocessing"]["landmark_template_112"], dtype=np.float64)


@pytest.fixture
def make_face(template):
    """Build a FaceDetection whose landmarks are the template scaled and moved."""

    def _make(scale=1.6, offset=(70.0, 60.0), score=0.99):
        lm = template * scale + np.array(offset)
        box = (offset[0], offset[1], 112.0 * scale, 112.0 * scale)
        return FaceDetection(box=box, landmarks=lm, score=score)

    return _make


@pytest.fixture
def noise_image():
    """Textured 320x320 BGR image (high sharpness, mid exposure)."""
    rng = np.random.default_rng(1234)
    return rng.integers(60, 200, size=(320, 320, 3), dtype=np.uint8)
