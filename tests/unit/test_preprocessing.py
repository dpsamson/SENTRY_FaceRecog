from phase3_fixtures import cfg, make_face, noise_image, raw_config, template  # noqa: F401  (fixtures)
import copy

import cv2
import numpy as np
import pytest

from face_recognition.detection import FakeDetector
from face_recognition.preprocessing import (
    ImageRejected,
    PreprocessingConfig,
    PreprocessingConfigError,
    ProcessStatus,
    process_file,
    process_image,
    read_image,
)


# ---------------- config ----------------
def test_config_matches_embedder_contract(cfg):
    assert cfg.crop_size == 112 and cfg.mean == 127.5 and cfg.std == 127.5
    assert cfg.template.shape == (5, 2)


def test_config_hash_stable_and_sensitive(raw_config):
    a = PreprocessingConfig.from_config(raw_config)
    b = PreprocessingConfig.from_config(copy.deepcopy(raw_config))
    assert a.config_hash == b.config_hash
    changed = copy.deepcopy(raw_config)
    changed["quality"]["blur_min_laplacian_var"] = 99.0
    assert PreprocessingConfig.from_config(changed).config_hash != a.config_hash


@pytest.mark.parametrize("section", ["preprocessing", "quality", "image_limits"])
def test_missing_section_rejected(raw_config, section):
    bad = copy.deepcopy(raw_config)
    bad.pop(section)
    with pytest.raises(PreprocessingConfigError):
        PreprocessingConfig.from_config(bad)


def test_bad_template_rejected(raw_config):
    bad = copy.deepcopy(raw_config)
    bad["preprocessing"]["landmark_template_112"] = [[1, 2]] * 4
    with pytest.raises(PreprocessingConfigError):
        PreprocessingConfig.from_config(bad)


# ---------------- pipeline ----------------
def test_accepted(cfg, noise_image, make_face):
    r = process_image(noise_image, FakeDetector([make_face()]), cfg)
    assert r.status is ProcessStatus.ACCEPTED and r.reasons == ()
    assert r.aligned.image.shape == (112, 112, 3) and r.aligned.image.dtype == np.uint8
    assert r.preprocessing_version == "arcface-112-1" and r.config_hash == cfg.config_hash


def test_no_face(cfg, noise_image):
    r = process_image(noise_image, FakeDetector([]), cfg)
    assert r.status is ProcessStatus.NO_FACE and r.aligned is None


def test_multiple_faces_produces_no_output(cfg, noise_image, make_face):
    faces = [make_face(scale=1.6), make_face(scale=0.9, offset=(5, 5))]
    r = process_image(noise_image, FakeDetector(faces), cfg)
    assert r.status is ProcessStatus.MULTIPLE_FACES and r.aligned is None and r.face_count == 2


def test_quality_rejection_has_reasons_and_no_output(cfg, noise_image, make_face):
    blurred = cv2.GaussianBlur(noise_image, (51, 51), 0)
    r = process_image(blurred, FakeDetector([make_face()]), cfg)
    assert r.status is ProcessStatus.QUALITY_REJECTED and "blurry" in r.reasons and r.aligned is None


@pytest.mark.parametrize("bad", [None, np.zeros((5, 5), np.uint8), np.zeros((50, 50, 3), np.float64)])
def test_invalid_image(cfg, bad):
    assert process_image(bad, FakeDetector([]), cfg).status is ProcessStatus.INVALID_IMAGE


def test_deterministic(cfg, noise_image, make_face):
    d = FakeDetector([make_face()])
    a, b = process_image(noise_image, d, cfg), process_image(noise_image, d, cfg)
    assert np.array_equal(a.aligned.image, b.aligned.image) and a.config_hash == b.config_hash


# ---------------- safe file reading ----------------
def _write(tmp_path, name, image):
    p = tmp_path / name
    assert cv2.imwrite(str(p), image)
    return p


def test_reads_png_and_jpg(cfg, tmp_path, noise_image):
    assert read_image(_write(tmp_path, "a.png", noise_image), cfg.limits).shape == noise_image.shape
    assert read_image(_write(tmp_path, "a.jpg", noise_image), cfg.limits).shape == noise_image.shape


def test_rejects_bad_files(cfg, tmp_path, noise_image):
    def reason(path):
        with pytest.raises(ImageRejected) as e:
            read_image(path, cfg.limits)
        return e.value.reason

    assert reason(tmp_path / "nope.png") == "file_missing"
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    assert reason(empty) == "empty_file"
    png = _write(tmp_path, "real.png", noise_image)
    fake_jpg = tmp_path / "fake.jpg"
    fake_jpg.write_bytes(png.read_bytes())
    assert reason(fake_jpg) == "extension_mismatch"
    text = tmp_path / "text.png"
    text.write_bytes(b"hello world, not an image at all")
    assert reason(text) == "unsupported_content"
    truncated = tmp_path / "trunc.png"
    truncated.write_bytes(png.read_bytes()[:30])
    assert reason(truncated) in ("undecodable",)
    gif = tmp_path / "x.gif"
    gif.write_bytes(b"GIF89a")
    assert reason(gif) == "extension_not_allowed"


def test_size_limits_checked_before_decode(cfg, tmp_path, noise_image, raw_config):
    p = _write(tmp_path, "big.png", noise_image)
    small = copy.deepcopy(raw_config)
    small["image_limits"]["max_pixels"] = 1000
    with pytest.raises(ImageRejected) as e:
        read_image(p, PreprocessingConfig.from_config(small).limits)
    assert e.value.reason == "image_too_large"
    small = copy.deepcopy(raw_config)
    small["image_limits"]["max_file_bytes"] = 100
    with pytest.raises(ImageRejected) as e:
        read_image(p, PreprocessingConfig.from_config(small).limits)
    assert e.value.reason == "file_too_large"


def test_process_file_never_crashes_on_corrupt(cfg, tmp_path):
    bad = tmp_path / "corrupt.jpg"
    bad.write_bytes(b"\xff\xd8\xff" + b"garbage" * 20)
    r = process_file(bad, FakeDetector([]), cfg)
    assert r.status is ProcessStatus.INVALID_IMAGE and r.reasons


def test_process_file_end_to_end(cfg, tmp_path, noise_image, make_face):
    p = _write(tmp_path, "ok.png", noise_image)
    r = process_file(p, FakeDetector([make_face()]), cfg)
    assert r.status is ProcessStatus.ACCEPTED
