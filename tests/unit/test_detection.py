from phase3_fixtures import cfg, make_face, noise_image, raw_config, template  # noqa: F401  (fixtures)
import cv2
import numpy as np
import pytest

from face_recognition.detection import (
    DetectionError,
    DetectionStatus,
    DetectorLoadError,
    FakeDetector,
    FaceDetection,
    QualityPolicy,
    YuNetDetector,
    assess_quality,
    create_detector,
    detect_faces,
)


@pytest.fixture
def policy(raw_config):
    return QualityPolicy.from_config(raw_config["quality"])


# ---------------- detection status ----------------
def test_no_face(noise_image):
    r = detect_faces(noise_image, FakeDetector([]))
    assert r.status is DetectionStatus.NO_FACE and r.face_count == 0


def test_one_face(noise_image, make_face):
    r = detect_faces(noise_image, FakeDetector([make_face()]))
    assert r.status is DetectionStatus.OK and r.face_count == 1


def test_multiple_faces_never_picks_one(noise_image, make_face):
    big, small = make_face(scale=1.6), make_face(scale=0.8, offset=(10, 10))
    r = detect_faces(noise_image, FakeDetector([small, big]))
    assert r.status is DetectionStatus.MULTIPLE_FACES
    assert r.face_count == 2  # both reported, none chosen


@pytest.mark.parametrize("bad", [None, "x", np.zeros((10, 10), np.uint8), np.zeros((10, 10, 3), np.float32),
                                 np.zeros((0, 0, 3), np.uint8), np.zeros((1, 1, 3), np.uint8)])
def test_invalid_images(bad):
    assert detect_faces(bad, FakeDetector([])).status is DetectionStatus.INVALID_IMAGE


def test_oversized_image_rejected(noise_image):
    r = detect_faces(noise_image, FakeDetector([]), max_pixels=1000)
    assert r.status is DetectionStatus.INVALID_IMAGE and r.reason == "image_too_large"


def test_detector_cv2_error_is_contained(noise_image):
    class Boom:
        def detect(self, image):
            raise cv2.error("boom")

    assert detect_faces(noise_image, Boom()).reason == "detector_error"


def test_face_detection_validates_values():
    with pytest.raises(DetectionError):
        FaceDetection((0, 0, 10, 10), np.zeros((4, 2)), 0.9)
    with pytest.raises(DetectionError):
        FaceDetection((0, 0, 10, 10), np.full((5, 2), np.nan), 0.9)
    with pytest.raises(DetectionError):
        FaceDetection((0, 0, -1, 10), np.zeros((5, 2)), 0.9)


# ---------------- real detector fails explicitly ----------------
def test_yunet_requires_weights(monkeypatch, tmp_path):
    with pytest.raises(DetectorLoadError):
        YuNetDetector(None)
    with pytest.raises(DetectorLoadError):
        YuNetDetector(tmp_path / "missing.onnx")
    junk = tmp_path / "junk.onnx"
    junk.write_bytes(b"not a model")
    with pytest.raises(DetectorLoadError):
        YuNetDetector(junk)


def test_create_detector_requires_env_and_checksum(monkeypatch, raw_config, tmp_path):
    monkeypatch.delenv("DETECTOR_MODEL_PATH", raising=False)
    with pytest.raises(DetectorLoadError, match="not set"):
        create_detector(raw_config)
    f = tmp_path / "w.onnx"
    f.write_bytes(b"x")
    cfg_empty = {"detection": {**raw_config["detection"], "weights_sha256": ""}}
    with pytest.raises(DetectorLoadError, match="sha256"):
        create_detector(cfg_empty, f)  # empty sha256 is refused
    cfg2 = {"detection": {**raw_config["detection"], "weights_sha256": "0" * 64}}
    with pytest.raises(DetectorLoadError, match="checksum"):
        create_detector(cfg2, f)


# ---------------- quality ----------------
def test_good_face_passes(noise_image, make_face, policy):
    r = assess_quality(noise_image, make_face(), policy)
    assert r.passed, r.reasons


def test_tiny_face(noise_image, make_face, policy):
    assert "face_too_small" in assess_quality(noise_image, make_face(scale=0.3), policy).reasons


def test_low_detector_score(noise_image, make_face, policy):
    assert "low_detector_confidence" in assess_quality(noise_image, make_face(score=0.4), policy).reasons


def test_blurry(noise_image, make_face, policy):
    blurred = cv2.GaussianBlur(noise_image, (51, 51), 0)
    assert "blurry" in assess_quality(blurred, make_face(), policy).reasons


def test_too_dark(noise_image, make_face, policy):
    dark = (noise_image * 0.15).astype(np.uint8)
    assert "too_dark" in assess_quality(dark, make_face(), policy).reasons


def test_too_bright_and_clipped(make_face, policy):
    white = np.full((320, 320, 3), 252, np.uint8)
    reasons = assess_quality(white, make_face(), policy).reasons
    assert "too_bright" in reasons and "exposure_clipped" in reasons


def test_face_cut_off(noise_image, make_face, policy):
    assert "face_cut_off" in assess_quality(noise_image, make_face(offset=(-60.0, 60.0)), policy).reasons


def test_pose_yaw(noise_image, make_face, policy):
    f = make_face()
    lm = np.array(f.landmarks)
    lm[2, 0] += 30  # nose far to the side
    turned = FaceDetection(f.box, lm, f.score)
    assert "pose_yaw" in assess_quality(noise_image, turned, policy).reasons


def test_pose_roll(noise_image, make_face, policy):
    f = make_face()
    lm = np.array(f.landmarks, dtype=np.float64)
    c = lm.mean(axis=0)
    a = np.deg2rad(50)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    tilted = FaceDetection(f.box, (lm - c) @ rot.T + c, f.score)
    assert "pose_roll" in assess_quality(noise_image, tilted, policy).reasons


def test_pose_pitch(noise_image, make_face, policy):
    f = make_face()
    lm = np.array(f.landmarks)
    eye_y, mouth_y = lm[:2, 1].mean(), lm[3:, 1].mean()
    lm[2, 1] = eye_y + 0.9 * (mouth_y - eye_y)
    assert "pose_pitch" in assess_quality(noise_image, FaceDetection(f.box, lm, f.score), policy).reasons


def test_invalid_landmarks_flagged(noise_image, make_face, policy):
    f = make_face()
    lm = np.array(f.landmarks)
    lm[[0, 1]] = lm[[1, 0]]  # eyes swapped
    assert "invalid_landmarks" in assess_quality(noise_image, FaceDetection(f.box, lm, f.score), policy).reasons


def test_all_failures_reported_together(make_face, policy):
    dark_tiny = np.full((320, 320, 3), 5, np.uint8)
    reasons = assess_quality(dark_tiny, make_face(scale=0.3), policy).reasons
    assert {"face_too_small", "blurry", "too_dark"} <= set(reasons)


def test_policy_requires_all_keys(raw_config):
    bad = dict(raw_config["quality"])
    bad.pop("min_face_px")
    with pytest.raises(DetectionError):
        QualityPolicy.from_config(bad)
    bad = dict(raw_config["quality"], pitch_ratio_min=0.9)
    with pytest.raises(DetectionError):
        QualityPolicy.from_config(bad)


# ---------------- lower-face covering (masks vs eyeglasses) ----------------
def _make_skin_face_image(make_face, *, mask_bgr=None, glasses=False, beard=False):
    """Synthesize a textured skin-toned face image matching `make_face()` landmarks."""
    rng = np.random.default_rng(77)
    # Warm skin base (BGR ~ (130, 158, 200)) with high-frequency texture so Laplacian blur passes
    img = np.full((320, 320, 3), (130, 158, 200), dtype=np.int16)
    img += rng.integers(-14, 15, size=(320, 320, 3), dtype=np.int16)
    img = np.clip(img, 0, 255).astype(np.uint8)
    face = make_face()
    x, y, bw, bh = face.box
    lm = face.landmarks

    # Subtle realistic eyes & mouth texture
    for pt in (lm[0], lm[1]):
        cv2.circle(img, (int(pt[0]), int(pt[1])), 6, (45, 42, 40), -1)
    cv2.line(img, (int(lm[3][0]), int(lm[3][1])), (int(lm[4][0]), int(lm[4][1])), (95, 100, 165), 3)

    if glasses:
        # Thick black frames strictly around eyes + nose bridge (above nose tip)
        lx, ly = int(lm[0][0]), int(lm[0][1])
        rx, ry = int(lm[1][0]), int(lm[1][1])
        cv2.rectangle(img, (lx - 26, ly - 16), (lx + 24, ly + 18), (18, 18, 18), 4)
        cv2.rectangle(img, (rx - 24, ry - 16), (rx + 26, ry + 18), (18, 18, 18), 4)
        cv2.line(img, (lx + 24, ly - 2), (rx - 24, ry - 2), (18, 18, 18), 4)

    if beard:
        # Chin & jawline beard below the mouth, leaving nose tip and upper cheeks uncovered
        mouth_y = int((lm[3][1] + lm[4][1]) / 2.0)
        cv2.rectangle(img, (int(x + 0.15 * bw), mouth_y + 4), (int(x + 0.85 * bw), int(y + bh)), (32, 30, 28), -1)

    if mask_bgr is not None:
        # Face mask covering nose tip, mouth, and lower cheeks
        nose_y = int(lm[2][1])
        pts = np.array(
            [
                [int(x + 0.12 * bw), nose_y - 10],
                [int(lm[2][0]), nose_y - 18],
                [int(x + 0.88 * bw), nose_y - 10],
                [int(x + 0.90 * bw), int(y + bh)],
                [int(x + 0.10 * bw), int(y + bh)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pts], mask_bgr)
        # Re-add slight fabric texture so blur check doesn't mask the covering check
        noise = rng.integers(-6, 7, size=(320, 320, 3), dtype=np.int16)
        mask_bin = np.zeros((320, 320), dtype=np.uint8)
        cv2.fillPoly(mask_bin, [pts], 255)
        textured = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        img[mask_bin == 255] = textured[mask_bin == 255]

    return img, face


def test_unmasked_and_eyeglasses_pass_face_covering_check(make_face, policy):
    img_plain, face = _make_skin_face_image(make_face)
    rep_plain = assess_quality(img_plain, face, policy)
    assert "face_covered" not in rep_plain.reasons
    assert rep_plain.passed, rep_plain.reasons

    img_glasses, face = _make_skin_face_image(make_face, glasses=True)
    rep_glasses = assess_quality(img_glasses, face, policy)
    assert "face_covered" not in rep_glasses.reasons
    assert rep_glasses.passed, rep_glasses.reasons

    img_beard, face = _make_skin_face_image(make_face, beard=True)
    rep_beard = assess_quality(img_beard, face, policy)
    assert "face_covered" not in rep_beard.reasons


@pytest.mark.parametrize(
    "mask_bgr",
    [
        (215, 165, 95),   # surgical blue mask
        (28, 28, 30),     # black cloth / KN95 mask
        (235, 235, 238),  # white KN95 mask
        (125, 125, 128),  # gray cloth mask
    ],
)
def test_masks_rejected_as_face_covered(make_face, policy, mask_bgr):
    img_masked, face = _make_skin_face_image(make_face, mask_bgr=mask_bgr)
    rep = assess_quality(img_masked, face, policy)
    assert not rep.passed
    assert "face_covered" in rep.reasons


def test_glasses_plus_mask_still_rejected(make_face, policy):
    img_both, face = _make_skin_face_image(make_face, glasses=True, mask_bgr=(215, 165, 95))
    rep = assess_quality(img_both, face, policy)
    assert not rep.passed
    assert "face_covered" in rep.reasons


def test_face_covering_check_can_be_disabled(make_face, raw_config):
    disabled = QualityPolicy.from_config({**raw_config["quality"], "check_face_covering": False})
    img_masked, face = _make_skin_face_image(make_face, mask_bgr=(215, 165, 95))
    rep = assess_quality(img_masked, face, disabled)
    assert "face_covered" not in rep.reasons
