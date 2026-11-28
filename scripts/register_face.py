"""Guided new-user face registration CLI (Phase 5A).

Thin CLI over `RegistrationService` supporting:
  - Synthetic mode (no camera, weights, or real data required):
      python scripts/register_face.py --mode synthetic --user-code U008 --consent-ref synthetic-fixture --backend-mode mock
  - Webcam mode (guided OpenCV window; refuses `synthetic-fixture` and any
    unverified consent reference):
      python scripts/register_face.py --mode webcam --user-code U008 --consent-ref <verified-ref> --backend-mode mock

Outputs a sanitized non-biometric JSON receipt. Never writes raw frames,
aligned crops, or unencrypted vectors to disk.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Sequence

import cv2
import numpy as np

from face_recognition.detection import FaceDetection, create_detector
from face_recognition.embeddings import Embedder, Embedding, EmbeddingSpec, FakeEmbedder
from face_recognition.preprocessing import PreprocessingConfig
from face_recognition.registration import (
    SYNTHETIC_CONSENT_REF,
    FileConsentRegistry,
    RegistrationConfig,
    RegistrationError,
    RegistrationService,
)
from face_recognition.template_store import (
    LocalProtectedTemplateStore,
    TemplateStoreError,
    generate_store_key,
    load_key_from_ref,
)
from face_recognition.utils import ConfigError, load_config

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "entry.example.yaml"
_POSE_SEQUENCE = (
    "frontal", "frontal",
    "slight_left", "slight_left",
    "far_left", "far_left",
    "slight_right", "slight_right",
    "far_right", "far_right",
    "up", "up",
    "down", "down",
)


def _synthetic_face_frame(seed: int = 0, size: int = 240) -> np.ndarray:
    """Create a deterministic, sharp, well-exposed synthetic BGR frame (not a real face)."""
    rng = np.random.default_rng(seed)
    base = np.full((size, size, 3), 128, dtype=np.uint8)
    noise = rng.integers(-45, 46, size=(size, size, 3), dtype=np.int16)
    img = np.clip(base.astype(np.int16) + noise, 25, 230).astype(np.uint8)
    # Add crisp geometric texture so Laplacian blur check always passes.
    for k in range(30, size - 30, 14):
        cv2.line(img, (k, 30), (k, size - 30), (60, 180, 120), 1)
        cv2.line(img, (30, k), (size - 30, k), (180, 80, 160), 1)
    return img


def _synthetic_detection_for_pose(pose_bin: str) -> FaceDetection:
    """Build valid 5-point landmarks inside a 240x240 frame for the requested pose bin."""
    left_eye = np.array([92.0, 96.0], dtype=np.float32)
    right_eye = np.array([148.0, 96.0], dtype=np.float32)
    eye_dist = float(right_eye[0] - left_eye[0])  # 56 px
    eye_mid_x = 120.0
    eye_mid_y = 96.0
    mouth_y = 152.0
    vertical = mouth_y - eye_mid_y  # 56 px

    yaw_map = {
        "frontal": 0.0,
        "left": 0.20,
        "right": -0.20,
        "slight_left": 0.18,
        "far_left": 0.32,
        "slight_right": -0.18,
        "far_right": -0.32,
        "up": 0.0,
        "down": 0.0,
    }
    pitch_map = {
        "frontal": 0.54,
        "left": 0.54,
        "right": 0.54,
        "slight_left": 0.54,
        "far_left": 0.54,
        "slight_right": 0.54,
        "far_right": 0.54,
        "up": 0.40,
        "down": 0.64,
    }

    nose_x = eye_mid_x + yaw_map[pose_bin] * eye_dist
    nose_y = eye_mid_y + pitch_map[pose_bin] * vertical
    landmarks = np.array(
        [
            left_eye,
            right_eye,
            [nose_x, nose_y],
            [98.0, mouth_y],
            [142.0, mouth_y],
        ],
        dtype=np.float32,
    )
    return FaceDetection(box=(60.0, 56.0, 120.0, 132.0), landmarks=landmarks, score=0.98)


class _SequencedFakeDetector:
    """Returns one synthetic detection per pose in sequence for synthetic CLI runs."""

    def __init__(self, poses: Sequence[str]):
        self._poses = list(poses)
        self._idx = 0

    def detect(self, image_bgr: np.ndarray) -> Sequence[FaceDetection]:
        pose = self._poses[min(self._idx, len(self._poses) - 1)]
        self._idx += 1
        return (_synthetic_detection_for_pose(pose),)


class _IdentityFakeEmbedder:
    """Produces deterministic, distinct synthetic embeddings for one user across samples."""

    def __init__(self, user_code: str, base: FakeEmbedder):
        self._user_code = user_code
        self._base = base
        self._sample = 0

    @property
    def spec(self) -> EmbeddingSpec:
        return self._base.spec

    def embed(self, aligned_bgr: np.ndarray) -> Embedding:
        self._sample += 1
        return self._base.synthetic_embedding(self._user_code, sample=self._sample, noise=0.25)

    def embed_batch(self, aligned_bgrs: Sequence[np.ndarray]) -> list[Embedding]:
        return [self.embed(img) for img in aligned_bgrs]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Guided new-user face registration CLI (Phase 5A).")
    p.add_argument("--mode", choices=["synthetic", "webcam"], default="synthetic")
    p.add_argument("--user-code", required=True, help="Owner-assigned user code (e.g. U008)")
    p.add_argument("--consent-ref", required=True, help="Opaque consent reference")
    p.add_argument("--operator-ref", default="operator-cli", help="Supervising operator reference")
    p.add_argument("--backend-mode", choices=["mock", "real"], default="mock")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to merged entry YAML")
    p.add_argument(
        "--store-root",
        type=Path,
        default=None,
        help="Optional PRIVATE_TEMPLATE_ROOT override (must be outside Git)",
    )
    p.add_argument("--camera-index", type=int, default=0, help="Webcam index for --mode webcam")
    p.add_argument(
        "--withdraw",
        action="store_true",
        help="Withdraw the specified --user-code instead of registering",
    )
    return p


def _open_store(
    args: argparse.Namespace,
    spec: EmbeddingSpec,
    model_sha256: str,
) -> tuple[LocalProtectedTemplateStore, tempfile.TemporaryDirectory | None]:
    temp_dir: tempfile.TemporaryDirectory | None = None
    root_env = os.environ.get("PRIVATE_TEMPLATE_ROOT", "").strip()
    if args.store_root is not None:
        root = args.store_root
    elif root_env:
        root = Path(root_env)
    elif args.mode == "synthetic":
        temp_dir = tempfile.TemporaryDirectory(prefix="sentry_reg_synth_")
        root = Path(temp_dir.name)
    else:
        raise TemplateStoreError("PRIVATE_TEMPLATE_ROOT must be set outside Git for webcam mode")

    key_ref = os.environ.get("TEMPLATE_STORE_KEY_REF", "").strip()
    if key_ref:
        key = load_key_from_ref(key_ref)
    elif args.mode == "synthetic":
        key = generate_store_key()
    else:
        raise TemplateStoreError("TEMPLATE_STORE_KEY_REF must be set for webcam mode")

    store = LocalProtectedTemplateStore(
        root,
        spec=spec,
        key=key,
        demo_mode=True,
        model_sha256=model_sha256,
    )
    return store, temp_dir


def _run_webcam_capture(
    service: RegistrationService,
    session,
    camera_index: int,
) -> tuple[bool, list[np.ndarray]]:
    """Run an interactive guided OpenCV webcam session. Returns (ok, probe_frames)."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RegistrationError(f"Unable to open webcam index {camera_index}")

    probe_frames: list[np.ndarray] = []
    try:
        while session.accepted_count < service.config.target_samples:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            now = datetime.now(timezone.utc)
            res = service.submit_frame(session, frame, now)
            missing = [
                b for b in service.config.required_pose_bins if b not in session.covered_pose_bins
            ]
            prompt = f"Pose: {missing[0]}" if missing else "Hold steady (extra samples)"
            status_line = f"{session.accepted_count}/{service.config.target_samples} | {prompt}"
            overlay = frame.copy()
            cv2.putText(overlay, status_line, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if not res.accepted and res.reason:
                cv2.putText(overlay, f"Skip: {res.reason}", (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            cv2.imshow("SENTRY Face Registration (ESC to cancel)", overlay)
            if (cv2.waitKey(1) & 0xFF) == 27:
                service.cancel(session)
                return False, []

        # Capture fresh verification probe frames.
        needed_probes = max(service.config.probe_min_frames, 3)
        while len(probe_frames) < needed_probes:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            probe_frames.append(frame)
            overlay = frame.copy()
            cv2.putText(
                overlay,
                f"Verifying probe {len(probe_frames)}/{needed_probes}...",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
            )
            cv2.imshow("SENTRY Face Registration (ESC to cancel)", overlay)
            if (cv2.waitKey(1) & 0xFF) == 27:
                service.cancel(session)
                return False, []
        return True, probe_frames
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.backend_mode != "mock":
        print(
            "Refused: real backend registration contract is not approved or implemented.",
            file=sys.stderr,
        )
        return 2

    if args.mode == "webcam" and args.consent_ref.strip() == SYNTHETIC_CONSENT_REF:
        print("Refused: webcam mode refuses 'synthetic-fixture' consent reference.", file=sys.stderr)
        return 2

    temp_dir: tempfile.TemporaryDirectory | None = None
    try:
        cfg = load_config(args.config)
        preproc = PreprocessingConfig.from_config(cfg)
        reg_cfg = RegistrationConfig.from_config(cfg)
        model_sha = str((cfg.get("model") or {}).get("sha256") or "")

        consent_path = os.environ.get("CONSENT_REGISTRY_PATH", "").strip()
        consent_registry = FileConsentRegistry(consent_path) if consent_path else None

        if args.mode == "synthetic":
            base_embedder = FakeEmbedder(preprocessing_version=preproc.version)
            embedder: Embedder = _IdentityFakeEmbedder(args.user_code, base_embedder)
            synth_poses = [
                p for p in reg_cfg.required_pose_bins for _ in range(reg_cfg.min_samples_per_pose_bin)
            ]
            while len(synth_poses) < reg_cfg.min_samples:
                synth_poses.append("frontal")
            detector = _SequencedFakeDetector(synth_poses + ["frontal", "frontal", "frontal"])
            spec = base_embedder.spec
        else:
            if consent_registry is None or not consent_registry.verify(args.user_code, args.consent_ref):
                raise RegistrationError("Webcam registration requires a verified consent reference in CONSENT_REGISTRY_PATH")
            from face_recognition.arcface_onnx import create_embedder

            detector = create_detector(cfg)
            embedder = create_embedder(cfg)
            spec = embedder.spec

        store, temp_dir = _open_store(args, spec, model_sha)
        start_time = datetime.now(timezone.utc)
        clock_now = [start_time]
        service = RegistrationService(
            detector=detector,
            embedder=embedder,
            preprocessing=preproc,
            template_store=store,
            enrollment_port=store,
            consent_registry=consent_registry,
            config=reg_cfg,
            clock=lambda: clock_now[0],
            mode=args.mode,
            demo_mode=True,
            model_sha256=model_sha,
        )

        if args.withdraw:
            receipt = service.withdraw(args.user_code, approval_ref=args.consent_ref)
            print(json.dumps({"action": "withdraw", "receipt": receipt.to_dict()}, indent=2))
            return 0

        session = service.start_session(args.user_code, args.consent_ref, args.operator_ref)
        if args.mode == "synthetic":
            accepted = 0
            for idx, _pose in enumerate(synth_poses):
                clock_now[0] = start_time + timedelta(seconds=float(idx + 1))
                res = service.submit_frame(session, _synthetic_face_frame(seed=idx + 1), clock_now[0])
                if res.accepted:
                    accepted += 1
            probe_frames = [_synthetic_face_frame(seed=100 + i) for i in range(max(reg_cfg.probe_min_frames, 2))]
        else:
            ok, probe_frames = _run_webcam_capture(service, session, args.camera_index)
            if not ok:
                print(json.dumps({"action": "register", "status": "cancelled", "user_code": args.user_code}, indent=2))
                return 0
            accepted = session.accepted_count

        reg_result = service.finalize(session)
        if reg_result.status != "ready_for_verification":
            print(
                f"Refused: registration finalized with status={reg_result.status} reason={reg_result.reason}",
                file=sys.stderr,
            )
            return 2

        ver_result = service.verify(session, probe_frames)
        if not ver_result.verified:
            print(f"Refused: verification failed ({ver_result.reason})", file=sys.stderr)
            return 2

        receipt = service.activate(session)
        print(
            json.dumps(
                {
                    "action": "register",
                    "mode": args.mode,
                    "backend_mode": args.backend_mode,
                    "samples_accepted": accepted,
                    "outliers_dropped": reg_result.outliers_dropped,
                    "covered_pose_bins": list(reg_result.covered_pose_bins),
                    "verification_similarity": round(ver_result.self_similarity or 0.0, 4),
                    "receipt": receipt.to_dict(),
                    "note": (
                        "synthetic vectors validate code paths only, not recognition accuracy; "
                        "liveness/anti-spoofing is not implemented"
                    ),
                },
                indent=2,
            )
        )
        return 0
    except (ConfigError, RegistrationError, TemplateStoreError, RuntimeError, ValueError) as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 2
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


if __name__ == "__main__":
    sys.exit(main())
