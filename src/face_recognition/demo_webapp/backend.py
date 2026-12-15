"""Local HTTP server and hybrid synthetic/webcam runtime for the SENTRY demo webapp.

Keeps all runtime artifacts (AES-256-GCM encrypted templates, local consent
registry, and mock-backend display-name lookup) strictly OUTSIDE the Git repo.
Raw `face_observation` wire JSON remains strictly UUID-only per `agreement.md`.
"""
from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Mapping
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from ..alignment import AlignmentError, align_face
from ..capture import CameraDisconnectedError, CaptureError
from ..detection import DetectionStatus, FaceDetection, assess_quality, create_detector, detect_faces
from ..embeddings import Embedding, EmbeddingError, FakeEmbedder
from ..events import build_face_event
from ..hikvision import HikvisionConfig, create_hikvision_source
from ..matching import FaceMatcher, RecognitionPolicy
from ..preprocessing import PreprocessingConfig
from ..registration import (
    SYNTHETIC_CONSENT_REF,
    FileConsentRegistry,
    RegistrationConfig,
    RegistrationError,
    RegistrationService,
)
from ..synthetic import correlation_uuid, event_uuid, template_uuid, user_uuid
from ..template_store import (
    LocalProtectedTemplateStore,
    TemplateStoreError,
    generate_store_key,
    load_key_from_ref,
)
from ..utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "entry.example.yaml"
STATIC_HTML = Path(__file__).resolve().parent / "index.html"
_ALL_POSES = ("frontal", "slight_left", "far_left", "slight_right", "far_right", "up", "down")


def default_runtime_dir() -> Path:
    """Return a private runtime directory outside the Git repository."""
    env_root = os.environ.get("PRIVATE_TEMPLATE_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        return (Path(local_app) / "SENTRY_Face_Demo").resolve()
    return (Path.home() / ".sentry_face_demo").resolve()


def load_dotenv_if_present(env_path: Path | None = None) -> None:
    """Load key=value pairs from local .env into os.environ without overwriting existing vars."""
    path = env_path or (REPO_ROOT / ".env")
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v and not os.environ.get(k):
            os.environ[k] = v


def _decode_base64_image(data_url: str) -> np.ndarray:
    raw_b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        buf = base64.b64decode(raw_b64)
    except Exception as exc:
        raise ValueError("Invalid base64 image payload") from exc
    arr = np.frombuffer(buf, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Unable to decode image bytes")
    return img


def _synthetic_frame(seed: int = 1, size: int = 240) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((size, size, 3), 128, dtype=np.uint8)
    noise = rng.integers(-45, 46, size=(size, size, 3), dtype=np.int16)
    img = np.clip(base.astype(np.int16) + noise, 25, 230).astype(np.uint8)
    for k in range(30, size - 30, 14):
        cv2.line(img, (k, 30), (k, size - 30), (60, 180, 120), 1)
        cv2.line(img, (30, k), (size - 30, k), (180, 80, 160), 1)
    return img


def _synthetic_det_for_pose(pose_bin: str) -> FaceDetection:
    left_eye = np.array([92.0, 96.0], dtype=np.float32)
    right_eye = np.array([148.0, 96.0], dtype=np.float32)
    yaw = {
        "frontal": 0.0,
        "left": 0.20,
        "right": -0.20,
        "slight_left": 0.18,
        "far_left": 0.32,
        "slight_right": -0.18,
        "far_right": -0.32,
        "up": 0.0,
        "down": 0.0,
    }.get(pose_bin, 0.0)
    pitch = {
        "frontal": 0.54,
        "left": 0.54,
        "right": 0.54,
        "slight_left": 0.54,
        "far_left": 0.54,
        "slight_right": 0.54,
        "far_right": 0.54,
        "up": 0.40,
        "down": 0.64,
    }.get(pose_bin, 0.54)
    lm = np.array(
        [
            left_eye,
            right_eye,
            [120.0 + yaw * 56.0, 96.0 + pitch * 56.0],
            [98.0, 152.0],
            [142.0, 152.0],
        ],
        dtype=np.float32,
    )
    return FaceDetection(box=(60.0, 56.0, 120.0, 132.0), landmarks=lm, score=0.98)


class _SingleShotDetector:
    def __init__(self, faces: tuple[FaceDetection, ...]):
        self._faces = faces

    def detect(self, image_bgr: np.ndarray):
        return self._faces


class _ClosestFaceDetector:
    """Wraps a FaceDetector to return only the closest (largest box area) face."""

    def __init__(self, inner: FaceDetector):
        self._inner = inner

    def detect(self, image_bgr: np.ndarray):
        faces = list(self._inner.detect(image_bgr))
        if len(faces) <= 1:
            return faces
        largest = max(faces, key=lambda f: float(f.box[2]) * float(f.box[3]))
        return [largest]


class _SingleShotEmbedder:
    def __init__(self, base: FakeEmbedder, user_code: str, sample: int, noise: float = 0.22):
        self._base = base
        self._user_code = user_code
        self._sample = sample
        self._noise = noise

    @property
    def spec(self):
        return self._base.spec

    def embed(self, aligned_bgr: np.ndarray) -> Embedding:
        self._sample += 1
        return self._base.synthetic_embedding(self._user_code, sample=self._sample, noise=self._noise)

    def embed_batch(self, aligned_bgrs):
        return [self.embed(x) for x in aligned_bgrs]


class DemoRuntime:
    """Thread-safe hybrid runtime backing the single-page web mockup."""

    def __init__(
        self,
        *,
        runtime_dir: str | Path | None = None,
        config_path: str | Path = DEFAULT_CONFIG,
        ip_camera_source: Any | None = None,
    ):
        self._lock = threading.RLock()
        self._root = Path(runtime_dir).resolve() if runtime_dir else default_runtime_dir()
        self._root.mkdir(parents=True, exist_ok=True)

        self._config = load_config(config_path)
        self._preproc = PreprocessingConfig.from_config(self._config)
        self._policy = RecognitionPolicy.from_config(self._config)
        self._reg_cfg = RegistrationConfig.from_config(self._config)
        self._producer_id = str(self._config.get("device_id") or "face-entry-01")
        self._model_sha = str((self._config.get("model") or {}).get("sha256") or "")

        # Resolve or create local 256-bit AES-GCM key outside Git
        self._key = self._load_or_create_key()
        self._directory_path = self._root / "mock_directory.json"
        self._consent_path = self._root / "demo_consent.json"
        self._directory: dict[str, str] = self._load_directory()
        self._ensure_consent_file()

        # Synthetic engine (always ready, zero weights needed)
        self._synth_embedder = FakeEmbedder(preprocessing_version=self._preproc.version)
        self._synth_store = LocalProtectedTemplateStore(
            self._root / "synthetic_store",
            spec=self._synth_embedder.spec,
            key=self._key,
            demo_mode=True,
            model_sha256="synthetic",
        )
        self._synth_matcher = FaceMatcher(self._synth_store, self._policy, spec=self._synth_embedder.spec)

        # Live webcam engine (loaded lazily if ONNX weights are configured)
        self._live_detector = None
        self._live_embedder = None
        self._live_store: LocalProtectedTemplateStore | None = None
        self._live_matcher: FaceMatcher | None = None
        self._webcam_ready = False
        self._webcam_reason = ""
        self._init_live_engine()

        # Hikvision IP camera (RTSP or ISAPI, initialized lazily on first frame/stream)
        self._hik_cfg = HikvisionConfig.from_env()
        self._ip_cam_source = ip_camera_source
        self._ip_cam_lock = threading.Lock()
        self._ip_cam_error = ""

        # Active registration sessions: session_id -> dict
        self._sessions: dict[str, dict[str, Any]] = {}
        self._task_seq = 0
        self._sample_seq = 0
        self._saved_embeddings_count = 0

    def _load_or_create_key(self) -> bytes:
        ref = os.environ.get("TEMPLATE_STORE_KEY_REF", "").strip()
        if ref:
            return load_key_from_ref(ref)
        key_file = self._root / "store.key"
        if key_file.is_file():
            return load_key_from_ref(f"file:{key_file}")
        raw = generate_store_key()
        key_file.write_text(raw.hex(), encoding="utf-8")
        return raw

    def _load_directory(self) -> dict[str, str]:
        if not self._directory_path.is_file():
            return {}
        try:
            data = json.loads(self._directory_path.read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_directory(self) -> None:
        self._directory_path.write_text(json.dumps(self._directory, indent=2, sort_keys=True), encoding="utf-8")

    def _ensure_consent_file(self) -> None:
        if not self._consent_path.is_file():
            self._consent_path.write_text(json.dumps({"records": []}, indent=2), encoding="utf-8")

    def _init_live_engine(self) -> None:
        try:
            from ..arcface_onnx import create_embedder

            det = create_detector(self._config)
            emb = create_embedder(self._config)
            store = LocalProtectedTemplateStore(
                self._root / "live_store",
                spec=emb.spec,
                key=self._key,
                demo_mode=True,
                model_sha256=self._model_sha,
            )
            self._live_detector = det
            self._live_embedder = emb
            self._live_store = store
            self._live_matcher = FaceMatcher(store, self._policy, spec=emb.spec)
            self._webcam_ready = True
            self._webcam_reason = "YOLOv11-face + ArcFace ONNX loaded"
        except Exception as exc:
            self._webcam_ready = False
            self._webcam_reason = str(exc)

    def _ensure_ip_camera(self) -> Any:
        with self._ip_cam_lock:
            if self._ip_cam_source is not None:
                return self._ip_cam_source
            if not self._hik_cfg.is_configured:
                raise CaptureError(
                    "Hikvision IP camera is not configured (set HIKVISION_HOST, HIKVISION_USER, HIKVISION_PASS in .env)"
                )
            self._ip_cam_source = create_hikvision_source(self._hik_cfg)
            self._ip_cam_error = ""
            return self._ip_cam_source

    def grab_ip_camera_frame(self) -> np.ndarray:
        """Read the latest BGR frame from the configured Hikvision IP camera."""
        src = self._ensure_ip_camera()
        try:
            captured = src.read_frame()
        except CameraDisconnectedError as exc:
            self._ip_cam_error = str(exc)
            raise
        if captured is None:
            raise CameraDisconnectedError("No frame available from Hikvision IP camera yet")
        self._ip_cam_error = ""
        return captured.image_bgr

    def grab_ip_camera_jpeg(self, quality: int = 80) -> bytes:
        frame = self.grab_ip_camera_frame()
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            raise CaptureError("Failed to encode IP camera frame to JPEG")
        return bytes(buf)

    def _store_for(self, mode: str) -> LocalProtectedTemplateStore:
        if mode == "synthetic":
            return self._synth_store
        if mode in ("webcam", "ip_camera"):
            if not self._webcam_ready or self._live_store is None:
                raise RuntimeError(f"Live ONNX weights not ready: {self._webcam_reason}")
            return self._live_store
        raise ValueError(f"Unknown mode: {mode!r}")

    def _consent_registry(self) -> FileConsentRegistry:
        env_path = os.environ.get("CONSENT_REGISTRY_PATH", "").strip()
        if env_path and Path(env_path).is_file():
            return FileConsentRegistry(env_path)
        return FileConsentRegistry(self._consent_path)

    # ------------------------------------------------------------ API methods
    def status(self) -> dict[str, Any]:
        with self._lock:
            ip_configured = self._hik_cfg.is_configured or (self._ip_cam_source is not None)
            ip_ready = ip_configured and self._webcam_ready
            ip_status = (
                f"Hikvision {self._hik_cfg.transport.upper()} ({self._hik_cfg.redacted_url})"
                if ip_configured
                else "Set HIKVISION_HOST, HIKVISION_USER, HIKVISION_PASS in .env"
            )
            if self._ip_cam_error:
                ip_status = self._ip_cam_error
            return {
                "synthetic_ready": True,
                "default_mode": os.environ.get("DEMO_DEFAULT_MODE", "ip_camera").strip().lower() or "ip_camera",
                "webcam_ready": self._webcam_ready,
                "webcam_status": self._webcam_reason,
                "ip_camera_configured": ip_configured,
                "ip_camera_ready": ip_ready,
                "ip_camera_transport": self._hik_cfg.transport,
                "ip_camera_url": self._hik_cfg.redacted_url,
                "ip_camera_status": ip_status,
                "producer_id": self._producer_id,
                "policy": {
                    "threshold_config_version": self._policy.threshold_config_version,
                    "accept_threshold": self._policy.accept_threshold,
                    "reject_threshold": self._policy.reject_threshold,
                    "runner_up_margin": self._policy.runner_up_margin,
                    "thresholds_calibrated": self._policy.thresholds_calibrated,
                },
                "registration": {
                    "min_samples": self._reg_cfg.min_samples,
                    "target_samples": self._reg_cfg.target_samples,
                    "max_samples": self._reg_cfg.max_samples,
                    "min_per_pose": self._reg_cfg.min_samples_per_pose_bin,
                    "required_pose_bins": list(self._reg_cfg.required_pose_bins),
                    "probe_min_frames": self._reg_cfg.probe_min_frames,
                },
                "counts": {
                    "synthetic_active": len(self._synth_store.active_templates()),
                    "webcam_active": len(self._live_store.active_templates()) if self._live_store else 0,
                    "saved_heavy_embeddings": self._saved_embeddings_count,
                },
            }

    def gallery(self, mode: str = "synthetic") -> dict[str, Any]:
        with self._lock:
            if mode in ("webcam", "ip_camera") and self._live_store is None:
                return {"mode": mode, "users": [], "revoked": []}
            store = self._store_for(mode)
            active_codes = {r.user_code for r in store.active_templates()}
            entries = store.metadata_entries()
            latest_by_code: dict[str, dict[str, Any]] = {}
            for e in entries:
                code = e["user_code"]
                if code not in latest_by_code or int(e["template_version"]) > int(latest_by_code[code]["template_version"]):
                    latest_by_code[code] = e

            users = []
            for code in sorted(latest_by_code):
                e = latest_by_code[code]
                users.append({
                    "user_code": code,
                    "display_name": self._directory.get(code, code),
                    "template_version": e["template_version"],
                    "status": e["status"],
                    "active": code in active_codes,
                    "sample_count": e["sample_count"],
                    "created_at": e["created_at"],
                    "revoked_at": e.get("revoked_at"),
                })
            return {"mode": mode, "users": users}

    def grant_demo_consent(self, user_code: str, consent_ref: str) -> dict[str, Any]:
        with self._lock:
            if not consent_ref or consent_ref.strip() == SYNTHETIC_CONSENT_REF:
                raise RegistrationError("Provide a non-synthetic consent_ref (e.g. consent-u008-2026)")
            data = json.loads(self._consent_path.read_text(encoding="utf-8"))
            records = data.setdefault("records", [])
            records = [
                r for r in records
                if not (r.get("user_code") == user_code and r.get("consent_ref") == consent_ref.strip())
            ]
            records.append({
                "user_code": user_code,
                "consent_ref": consent_ref.strip(),
                "purpose": "registration",
                "status": "active",
            })
            data["records"] = records
            self._consent_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            return {"ok": True, "user_code": user_code, "consent_ref": consent_ref.strip()}

    def seed_synthetic_cohort(self) -> dict[str, Any]:
        """Seed U001, U002, and U007 in synthetic mode for quick demo testing."""
        with self._lock:
            seeded = []
            demo_names = {
                "U001": "Demo User 1 (Car V001)",
                "U002": "Demo User 2 (Car V002)",
                "U007": "Demo User 7 (Cars V007 & V008)",
            }
            now = datetime.now(timezone.utc)
            for code, name in demo_names.items():
                if self._synth_store.is_revoked(code) or self._synth_store.active_for_user(code) is not None:
                    continue
                n = int(code[1:])
                emb = self._synth_embedder.synthetic_embedding(code, sample=0)
                self._synth_store.save_template(
                    registration_id=f"seed-{code.lower()}",
                    user_code=code,
                    vector=emb.vector,
                    spec=emb.spec,
                    sample_count=8,
                    consent_ref=SYNTHETIC_CONSENT_REF,
                    created_at=now,
                    user_id=user_uuid(n),
                    face_template_id=template_uuid(n),
                )
                self._directory[code] = name
                seeded.append(code)
            self._save_directory()
            return {"seeded": seeded, "active_count": len(self._synth_store.active_templates())}

    # ----------------------------------------------------------- registration
    def start_registration(
        self,
        *,
        mode: str,
        user_code: str,
        display_name: str,
        consent_ref: str,
        operator_ref: str = "demo-operator",
    ) -> dict[str, Any]:
        with self._lock:
            store = self._store_for(mode)
            now = datetime.now(timezone.utc)
            clock_box = [now]

            if mode == "synthetic":
                detector = _SingleShotDetector((_synthetic_det_for_pose("frontal"),))
                embedder = _SingleShotEmbedder(self._synth_embedder, user_code, sample=10)
                svc = RegistrationService(
                    detector=detector,
                    embedder=embedder,
                    preprocessing=self._preproc,
                    template_store=store,
                    consent_registry=self._consent_registry(),
                    config=self._reg_cfg,
                    clock=lambda: clock_box[0],
                    mode="synthetic",
                    demo_mode=True,
                    model_sha256="synthetic",
                )
            else:
                svc = RegistrationService(
                    detector=_ClosestFaceDetector(self._live_detector),
                    embedder=self._live_embedder,
                    preprocessing=self._preproc,
                    template_store=store,
                    consent_registry=self._consent_registry(),
                    config=self._reg_cfg,
                    clock=lambda: clock_box[0],
                    mode="webcam",
                    demo_mode=True,
                    model_sha256=self._model_sha,
                )

            session = svc.start_session(user_code, consent_ref, operator_ref)
            self._sessions[session.registration_id] = {
                "mode": mode,
                "service": svc,
                "session": session,
                "display_name": (display_name or user_code).strip(),
                "clock_box": clock_box,
                "step": 0,
            }
            return {
                "registration_id": session.registration_id,
                "user_code": session.user_code,
                "display_name": (display_name or user_code).strip(),
                "state": session.state,
                "target_samples": self._reg_cfg.target_samples,
                "min_samples": self._reg_cfg.min_samples,
                "max_samples": self._reg_cfg.max_samples,
                "min_per_pose": self._reg_cfg.min_samples_per_pose_bin,
                "max_per_pose": self._reg_cfg.max_samples_per_pose_bin,
                "required_pose_bins": list(self._reg_cfg.required_pose_bins),
                "pose_bin_counts": session.pose_bin_counts,
            }

    def submit_registration_frame(
        self,
        *,
        registration_id: str,
        image_data_url: str | None = None,
        synthetic_pose: str = "frontal",
        inject_bystander: bool = False,
        expected_pose_bin: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            entry = self._sessions.get(registration_id)
            if entry is None:
                raise RegistrationError("Unknown or closed registration_id")
            mode = entry["mode"]
            svc: RegistrationService = entry["service"]
            session = entry["session"]
            entry["step"] += 1
            now = datetime.now(timezone.utc)
            if mode == "synthetic":
                # Advance synthetic clock by 1s per click so spacing check behaves naturally
                entry["clock_box"][0] = entry["clock_box"][0] + timedelta(seconds=1.0)
                ts = entry["clock_box"][0]
                pose = synthetic_pose if synthetic_pose in _ALL_POSES else "frontal"
                svc._detector = _SingleShotDetector((_synthetic_det_for_pose(pose),))
                bystander_code = "U099" if inject_bystander else session.user_code
                self._sample_seq += 1
                svc._embedder = _SingleShotEmbedder(
                    self._synth_embedder, bystander_code, sample=100 + self._sample_seq, noise=0.24
                )
                frame = _synthetic_frame(seed=self._sample_seq)
                face_box = [60, 56, 120, 132]
            else:
                if mode == "ip_camera":
                    frame = self.grab_ip_camera_frame()
                else:
                    if not image_data_url:
                        raise RegistrationError("image_data_url is required in webcam mode")
                    frame = _decode_base64_image(image_data_url)
                ts = now
                entry["clock_box"][0] = ts
                frame_size = [int(frame.shape[1]), int(frame.shape[0])]
                det = detect_faces(frame, self._live_detector, max_pixels=self._preproc.limits.max_pixels)
                other_face_boxes: list[list[float]] = []
                closest_face_selected = False
                face_box = None
                live_pose = None
                lighting = None
                face_covered = False
                if det.faces:
                    faces_sorted = sorted(
                        det.faces, key=lambda f: float(f.box[2]) * float(f.box[3]), reverse=True
                    )
                    primary_face = faces_sorted[0]
                    face_box = [round(v, 1) for v in primary_face.box]
                    other_face_boxes = [[round(v, 1) for v in f.box] for f in faces_sorted[1:]]
                    closest_face_selected = len(faces_sorted) > 1
                    q_tmp = assess_quality(frame, primary_face, self._preproc.quality)
                    face_covered = "face_covered" in q_tmp.reasons
                    if "yaw_ratio" in q_tmp.metrics and "pitch_ratio" in q_tmp.metrics:
                        live_pose = {
                            "yaw": round(float(q_tmp.metrics["yaw_ratio"]), 3),
                            "pitch": round(float(q_tmp.metrics["pitch_ratio"]), 3),
                        }
                    if "mean_intensity" in q_tmp.metrics:
                        mean_i = round(float(q_tmp.metrics["mean_intensity"]), 1)
                        clipped = round(float(q_tmp.metrics.get("clipped_fraction", 0.0)), 3)
                        if mean_i < self._preproc.quality.exposure_mean_min:
                            lighting = {
                                "status": "too_dark",
                                "mean_intensity": mean_i,
                                "clipped_fraction": clipped,
                                "message": f"Too dark ({mean_i:.0f}/255) — move to a brighter, evenly lit area.",
                            }
                        elif mean_i < 85.0:
                            lighting = {
                                "status": "low_light",
                                "mean_intensity": mean_i,
                                "clipped_fraction": clipped,
                                "message": f"Low light detected ({mean_i:.0f}/255) — brighter, even lighting is recommended for reliable recognition.",
                            }
                        elif mean_i > self._preproc.quality.exposure_mean_max or clipped > self._preproc.quality.max_clipped_fraction:
                            lighting = {
                                "status": "too_bright",
                                "mean_intensity": mean_i,
                                "clipped_fraction": clipped,
                                "message": f"Glare / overexposed ({mean_i:.0f}/255) — reduce direct light on your face.",
                            }
                        else:
                            lighting = {
                                "status": "good",
                                "mean_intensity": mean_i,
                                "clipped_fraction": clipped,
                                "message": f"Lighting: Good ({mean_i:.0f}/255)",
                            }

            res = svc.submit_frame(
                session,
                frame,
                ts,
                expected_pose_bin=expected_pose_bin if mode in ("webcam", "ip_camera") else None,
            )
            counts = session.pose_bin_counts
            min_per_pose = self._reg_cfg.min_samples_per_pose_bin
            covered = [b for b in self._reg_cfg.required_pose_bins if counts.get(b, 0) >= min_per_pose]
            missing = [b for b in self._reg_cfg.required_pose_bins if counts.get(b, 0) < min_per_pose]
            return {
                "accepted": res.accepted,
                "reason": res.reason,
                "pose_bin": res.pose_bin,
                "accepted_count": res.accepted_count,
                "target_count": res.target_count,
                "max_samples": self._reg_cfg.max_samples,
                "min_per_pose": min_per_pose,
                "covered_pose_bins": covered,
                "missing_pose_bins": missing,
                "pose_bin_counts": counts,
                "max_per_pose": self._reg_cfg.max_samples_per_pose_bin,
                "face_box": face_box,
                "frame_size": frame_size if mode in ("webcam", "ip_camera") else [240, 240],
                "other_face_boxes": other_face_boxes if mode in ("webcam", "ip_camera") else [],
                "closest_face_selected": closest_face_selected if mode in ("webcam", "ip_camera") else False,
                "live_pose": live_pose if mode in ("webcam", "ip_camera") else None,
                "lighting": lighting if mode in ("webcam", "ip_camera") else None,
                "face_covered": face_covered if mode in ("webcam", "ip_camera") else False,
            }

    def finalize_registration(self, *, registration_id: str) -> dict[str, Any]:
        with self._lock:
            entry = self._sessions.get(registration_id)
            if entry is None:
                raise RegistrationError("Unknown or closed registration_id")
            svc: RegistrationService = entry["service"]
            session = entry["session"]
            if entry["mode"] in ("webcam", "ip_camera"):
                entry["clock_box"][0] = datetime.now(timezone.utc)
            res = svc.finalize(session)
            return {
                "registration_id": res.registration_id,
                "user_code": res.user_code,
                "status": res.status,
                "reason": res.reason,
                "samples_kept": res.samples_kept,
                "outliers_dropped": res.outliers_dropped,
                "covered_pose_bins": list(res.covered_pose_bins),
                "duplicate_candidate_code": res.duplicate_candidate_code,
                "duplicate_similarity": round(res.duplicate_similarity, 4) if res.duplicate_similarity is not None else None,
            }

    def verify_and_activate(
        self,
        *,
        registration_id: str,
        probe_data_urls: list[str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            entry = self._sessions.get(registration_id)
            if entry is None:
                raise RegistrationError("Unknown or closed registration_id")
            mode = entry["mode"]
            svc: RegistrationService = entry["service"]
            session = entry["session"]

            if mode == "synthetic":
                svc._detector = _SingleShotDetector((_synthetic_det_for_pose("frontal"),))
                self._sample_seq += 10
                svc._embedder = _SingleShotEmbedder(
                    self._synth_embedder, session.user_code, sample=500 + self._sample_seq, noise=0.18
                )
                probe_frames = [_synthetic_frame(seed=900 + i) for i in range(max(self._reg_cfg.probe_min_frames, 2))]
            elif mode == "ip_camera":
                needed = max(self._reg_cfg.probe_min_frames, 2)
                probe_frames = [self.grab_ip_camera_frame() for _ in range(needed)]
                entry["clock_box"][0] = datetime.now(timezone.utc)
            else:
                if not probe_data_urls:
                    raise RegistrationError("probe_data_urls required in webcam mode")
                probe_frames = [_decode_base64_image(u) for u in probe_data_urls]
                entry["clock_box"][0] = datetime.now(timezone.utc)

            ver = svc.verify(session, probe_frames)
            if not ver.verified:
                return {
                    "verified": False,
                    "reason": ver.reason,
                    "self_similarity": round(ver.self_similarity, 4) if ver.self_similarity is not None else None,
                    "runner_up_similarity": round(ver.runner_up_similarity, 4) if ver.runner_up_similarity is not None else None,
                }

            # Assign deterministic synthetic demo UUIDs in synthetic mode so FACE events stay schema-valid
            code_num = int(session.user_code[1:])
            uid = user_uuid(code_num) if mode == "synthetic" else None
            tid = template_uuid(code_num) if mode == "synthetic" else None
            receipt = svc.activate(session, user_id=uid, face_template_id=tid)
            self._directory[session.user_code] = entry["display_name"]
            self._save_directory()
            self._sessions.pop(registration_id, None)
            return {
                "verified": True,
                "self_similarity": round(ver.self_similarity, 4) if ver.self_similarity is not None else None,
                "runner_up_similarity": round(ver.runner_up_similarity, 4) if ver.runner_up_similarity is not None else None,
                "display_name": entry["display_name"],
                "receipt": receipt.to_dict(),
            }

    def retake_registration_pose(self, *, registration_id: str, pose_bin: str) -> dict[str, Any]:
        with self._lock:
            entry = self._sessions.get(registration_id)
            if entry is None:
                raise RegistrationError("Unknown or closed registration_id")
            svc: RegistrationService = entry["service"]
            session = entry["session"]
            removed = svc.retake_pose(session, pose_bin)
            covered = list(session.covered_pose_bins)
            return {
                "removed": removed,
                "pose_bin": pose_bin,
                "accepted_count": session.accepted_count,
                "target_count": self._reg_cfg.target_samples,
                "covered_pose_bins": covered,
                "missing_pose_bins": [b for b in self._reg_cfg.required_pose_bins if b not in covered],
                "pose_bin_counts": session.pose_bin_counts,
                "max_per_pose": self._reg_cfg.max_samples_per_pose_bin,
            }

    def cancel_registration(self, *, registration_id: str) -> dict[str, Any]:
        with self._lock:
            entry = self._sessions.pop(registration_id, None)
            if entry is not None:
                entry["service"].cancel(entry["session"])
            return {"cancelled": True, "registration_id": registration_id}

    def withdraw_user(self, *, mode: str, user_code: str) -> dict[str, Any]:
        with self._lock:
            store = self._store_for(mode)
            svc = RegistrationService(
                detector=_SingleShotDetector(()),
                embedder=self._synth_embedder if mode == "synthetic" else self._live_embedder,
                preprocessing=self._preproc,
                template_store=store,
                config=self._reg_cfg,
                mode="webcam" if mode == "ip_camera" else mode,
            )
            receipt = svc.withdraw(user_code, approval_ref="demo-withdrawal")
            return {"receipt": receipt.to_dict()}

    # ------------------------------------------------------------ recognition
    def recognize(
        self,
        *,
        mode: str,
        lane_id: str = "lane-car-in",
        image_data_url: str | None = None,
        synthetic_scenario: str = "unknown",
        synthetic_user_code: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            t0 = time.perf_counter()
            now = datetime.now(timezone.utc)
            self._task_seq += 1
            task = {
                "correlation_id": correlation_uuid(self._task_seq),
                "trigger_event_id": event_uuid(self._task_seq),
                "gate_id": "gate-north",
                "lane_id": lane_id if lane_id in ("lane-car-in", "lane-moto-in") else "lane-car-in",
                "direction": "entry",
                "expires_at": (now + timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }

            face_box = None
            frame_size = [240, 240]
            other_face_boxes: list[list[float]] = []
            closest_face_selected = False
            face_covered = False
            wire_face_count: int | None = None
            early_exit = False
            model_version = self._synth_embedder.spec.model_version

            if mode == "synthetic":
                if synthetic_scenario == "no_face":
                    early_exit = True
                    self._saved_embeddings_count += 1
                    res_status, face_count, sim, ru, margin, uid, tid, ucode, reason = (
                        "no_face", 0, None, None, None, None, None, None, "no_face"
                    )
                elif synthetic_scenario == "multiple_faces":
                    early_exit = True
                    self._saved_embeddings_count += 1
                    res_status, face_count, sim, ru, margin, uid, tid, ucode, reason = (
                        "multiple_faces", 2, None, None, None, None, None, None, "multiple_faces"
                    )
                elif synthetic_scenario == "low_quality":
                    early_exit = True
                    self._saved_embeddings_count += 1
                    res_status, face_count, sim, ru, margin, uid, tid, ucode, reason = (
                        "uncertain", 1, None, None, None, None, None, None, "poor_quality"
                    )
                else:
                    target = synthetic_user_code if (synthetic_scenario == "registered" and synthetic_user_code) else "U099"
                    self._sample_seq += 1
                    q = self._synth_embedder.synthetic_embedding(target, sample=700 + self._sample_seq, noise=0.22)
                    m = self._synth_matcher.match_embedding(q)
                    face_box = [60, 56, 120, 132]
                    res_status, face_count, sim, ru, margin, uid, tid, ucode, reason = (
                        m.recognition_status, m.face_count, m.similarity_score,
                        m.runner_up_score, m.margin, m.user_id, m.face_template_id, m.user_code, m.reason
                    )
            else:
                if not self._webcam_ready or self._live_detector is None or self._live_embedder is None or self._live_matcher is None:
                    raise RuntimeError(f"Live ONNX weights not ready: {self._webcam_reason}")
                if mode == "ip_camera":
                    frame = self.grab_ip_camera_frame()
                else:
                    if not image_data_url:
                        raise ValueError("image_data_url is required in webcam mode")
                    frame = _decode_base64_image(image_data_url)
                model_version = self._live_embedder.spec.model_version
                frame_size = [int(frame.shape[1]), int(frame.shape[0])]
                det = detect_faces(frame, self._live_detector, max_pixels=self._preproc.limits.max_pixels)
                if det.status == DetectionStatus.NO_FACE:
                    early_exit = True
                    self._saved_embeddings_count += 1
                    res_status, face_count, sim, ru, margin, uid, tid, ucode, reason = (
                        "no_face", 0, None, None, None, None, None, None, "no_face"
                    )
                elif det.status not in (DetectionStatus.OK, DetectionStatus.MULTIPLE_FACES):
                    early_exit = True
                    res_status, face_count, sim, ru, margin, uid, tid, ucode, reason = (
                        "uncertain", 1, None, None, None, None, None, None, det.reason or "invalid_image"
                    )
                else:
                    # Select the closest face by largest bounding-box area (width * height)
                    faces_sorted = sorted(
                        det.faces, key=lambda f: float(f.box[2]) * float(f.box[3]), reverse=True
                    )
                    face = faces_sorted[0]
                    face_box = [round(v, 1) for v in face.box]
                    other_face_boxes = [[round(v, 1) for v in f.box] for f in faces_sorted[1:]]
                    detected_count = len(faces_sorted)
                    closest_face_selected = detected_count > 1
                    wire_face_count = 1
                    q_rep = assess_quality(frame, face, self._preproc.quality)
                    face_covered = "face_covered" in q_rep.reasons
                    if not q_rep.passed:
                        early_exit = True
                        self._saved_embeddings_count += 1
                        res_status, face_count, sim, ru, margin, uid, tid, ucode, reason = (
                            "uncertain", detected_count, None, None, None, None, None, None, ",".join(q_rep.reasons)
                        )
                    else:
                        try:
                            aligned = align_face(
                                frame, face.landmarks, self._preproc.template, crop_size=self._preproc.crop_size
                            )
                            emb = self._live_embedder.embed(aligned.image)
                            m = self._live_matcher.match_embedding(emb)
                            res_status, face_count, sim, ru, margin, uid, tid, ucode, reason = (
                                m.recognition_status, detected_count, m.similarity_score,
                                m.runner_up_score, m.margin, m.user_id, m.face_template_id, m.user_code, m.reason
                            )
                        except (AlignmentError, EmbeddingError) as exc:
                            res_status, face_count, sim, ru, margin, uid, tid, ucode, reason = (
                                "uncertain", detected_count, None, None, None, None, None, None, f"embed_error:{type(exc).__name__}"
                            )

            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            # Build strictly UUID-only FACE wire event (never includes display_name!)
            wire_uid = uid
            wire_tid = tid
            if res_status == "matched" and ucode and (wire_uid is None or wire_tid is None):
                n = int(ucode[1:])
                wire_uid = wire_uid or user_uuid(n)
                wire_tid = wire_tid or template_uuid(n)

            face_event = build_face_event(
                task=task,
                producer_id=self._producer_id,
                recognition_status=res_status,
                face_count=wire_face_count if wire_face_count is not None else face_count,
                model_version=model_version,
                threshold_config_version=self._policy.threshold_config_version,
                occurred_at=now,
                similarity_score=sim,
                user_id=wire_uid if res_status == "matched" else None,
                face_template_id=wire_tid if res_status == "matched" else None,
                processing_duration_ms=duration_ms,
            )

            display_name = self._directory.get(ucode, ucode) if (res_status == "matched" and ucode) else None
            return {
                "recognition_status": res_status,
                "display_name": display_name,
                "user_code": ucode if res_status == "matched" else None,
                "face_count": face_count,
                "closest_face_selected": closest_face_selected,
                "face_covered": face_covered,
                "similarity_score": round(sim, 4) if sim is not None else None,
                "runner_up_score": round(ru, 4) if ru is not None else None,
                "margin": round(margin, 4) if margin is not None else None,
                "face_box": face_box,
                "frame_size": frame_size,
                "other_face_boxes": other_face_boxes,
                "latency_ms": duration_ms,
                "early_exit_saved_embedding": early_exit,
                "saved_heavy_embeddings": self._saved_embeddings_count,
                "reason": reason,
                "face_event": face_event,
            }


def create_demo_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    runtime: DemoRuntime | None = None,
) -> ThreadingHTTPServer:
    """Create a loopback-only HTTP server serving the single-page mockup and local API."""
    rt = runtime or DemoRuntime()
    html_bytes = STATIC_HTML.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # keep console clean; never log request payloads

        def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
            raw = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if parsed.path == "/api/status":
                self._send_json(200, rt.status())
                return
            if parsed.path == "/api/gallery":
                qs = parse_qs(parsed.query)
                mode = (qs.get("mode") or ["synthetic"])[0]
                try:
                    self._send_json(200, rt.gallery(mode))
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return
            if parsed.path == "/api/camera/frame":
                try:
                    jpg = rt.grab_ip_camera_jpeg()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(jpg)
                except Exception as exc:
                    self._send_json(503, {"error": str(exc)})
                return
            if parsed.path == "/api/camera/stream":
                try:
                    # Verify camera can yield an initial frame before opening the MJPEG stream.
                    first_jpg = rt.grab_ip_camera_jpeg()
                except Exception as exc:
                    self._send_json(503, {"error": str(exc)})
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    jpg = first_jpg
                    while True:
                        part = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                            + jpg
                            + b"\r\n"
                        )
                        self.wfile.write(part)
                        self.wfile.flush()
                        time.sleep(0.066)  # ~15 fps preview stream
                        jpg = rt.grab_ip_camera_jpeg()
                except (BrokenPipeError, ConnectionResetError, OSError, CaptureError):
                    return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
                if parsed.path == "/api/seed_synthetic":
                    self._send_json(200, rt.seed_synthetic_cohort())
                elif parsed.path == "/api/consent/grant":
                    self._send_json(200, rt.grant_demo_consent(body.get("user_code", ""), body.get("consent_ref", "")))
                elif parsed.path == "/api/register/start":
                    self._send_json(200, rt.start_registration(
                        mode=body.get("mode", "synthetic"),
                        user_code=body.get("user_code", ""),
                        display_name=body.get("display_name", ""),
                        consent_ref=body.get("consent_ref", ""),
                        operator_ref=body.get("operator_ref", "demo-operator"),
                    ))
                elif parsed.path == "/api/register/frame":
                    self._send_json(200, rt.submit_registration_frame(
                        registration_id=body.get("registration_id", ""),
                        image_data_url=body.get("image_data_url"),
                        synthetic_pose=body.get("synthetic_pose", "frontal"),
                        inject_bystander=bool(body.get("inject_bystander", False)),
                        expected_pose_bin=body.get("expected_pose_bin"),
                    ))
                elif parsed.path == "/api/register/finalize":
                    self._send_json(200, rt.finalize_registration(registration_id=body.get("registration_id", "")))
                elif parsed.path == "/api/register/verify_and_activate":
                    self._send_json(200, rt.verify_and_activate(
                        registration_id=body.get("registration_id", ""),
                        probe_data_urls=body.get("probe_data_urls"),
                    ))
                elif parsed.path == "/api/register/retake_pose":
                    self._send_json(200, rt.retake_registration_pose(
                        registration_id=body.get("registration_id", ""),
                        pose_bin=body.get("pose_bin", ""),
                    ))
                elif parsed.path == "/api/register/cancel":
                    self._send_json(200, rt.cancel_registration(registration_id=body.get("registration_id", "")))
                elif parsed.path == "/api/withdraw":
                    self._send_json(200, rt.withdraw_user(
                        mode=body.get("mode", "synthetic"),
                        user_code=body.get("user_code", ""),
                    ))
                elif parsed.path == "/api/recognize":
                    self._send_json(200, rt.recognize(
                        mode=body.get("mode", "synthetic"),
                        lane_id=body.get("lane_id", "lane-car-in"),
                        image_data_url=body.get("image_data_url"),
                        synthetic_scenario=body.get("synthetic_scenario", "unknown"),
                        synthetic_user_code=body.get("synthetic_user_code"),
                    ))
                else:
                    self._send_json(404, {"error": "Not found"})
            except (RegistrationError, TemplateStoreError, ValueError, RuntimeError) as exc:
                self._send_json(400, {"error": str(exc)})

    server = ThreadingHTTPServer((host, port), Handler)
    server.runtime = rt  # type: ignore[attr-defined]
    return server
