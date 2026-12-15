"""LAN Registration HTTP API for the Flutter Desktop App (strictly Backend-coupled).

Flow:
  1. Flutter Desktop App asks SENTRY Backend to create an `enrollment_id`.
  2. Flutter Desktop App captures ICT laptop webcam frames and sends them directly to
     this Registration API over LAN/Wi-Fi (or Tailscale/Cloudflare Tunnel) with
     `Authorization: Bearer <REGISTRATION_API_KEY>`.
  3. This API runs YOLOv11-face (closest face), quality + lighting checks, ArcFace
     embedding, outlier & duplicate checks, and AES-256-GCM local template encryption.
     Raw frames are discarded from RAM and NEVER sent to the SENTRY Backend.
  4. On every lifecycle transition (`start` -> `processing`, `finalize` rejection ->
     `rejected`, `verify` activation -> `completed` with `template_id` & `template_version`,
     `cancel` -> `failed`), this API reports the non-biometric result to SENTRY Backend
     via `POST /api/v1/face-service/enrollments/{enrollment_id}/result` (fail-closed:
     if the SENTRY Backend is unreachable or rejects the transition, the call fails).
"""
from __future__ import annotations

import base64
from dataclasses import replace
from datetime import datetime, timezone
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
from typing import Any, Mapping
from urllib.parse import urlparse
from uuid import UUID, uuid4

import cv2
import numpy as np

from .backend_v1 import SentryBackendV1Client
from .detection import FaceDetector, assess_quality, create_detector, detect_faces
from .embeddings import Embedder
from .preprocessing import PreprocessingConfig
from .registration import (
    ConsentRegistry,
    FileConsentRegistry,
    RegistrationConfig,
    RegistrationError,
    RegistrationService,
)
from .template_store import (
    LocalProtectedTemplateStore,
    generate_store_key,
    load_key_from_ref,
)
from .utils import load_config

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "entry.example.yaml"


class _ClosestFaceDetector:
    """Selects only the closest (largest bounding-box area) face when bystanders appear."""

    def __init__(self, inner: FaceDetector):
        self._inner = inner

    def detect(self, image_bgr: np.ndarray):
        faces = list(self._inner.detect(image_bgr))
        if len(faces) <= 1:
            return faces
        return [max(faces, key=lambda f: float(f.box[2]) * float(f.box[3]))]


class _BackendVerifiedConsentRegistry:
    """Trusts the Backend-issued `enrollment_id` + `consent_ref` already verified by Backend."""

    def verify(self, user_code: str, consent_ref: str) -> bool:
        return bool(user_code and consent_ref and consent_ref.strip())


def _is_uuid(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        UUID(value)
        return True
    except ValueError:
        return False


def _decode_image_base64(payload: str) -> np.ndarray:
    if not isinstance(payload, str) or not payload.strip():
        raise RegistrationError("image_base64 is required")
    raw_b64 = payload.split(",", 1)[1] if "," in payload else payload
    try:
        data = base64.b64decode(raw_b64, validate=False)
    except Exception as exc:
        raise RegistrationError("Invalid base64 image payload") from exc
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RegistrationError("Could not decode JPEG/PNG frame")
    return img


def _classify_lighting(q_metrics: Mapping[str, float], preproc: PreprocessingConfig) -> dict[str, Any] | None:
    if "mean_intensity" not in q_metrics:
        return None
    mean_i = round(float(q_metrics["mean_intensity"]), 1)
    clipped = round(float(q_metrics.get("clipped_fraction", 0.0)), 3)
    if mean_i < preproc.quality.exposure_mean_min:
        return {
            "status": "too_dark",
            "mean_intensity": mean_i,
            "clipped_fraction": clipped,
            "message": f"Too dark ({mean_i:.0f}/255) — move to a brighter, evenly lit area.",
        }
    if mean_i < 85.0:
        return {
            "status": "low_light",
            "mean_intensity": mean_i,
            "clipped_fraction": clipped,
            "message": f"Low light ({mean_i:.0f}/255) — brighter, even lighting is recommended.",
        }
    if mean_i > preproc.quality.exposure_mean_max or clipped > preproc.quality.max_clipped_fraction:
        return {
            "status": "too_bright",
            "mean_intensity": mean_i,
            "clipped_fraction": clipped,
            "message": f"Glare / overexposed ({mean_i:.0f}/255) — reduce direct light on face.",
        }
    return {
        "status": "good",
        "mean_intensity": mean_i,
        "clipped_fraction": clipped,
        "message": f"Lighting: Good ({mean_i:.0f}/255)",
    }


def _default_store_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / ".local" / "share"))
    return base / "SENTRY_Face_Demo"


class BackendSyncError(RuntimeError):
    """Raised when the SENTRY Backend refuses or cannot confirm an enrollment transition."""

    def __init__(self, message: str, *, status_code: int = 502, error_code: str = "BACKEND_ERROR"):
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


class RegistrationApiRuntime:
    """Thread-safe registration runtime strictly coupled to SENTRY Backend Contract 1.1.0."""

    def __init__(
        self,
        *,
        backend_client: SentryBackendV1Client,
        api_key: str,
        config_path: str | Path = DEFAULT_CONFIG,
        store_dir: str | Path | None = None,
        detector: FaceDetector | None = None,
        embedder: Embedder | None = None,
        consent_registry: ConsentRegistry | None = None,
        mock_mode: bool = True,
    ):
        if not api_key or not api_key.strip():
            raise ValueError("REGISTRATION_API_KEY is required")
        self._api_key = api_key.strip()
        self._backend = backend_client
        self._mock_mode = bool(mock_mode)
        self._lock = threading.RLock()

        cfg = load_config(config_path)
        self._preproc = PreprocessingConfig.from_config(cfg)
        self._reg_cfg = RegistrationConfig.from_config(cfg)
        self._model_sha = str((cfg.get("model") or {}).get("sha256") or "")

        if detector is None:
            detector = create_detector(cfg)
        if embedder is None:
            from .arcface_onnx import create_embedder

            embedder = create_embedder(cfg)

        self._raw_detector = detector
        self._closest_detector = _ClosestFaceDetector(detector)
        self._embedder = embedder

        root = Path(store_dir).resolve() if store_dir else (_default_store_dir() / "live_store")
        key_ref = os.environ.get("TEMPLATE_STORE_KEY_REF", "").strip()
        if key_ref:
            key = load_key_from_ref(key_ref)
        else:
            key_file = root.parent / "store.key"
            key_file.parent.mkdir(parents=True, exist_ok=True)
            if key_file.is_file():
                key = load_key_from_ref(f"file:{key_file}")
            else:
                key = generate_store_key()
                key_file.write_text(key.hex(), encoding="utf-8")

        self._store = LocalProtectedTemplateStore(
            root,
            spec=embedder.spec,
            key=key,
            demo_mode=self._mock_mode,
            model_sha256=self._model_sha,
        )
        if consent_registry is not None:
            self._consent: ConsentRegistry = consent_registry
        else:
            env_consent = os.environ.get("CONSENT_REGISTRY_PATH", "").strip()
            self._consent = (
                FileConsentRegistry(env_consent)
                if env_consent and Path(env_consent).is_file()
                else _BackendVerifiedConsentRegistry()
            )
        self._sessions: dict[str, dict[str, Any]] = {}

    def verify_api_key(self, auth_header: str) -> bool:
        if not auth_header.startswith("Bearer "):
            return False
        token = auth_header[7:].strip()
        return hmac.compare_digest(token, self._api_key)

    def _report_backend(
        self,
        enrollment_id: str,
        *,
        status: str,
        template_id: str | None = None,
        template_version: str | int | None = None,
        reason_code: str | None = None,
    ) -> dict[str, Any]:
        try:
            resp = self._backend.submit_enrollment_result(
                enrollment_id,
                status=status,
                template_id=template_id,
                template_version=template_version,
                reason_code=reason_code,
            )
        except ConnectionError as exc:
            raise BackendSyncError(
                f"SENTRY Backend unreachable (fail-closed): {exc}",
                status_code=503,
                error_code="BACKEND_UNAVAILABLE",
            ) from exc

        if not resp.ok:
            if resp.is_uncertain_503:
                raise BackendSyncError(
                    "SENTRY Backend returned 503 SERVICE_UNAVAILABLE (uncertain outcome; re-read enrollment state)",
                    status_code=503,
                    error_code="SERVICE_UNAVAILABLE",
                )
            code = resp.detail_code or resp.error_code or "BACKEND_REJECTED"
            raise BackendSyncError(
                f"SENTRY Backend rejected enrollment transition '{status}' ({code})",
                status_code=resp.status_code if 400 <= resp.status_code < 500 else 502,
                error_code=code,
            )
        return {
            "enrollment_id": enrollment_id,
            "state": (resp.data or {}).get("state", status),
            "request_id": resp.request_id,
            "contract_version": resp.contract_version,
        }

    def health(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "mock_mode": self._mock_mode,
            "backend_base_url": self._backend.base_url,
            "producer_id": self._backend.producer_id,
            "model_version": self._embedder.spec.model_version,
            "registration": {
                "min_samples": self._reg_cfg.min_samples,
                "target_samples": self._reg_cfg.target_samples,
                "max_samples": self._reg_cfg.max_samples,
                "min_per_pose": self._reg_cfg.min_samples_per_pose_bin,
                "max_per_pose": self._reg_cfg.max_samples_per_pose_bin,
                "required_pose_bins": list(self._reg_cfg.required_pose_bins),
            },
        }

    def start(
        self,
        *,
        enrollment_id: str,
        user_code: str,
        consent_ref: str,
        operator_ref: str = "desktop-admin",
        capture_mode: str = "live",
    ) -> dict[str, Any]:
        if not _is_uuid(enrollment_id):
            raise RegistrationError("enrollment_id must be a valid UUID issued by SENTRY Backend")
        mode_norm = (capture_mode or "live").strip().lower()
        if mode_norm not in ("live", "photo_upload"):
            raise RegistrationError("capture_mode must be 'live' or 'photo_upload'")
        with self._lock:
            # Fail-closed: confirm with SENTRY Backend BEFORE opening a local biometric session.
            backend_ack = self._report_backend(enrollment_id, status="processing")

            session_cfg = self._reg_cfg
            if mode_norm == "photo_upload":
                # Photo upload allows >= 1 photo per required angle (7 min) with zero frame-spacing delay.
                min_angles = max(1, len(self._reg_cfg.required_pose_bins))
                session_cfg = replace(
                    self._reg_cfg,
                    min_samples=min_angles,
                    target_samples=max(min_angles, min(14, self._reg_cfg.max_samples)),
                    min_samples_per_pose_bin=1,
                    min_frame_spacing_seconds=0.0,
                )

            now = datetime.now(timezone.utc)
            clock_box = [now]
            svc = RegistrationService(
                detector=self._closest_detector,
                embedder=self._embedder,
                preprocessing=self._preproc,
                template_store=self._store,
                consent_registry=self._consent,
                config=session_cfg,
                clock=lambda: clock_box[0],
                mode="webcam",
                demo_mode=self._mock_mode,
                model_sha256=self._model_sha,
            )
            session = svc.start_session(user_code.strip(), consent_ref.strip(), operator_ref.strip())
            self._sessions[session.registration_id] = {
                "enrollment_id": enrollment_id,
                "capture_mode": mode_norm,
                "config": session_cfg,
                "service": svc,
                "session": session,
                "clock_box": clock_box,
            }
            return {
                "registration_id": session.registration_id,
                "enrollment_id": enrollment_id,
                "user_code": session.user_code,
                "capture_mode": mode_norm,
                "state": session.state,
                "min_samples": session_cfg.min_samples,
                "target_samples": session_cfg.target_samples,
                "max_samples": session_cfg.max_samples,
                "min_per_pose": session_cfg.min_samples_per_pose_bin,
                "max_per_pose": session_cfg.max_samples_per_pose_bin,
                "required_pose_bins": list(session_cfg.required_pose_bins),
                "backend": backend_ack,
            }

    def submit_frame(self, *, registration_id: str, image_base64: str) -> dict[str, Any]:
        with self._lock:
            entry = self._sessions.get(registration_id)
            if entry is None:
                raise RegistrationError("Unknown or closed registration_id")
            svc: RegistrationService = entry["service"]
            session = entry["session"]

            frame = _decode_image_base64(image_base64)
            ts = datetime.now(timezone.utc)
            entry["clock_box"][0] = ts

            det = detect_faces(frame, self._raw_detector, max_pixels=self._preproc.limits.max_pixels)
            face_box = None
            other_face_boxes: list[list[float]] = []
            closest_selected = False
            live_pose = None
            lighting = None
            face_covered = False
            if det.faces:
                faces_sorted = sorted(
                    det.faces, key=lambda f: float(f.box[2]) * float(f.box[3]), reverse=True
                )
                primary = faces_sorted[0]
                face_box = [round(v, 1) for v in primary.box]
                other_face_boxes = [[round(v, 1) for v in f.box] for f in faces_sorted[1:]]
                closest_selected = len(faces_sorted) > 1
                q_tmp = assess_quality(frame, primary, self._preproc.quality)
                face_covered = "face_covered" in q_tmp.reasons
                if "yaw_ratio" in q_tmp.metrics and "pitch_ratio" in q_tmp.metrics:
                    live_pose = {
                        "yaw": round(float(q_tmp.metrics["yaw_ratio"]), 3),
                        "pitch": round(float(q_tmp.metrics["pitch_ratio"]), 3),
                    }
                lighting = _classify_lighting(q_tmp.metrics, self._preproc)

            res = svc.submit_frame(session, frame, ts)
            cfg = entry["config"]
            counts = session.pose_bin_counts
            min_per_pose = cfg.min_samples_per_pose_bin
            covered = [b for b in cfg.required_pose_bins if counts.get(b, 0) >= min_per_pose]
            missing = [b for b in cfg.required_pose_bins if counts.get(b, 0) < min_per_pose]
            return {
                "accepted": res.accepted,
                "reason": res.reason,
                "pose_bin": res.pose_bin,
                "accepted_count": res.accepted_count,
                "min_samples": cfg.min_samples,
                "max_samples": cfg.max_samples,
                "min_per_pose": min_per_pose,
                "pose_bin_counts": counts,
                "covered_pose_bins": covered,
                "missing_pose_bins": missing,
                "ready_to_finalize": len(missing) == 0 and res.accepted_count >= cfg.min_samples,
                "face_box": face_box,
                "other_face_boxes": other_face_boxes,
                "closest_face_selected": closest_selected,
                "frame_size": [int(frame.shape[1]), int(frame.shape[0])],
                "live_pose": live_pose,
                "lighting": lighting,
                "face_covered": face_covered,
            }

    def upload_photos(self, *, registration_id: str, images_base64: list[str]) -> dict[str, Any]:
        """Batch-process multiple uploaded multi-angle photos in a single request."""
        if not images_base64 or not isinstance(images_base64, list):
            raise RegistrationError("images_base64 must be a non-empty list of base64 JPEG/PNG images")
        per_photo: list[dict[str, Any]] = []
        last: dict[str, Any] | None = None
        for idx, b64 in enumerate(images_base64):
            r = self.submit_frame(registration_id=registration_id, image_base64=b64)
            per_photo.append({
                "index": idx,
                "accepted": r["accepted"],
                "reason": r["reason"],
                "pose_bin": r["pose_bin"],
                "lighting": r["lighting"],
                "face_covered": r["face_covered"],
            })
            last = r
        assert last is not None
        return {
            "total_uploaded": len(images_base64),
            "accepted_in_batch": sum(1 for item in per_photo if item["accepted"]),
            "results": per_photo,
            "accepted_count": last["accepted_count"],
            "min_samples": last["min_samples"],
            "max_samples": last["max_samples"],
            "min_per_pose": last["min_per_pose"],
            "pose_bin_counts": last["pose_bin_counts"],
            "covered_pose_bins": last["covered_pose_bins"],
            "missing_pose_bins": last["missing_pose_bins"],
            "ready_to_finalize": last["ready_to_finalize"],
        }

    def finalize(self, *, registration_id: str) -> dict[str, Any]:
        with self._lock:
            entry = self._sessions.get(registration_id)
            if entry is None:
                raise RegistrationError("Unknown or closed registration_id")
            svc: RegistrationService = entry["service"]
            session = entry["session"]
            enrollment_id = entry["enrollment_id"]
            entry["clock_box"][0] = datetime.now(timezone.utc)
            res = svc.finalize(session)
            backend_ack = None
            if res.status != "ready_for_verification":
                self._sessions.pop(registration_id, None)
                reason_code = (res.reason or "QUALITY_OR_DUPLICATE_REJECTED").upper()[:100]
                backend_ack = self._report_backend(
                    enrollment_id, status="rejected", reason_code=reason_code
                )
            return {
                "registration_id": res.registration_id,
                "enrollment_id": enrollment_id,
                "user_code": res.user_code,
                "status": res.status,
                "reason": res.reason,
                "samples_kept": res.samples_kept,
                "outliers_dropped": res.outliers_dropped,
                "covered_pose_bins": list(res.covered_pose_bins),
                "backend": backend_ack,
            }

    def verify_and_activate(
        self,
        *,
        registration_id: str,
        probe_images_base64: list[str],
    ) -> dict[str, Any]:
        if not probe_images_base64:
            raise RegistrationError("probe_images_base64 must contain at least 1 probe frame")
        with self._lock:
            entry = self._sessions.get(registration_id)
            if entry is None:
                raise RegistrationError("Unknown or closed registration_id")
            svc: RegistrationService = entry["service"]
            session = entry["session"]
            enrollment_id = entry["enrollment_id"]
            entry["clock_box"][0] = datetime.now(timezone.utc)

            probes = [_decode_image_base64(b) for b in probe_images_base64]
            ver = svc.verify(session, probes)
            if not ver.verified:
                return {
                    "verified": False,
                    "reason": ver.reason,
                    "enrollment_id": enrollment_id,
                }

            tid = f"mock-{uuid4().hex[:12]}" if self._mock_mode else f"tmpl-{uuid4().hex[:12]}"
            receipt = svc.activate(session, face_template_id=tid)
            tver = str(receipt.template_version)
            # Fail-closed: report completion to SENTRY Backend (the Desktop App's "go sign").
            backend_ack = self._report_backend(
                enrollment_id,
                status="completed",
                template_id=tid,
                template_version=tver,
            )
            self._sessions.pop(registration_id, None)
            return {
                "verified": True,
                "enrollment_id": enrollment_id,
                "user_code": receipt.user_code,
                "template_id": tid,
                "template_version": tver,
                "receipt": receipt.to_dict(),
                "backend": backend_ack,
            }

    def cancel(self, *, registration_id: str) -> dict[str, Any]:
        with self._lock:
            entry = self._sessions.pop(registration_id, None)
            if entry is None:
                raise RegistrationError("Unknown or closed registration_id")
            entry["service"].cancel(entry["session"])
            backend_ack = self._report_backend(
                entry["enrollment_id"],
                status="failed",
                reason_code="CANCELLED_BY_OPERATOR",
            )
            return {
                "cancelled": True,
                "registration_id": registration_id,
                "enrollment_id": entry["enrollment_id"],
                "backend": backend_ack,
            }


def create_registration_api_server(
    host: str,
    port: int,
    *,
    runtime: RegistrationApiRuntime,
) -> ThreadingHTTPServer:
    """Create the LAN Registration HTTP server for the Flutter Desktop App."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, ok: bool, data: Any = None, error: dict | None = None) -> None:
            body = json.dumps({"ok": ok, "data": data, "error": error}, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def _require_auth(self) -> bool:
            if not runtime.verify_api_key(self.headers.get("Authorization", "")):
                self._send_json(
                    HTTPStatus.UNAUTHORIZED,
                    False,
                    error={"code": "AUTHENTICATION_REQUIRED", "message": "Invalid or missing Bearer key"},
                )
                return False
            return True

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/api/v1/registration/health":
                if not self._require_auth():
                    return
                self._send_json(200, True, data=runtime.health())
                return
            self._send_json(404, False, error={"code": "RESOURCE_NOT_FOUND", "message": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._require_auth():
                return
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
                if parsed.path == "/api/v1/registration/start":
                    data = runtime.start(
                        enrollment_id=body.get("enrollment_id", ""),
                        user_code=body.get("user_code", ""),
                        consent_ref=body.get("consent_ref", ""),
                        operator_ref=body.get("operator_ref", "desktop-admin"),
                        capture_mode=body.get("capture_mode", "live"),
                    )
                    self._send_json(200, True, data=data)
                elif parsed.path == "/api/v1/registration/frame":
                    data = runtime.submit_frame(
                        registration_id=body.get("registration_id", ""),
                        image_base64=body.get("image_base64", ""),
                    )
                    self._send_json(200, True, data=data)
                elif parsed.path == "/api/v1/registration/upload_photos":
                    data = runtime.upload_photos(
                        registration_id=body.get("registration_id", ""),
                        images_base64=body.get("images_base64") or [],
                    )
                    self._send_json(200, True, data=data)
                elif parsed.path == "/api/v1/registration/finalize":
                    data = runtime.finalize(registration_id=body.get("registration_id", ""))
                    self._send_json(200, True, data=data)
                elif parsed.path == "/api/v1/registration/verify":
                    data = runtime.verify_and_activate(
                        registration_id=body.get("registration_id", ""),
                        probe_images_base64=body.get("probe_images_base64") or [],
                    )
                    self._send_json(200, True, data=data)
                elif parsed.path == "/api/v1/registration/cancel":
                    data = runtime.cancel(registration_id=body.get("registration_id", ""))
                    self._send_json(200, True, data=data)
                else:
                    self._send_json(404, False, error={"code": "RESOURCE_NOT_FOUND", "message": "Not found"})
            except BackendSyncError as exc:
                self._send_json(exc.status_code, False, error={"code": exc.error_code, "message": str(exc)})
            except (RegistrationError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(422, False, error={"code": "REQUEST_INVALID", "message": str(exc)})
            except Exception as exc:
                self._send_json(500, False, error={"code": "INTERNAL_ERROR", "message": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)
