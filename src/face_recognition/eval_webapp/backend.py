"""Isolated Real-Data Evaluation Studio backend for SENTRY paper charts.

Stores all temporary biometric templates and encrypted test probe embeddings
strictly OUTSIDE the Git repository (default: `%LOCALAPPDATA%\\SENTRY_Eval_Studio`),
encrypted with AES-256-GCM. Automatically re-scores every stored probe against
the full current enrolled gallery (1-to-N) whenever participants are added or
removed, renders all 4 vector SVG charts live, exports sanitized paper-ready
SVG + PNG + JSON + CSV bundles to `outputs/paper_eval/` (zero PII, zero images,
zero embeddings), and provides 1-click RA 10173 biometric purging.
"""
from __future__ import annotations

import base64
import csv
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Mapping
from urllib.parse import urlparse
from uuid import uuid4

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import cv2
import numpy as np

from ..alignment import AlignmentError, align_face
from ..charts import (
    compute_roc_auc,
    compute_roc_curve,
    compute_threshold_curve,
    render_far_frr_svg,
    render_latency_svg,
    render_open_set_svg,
    render_roc_svg,
    write_evaluation_charts,
)
from ..detection import DetectionStatus, FaceDetector, assess_quality, create_detector, detect_faces
from ..embeddings import Embedder, Embedding, EmbeddingError, EmbeddingSpec
from ..evaluation import (
    ProbeSample,
    build_pairwise_trials,
    evaluate_identification,
    evaluate_pairwise,
    hardware_metadata,
    summarize_latencies,
)
from ..matching import FaceMatcher, RecognitionPolicy
from ..preprocessing import PreprocessingConfig
from ..registration import (
    FileConsentRegistry,
    RegistrationConfig,
    RegistrationError,
    RegistrationService,
)
from ..template_store import (
    LocalProtectedTemplateStore,
    generate_store_key,
    load_key_from_ref,
)
from ..utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "entry.example.yaml"
DEFAULT_EXPORT_DIR = REPO_ROOT / "outputs" / "paper_eval"
STATIC_HTML = Path(__file__).resolve().parent / "index.html"

VALID_CONDITIONS = (
    "normal",
    "angled_pose",
    "varied_lighting",
    "glasses",
    "mask_covered",
)
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_ALLOWED_CHART_NAMES = ("roc_curve", "far_frr_vs_threshold", "open_set_breakdown", "stage_latency")


def default_eval_dir() -> Path:
    """Return an isolated private runtime directory outside Git and separate from demo/prod."""
    env_root = os.environ.get("SENTRY_EVAL_STUDIO_DIR", "").strip()
    if env_root:
        return Path(env_root).resolve()
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        return (Path(local_app) / "SENTRY_Eval_Studio").resolve()
    return (Path.home() / ".sentry_eval_studio").resolve()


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
    if not isinstance(data_url, str) or not data_url.strip():
        raise ValueError("image_data_url is required")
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
            "message": f"Too dark ({mean_i:.0f}/255) — move to brighter light.",
        }
    if mean_i < 85.0:
        return {
            "status": "low_light",
            "mean_intensity": mean_i,
            "clipped_fraction": clipped,
            "message": f"Low light ({mean_i:.0f}/255) — brighter, even lighting recommended.",
        }
    if mean_i > preproc.quality.exposure_mean_max or clipped > preproc.quality.max_clipped_fraction:
        return {
            "status": "too_bright",
            "mean_intensity": mean_i,
            "clipped_fraction": clipped,
            "message": f"Glare / overexposed ({mean_i:.0f}/255) — reduce direct light.",
        }
    return {
        "status": "good",
        "mean_intensity": mean_i,
        "clipped_fraction": clipped,
        "message": f"Lighting: Good ({mean_i:.0f}/255)",
    }


class _ClosestFaceDetector:
    """Wraps a FaceDetector to select only the closest (largest box area) face."""

    def __init__(self, inner: FaceDetector):
        self._inner = inner

    def detect(self, image_bgr: np.ndarray):
        faces = list(self._inner.detect(image_bgr))
        if len(faces) <= 1:
            return faces
        return [max(faces, key=lambda f: float(f.box[2]) * float(f.box[3]))]


class _EncryptedProbeStore:
    """Stores temporary evaluation probe records encrypted at rest with AES-256-GCM."""

    def __init__(self, path: Path, key: bytes):
        self._path = path
        self._aead = AESGCM(key)

    def load(self) -> list[dict[str, Any]]:
        if not self._path.is_file():
            return []
        blob = self._path.read_bytes()
        if len(blob) < 28:
            return []
        nonce, ct = blob[:12], blob[12:]
        raw = self._aead.decrypt(nonce, ct, b"sentry-eval-probes-v1")
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, list) else []

    def save(self, probes: list[dict[str, Any]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(probes, separators=(",", ":"), allow_nan=False).encode("utf-8")
        nonce = os.urandom(12)
        ct = self._aead.encrypt(nonce, payload, b"sentry-eval-probes-v1")
        tmp = self._path.with_suffix(".tmp")
        tmp.write_bytes(nonce + ct)
        tmp.replace(self._path)


class EvalRuntime:
    """Thread-safe evaluation studio runtime (isolated from deployment/demo stores)."""

    def __init__(
        self,
        *,
        runtime_dir: str | Path | None = None,
        export_dir: str | Path | None = None,
        config_path: str | Path = DEFAULT_CONFIG,
        detector: FaceDetector | None = None,
        embedder: Embedder | None = None,
    ):
        self._lock = threading.RLock()
        self._root = Path(runtime_dir).resolve() if runtime_dir else default_eval_dir()
        self._export_dir = Path(export_dir).resolve() if export_dir else DEFAULT_EXPORT_DIR
        self._config_path = Path(config_path)
        self._config = load_config(self._config_path)
        self._preproc = PreprocessingConfig.from_config(self._config)
        self._policy = RecognitionPolicy.from_config(self._config)
        self._reg_cfg = RegistrationConfig.from_config(self._config)
        self._model_sha = str((self._config.get("model") or {}).get("sha256") or "")

        self._injected_detector = detector
        self._injected_embedder = embedder

        self._detector: FaceDetector | None = None
        self._embedder: Embedder | None = None
        self._store: LocalProtectedTemplateStore | None = None
        self._matcher: FaceMatcher | None = None
        self._probe_store: _EncryptedProbeStore | None = None
        self._ready = False
        self._status_message = ""

        self._labels: dict[str, str] = {}
        self._probes: list[dict[str, Any]] = []
        self._sessions: dict[str, dict[str, Any]] = {}

        self._init_storage_and_engine()

    def _init_storage_and_engine(self) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        self._key = self._load_or_create_key()
        self._labels_path = self._root / "local_labels.json"
        self._consent_path = self._root / "eval_consent.json"
        self._probes_path = self._root / "probes.enc"
        self._labels = self._load_labels()
        self._ensure_consent_file()
        self._probe_store = _EncryptedProbeStore(self._probes_path, self._key)
        self._probes = self._probe_store.load()

        try:
            det = self._injected_detector if self._injected_detector is not None else create_detector(self._config)
            if self._injected_embedder is not None:
                emb = self._injected_embedder
            else:
                from ..arcface_onnx import create_embedder

                emb = create_embedder(self._config)
            store = LocalProtectedTemplateStore(
                self._root / "eval_templates",
                spec=emb.spec,
                key=self._key,
                demo_mode=True,
                model_sha256=self._model_sha,
            )
            self._detector = det
            self._embedder = emb
            self._store = store
            self._matcher = FaceMatcher(store, self._policy, spec=emb.spec)
            self._ready = True
            self._status_message = "YOLOv11-face + 2d106det + ArcFace ONNX loaded"
        except Exception as exc:
            self._ready = False
            self._status_message = str(exc)

    def _load_or_create_key(self) -> bytes:
        key_file = self._root / "eval_store.key"
        if key_file.is_file():
            return load_key_from_ref(f"file:{key_file}")
        raw = generate_store_key()
        key_file.write_text(raw.hex(), encoding="utf-8")
        return raw

    def _load_labels(self) -> dict[str, str]:
        if not self._labels_path.is_file():
            return {}
        try:
            data = json.loads(self._labels_path.read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_labels(self) -> None:
        self._labels_path.write_text(json.dumps(self._labels, indent=2, sort_keys=True), encoding="utf-8")

    def _ensure_consent_file(self) -> None:
        if not self._consent_path.is_file():
            self._consent_path.write_text(json.dumps({"records": []}, indent=2), encoding="utf-8")

    def _grant_eval_consent(self, user_code: str, consent_ref: str) -> None:
        self._ensure_consent_file()
        try:
            data = json.loads(self._consent_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {"records": []}
        records = data.get("records") if isinstance(data, dict) else []
        if not isinstance(records, list):
            records = []
        if not any(r.get("user_code") == user_code and r.get("consent_ref") == consent_ref for r in records):
            records.append(
                {
                    "user_code": user_code,
                    "consent_ref": consent_ref,
                    "purpose": "registration",
                    "status": "active",
                }
            )
            self._consent_path.write_text(json.dumps({"records": records}, indent=2), encoding="utf-8")

    def _require_ready(self) -> None:
        if not self._ready or self._detector is None or self._embedder is None or self._store is None or self._matcher is None:
            raise RuntimeError(f"Evaluation ONNX engine not ready: {self._status_message}")

    def _next_user_code(self) -> str:
        used: set[str] = set()
        if self._store is not None:
            for item in self._store.metadata_entries():
                used.add(str(item["user_code"]))
        for i in range(1, 1000):
            cand = f"U{i:03d}"
            if cand not in used and (self._store is None or not self._store.is_revoked(cand)):
                return cand
        return "U999"

    # ------------------------------------------------------------ status & roster
    def status(self) -> dict[str, Any]:
        with self._lock:
            enrolled = self._store.active_templates() if self._store else []
            known_probes = sum(
                1 for p in self._probes if p.get("expected_user_code") is not None and p.get("condition") != "mask_covered"
            )
            unknown_probes = sum(
                1 for p in self._probes if p.get("expected_user_code") is None and p.get("condition") != "mask_covered"
            )
            mask_probes = sum(1 for p in self._probes if p.get("condition") == "mask_covered")
            glasses_probes = sum(1 for p in self._probes if p.get("condition") == "glasses")
            return {
                "ready": self._ready,
                "status_message": self._status_message,
                "model_version": self._embedder.spec.model_version if self._embedder else "unloaded",
                "runtime_dir": str(self._root),
                "export_dir": str(self._export_dir),
                "next_user_code": self._next_user_code(),
                "policy": {
                    "threshold_config_version": self._policy.threshold_config_version,
                    "thresholds_calibrated": self._policy.thresholds_calibrated,
                    "accept_threshold": self._policy.accept_threshold,
                    "reject_threshold": self._policy.reject_threshold,
                    "runner_up_margin": self._policy.runner_up_margin,
                },
                "registration": {
                    "min_samples": self._reg_cfg.min_samples,
                    "target_samples": self._reg_cfg.target_samples,
                    "max_samples": self._reg_cfg.max_samples,
                    "min_per_pose": self._reg_cfg.min_samples_per_pose_bin,
                    "max_per_pose": self._reg_cfg.max_samples_per_pose_bin,
                    "required_pose_bins": list(self._reg_cfg.required_pose_bins),
                },
                "conditions": list(VALID_CONDITIONS),
                "counts": {
                    "enrolled_active": len(enrolled),
                    "known_probes": known_probes,
                    "unknown_probes": unknown_probes,
                    "mask_probes": mask_probes,
                    "glasses_probes": glasses_probes,
                    "total_probes": len(self._probes),
                },
            }

    def list_participants(self) -> dict[str, Any]:
        with self._lock:
            enrolled_rows: list[dict[str, Any]] = []
            if self._store is not None:
                active_codes = {r.user_code for r in self._store.active_templates()}
                latest_by_code: dict[str, dict[str, Any]] = {}
                for e in self._store.metadata_entries():
                    code = str(e["user_code"])
                    if code not in active_codes:
                        continue
                    if code not in latest_by_code or int(e["template_version"]) > int(latest_by_code[code]["template_version"]):
                        latest_by_code[code] = e
                for code in sorted(latest_by_code):
                    item = latest_by_code[code]
                    p_count = sum(1 for p in self._probes if p.get("expected_user_code") == code)
                    enrolled_rows.append(
                        {
                            "user_code": code,
                            "local_label": self._labels.get(code, code),
                            "template_version": item.get("template_version"),
                            "sample_count": item.get("sample_count"),
                            "created_at": item.get("created_at"),
                            "probe_count": p_count,
                        }
                    )
            unknown_count = sum(1 for p in self._probes if p.get("expected_user_code") is None)
            unknown_bursts = len({p["burst_id"] for p in self._probes if p.get("expected_user_code") is None})
            return {
                "participants": enrolled_rows,
                "unknown": {
                    "probe_count": unknown_count,
                    "burst_count": unknown_bursts,
                },
            }

    # ------------------------------------------------------------ registration
    def start_registration(
        self,
        *,
        user_code: str,
        local_label: str = "",
        consent_ref: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            self._require_ready()
            code = user_code.strip().upper()
            cref = consent_ref.strip() or f"eval-consent-{code.lower()}"
            self._grant_eval_consent(code, cref)

            clock_box = [datetime.now(timezone.utc)]
            assert self._detector is not None and self._embedder is not None and self._store is not None
            svc = RegistrationService(
                detector=_ClosestFaceDetector(self._detector),
                embedder=self._embedder,
                preprocessing=self._preproc,
                template_store=self._store,
                consent_registry=FileConsentRegistry(self._consent_path),
                config=self._reg_cfg,
                clock=lambda: clock_box[0],
                mode="webcam",
                demo_mode=True,
                model_sha256=self._model_sha,
            )
            session = svc.start_session(code, cref, "eval-operator")
            label = (local_label or code).strip()
            self._sessions[session.registration_id] = {
                "service": svc,
                "session": session,
                "local_label": label,
                "clock_box": clock_box,
            }
            return {
                "registration_id": session.registration_id,
                "user_code": session.user_code,
                "local_label": label,
                "state": session.state,
                "min_samples": self._reg_cfg.min_samples,
                "target_samples": self._reg_cfg.target_samples,
                "max_samples": self._reg_cfg.max_samples,
                "min_per_pose": self._reg_cfg.min_samples_per_pose_bin,
                "max_per_pose": self._reg_cfg.max_samples_per_pose_bin,
                "required_pose_bins": list(self._reg_cfg.required_pose_bins),
                "pose_bin_counts": session.pose_bin_counts,
            }

    def submit_registration_frame(self, *, registration_id: str, image_data_url: str) -> dict[str, Any]:
        with self._lock:
            self._require_ready()
            entry = self._sessions.get(registration_id)
            if entry is None:
                raise RegistrationError("Unknown or closed registration_id")
            svc: RegistrationService = entry["service"]
            session = entry["session"]
            frame = _decode_base64_image(image_data_url)
            ts = datetime.now(timezone.utc)
            entry["clock_box"][0] = ts

            frame_size = [int(frame.shape[1]), int(frame.shape[0])]
            assert self._detector is not None
            det = detect_faces(frame, self._detector, max_pixels=self._preproc.limits.max_pixels)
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
                "min_samples": self._reg_cfg.min_samples,
                "max_samples": self._reg_cfg.max_samples,
                "min_per_pose": min_per_pose,
                "max_per_pose": self._reg_cfg.max_samples_per_pose_bin,
                "covered_pose_bins": covered,
                "missing_pose_bins": missing,
                "pose_bin_counts": counts,
                "ready_to_finalize": len(missing) == 0 and res.accepted_count >= self._reg_cfg.min_samples,
                "face_box": face_box,
                "other_face_boxes": other_face_boxes,
                "closest_face_selected": closest_selected,
                "frame_size": frame_size,
                "live_pose": live_pose,
                "lighting": lighting,
                "face_covered": face_covered,
            }

    def finalize_registration(self, *, registration_id: str) -> dict[str, Any]:
        with self._lock:
            entry = self._sessions.get(registration_id)
            if entry is None:
                raise RegistrationError("Unknown or closed registration_id")
            entry["clock_box"][0] = datetime.now(timezone.utc)
            res = entry["service"].finalize(entry["session"])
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

    def verify_and_activate(self, *, registration_id: str, probe_data_urls: list[str]) -> dict[str, Any]:
        with self._lock:
            entry = self._sessions.get(registration_id)
            if entry is None:
                raise RegistrationError("Unknown or closed registration_id")
            if not probe_data_urls:
                raise RegistrationError("probe_data_urls is required")
            probe_frames = [_decode_base64_image(u) for u in probe_data_urls]
            entry["clock_box"][0] = datetime.now(timezone.utc)
            svc: RegistrationService = entry["service"]
            session = entry["session"]
            ver = svc.verify(session, probe_frames)
            if not ver.verified:
                return {
                    "verified": False,
                    "reason": ver.reason,
                    "self_similarity": round(ver.self_similarity, 4) if ver.self_similarity is not None else None,
                    "runner_up_similarity": round(ver.runner_up_similarity, 4) if ver.runner_up_similarity is not None else None,
                }
            receipt = svc.activate(session)
            self._labels[session.user_code] = entry["local_label"]
            self._save_labels()
            self._sessions.pop(registration_id, None)
            return {
                "verified": True,
                "user_code": session.user_code,
                "local_label": entry["local_label"],
                "self_similarity": round(ver.self_similarity, 4) if ver.self_similarity is not None else None,
                "runner_up_similarity": round(ver.runner_up_similarity, 4) if ver.runner_up_similarity is not None else None,
                "receipt": receipt.to_dict(),
            }

    def cancel_registration(self, *, registration_id: str) -> dict[str, Any]:
        with self._lock:
            entry = self._sessions.pop(registration_id, None)
            if entry is not None:
                entry["service"].cancel(entry["session"])
            return {"cancelled": True, "registration_id": registration_id}

    def remove_participant(self, *, user_code: str, delete_probes: bool = True) -> dict[str, Any]:
        with self._lock:
            self._require_ready()
            code = user_code.strip().upper()
            assert self._store is not None and self._detector is not None and self._embedder is not None
            if any(r.user_code == code for r in self._store.active_templates()):
                svc = RegistrationService(
                    detector=self._detector,
                    embedder=self._embedder,
                    preprocessing=self._preproc,
                    template_store=self._store,
                    config=self._reg_cfg,
                    mode="webcam",
                    demo_mode=True,
                    model_sha256=self._model_sha,
                )
                svc.withdraw(code, approval_ref="eval-studio-remove")
            self._labels.pop(code, None)
            self._save_labels()
            removed_probes = 0
            if delete_probes:
                before = len(self._probes)
                self._probes = [p for p in self._probes if p.get("expected_user_code") != code]
                removed_probes = before - len(self._probes)
                assert self._probe_store is not None
                self._probe_store.save(self._probes)
            return {"removed_user_code": code, "removed_probes": removed_probes}

    # ------------------------------------------------------------ live probe capture
    def capture_probe(
        self,
        *,
        image_data_url: str,
        expected_user_code: str | None,
        condition: str = "normal",
        burst_id: str | None = None,
    ) -> dict[str, Any]:
        """Run full pipeline on 1 live test frame, record latency + encrypted embedding, return live grade."""
        with self._lock:
            self._require_ready()
            cond = (condition or "normal").strip().lower()
            if cond not in VALID_CONDITIONS:
                raise ValueError(f"Unsupported condition: {cond!r}. Expected one of {VALID_CONDITIONS}")

            exp_code: str | None
            if expected_user_code is None or str(expected_user_code).strip().upper() in ("", "UNKNOWN", "NONE"):
                exp_code = None
            else:
                exp_code = str(expected_user_code).strip().upper()

            bid = (burst_id or f"burst-{uuid4().hex[:8]}").strip()
            frame = _decode_base64_image(image_data_url)
            frame_size = [int(frame.shape[1]), int(frame.shape[0])]

            assert self._detector is not None and self._embedder is not None and self._matcher is not None

            t_start = time.perf_counter()
            t0 = time.perf_counter()
            det = detect_faces(frame, self._detector, max_pixels=self._preproc.limits.max_pixels)

            face_box = None
            other_face_boxes: list[list[float]] = []
            closest_selected = False
            lighting = None
            face_covered = False
            quality_passed = False
            quality_reasons: tuple[str, ...] = ()
            align_ms: float | None = None
            emb_ms: float | None = None
            match_ms: float | None = None
            vec_list: list[float] | None = None
            detected_count = det.face_count

            live_status = "no_face"
            live_pred_code: str | None = None
            live_sim: float | None = None
            live_margin: float | None = None

            if det.status == DetectionStatus.NO_FACE or not det.faces:
                det_ms = (time.perf_counter() - t0) * 1000.0
                quality_reasons = ("no_face",)
            elif det.status not in (DetectionStatus.OK, DetectionStatus.MULTIPLE_FACES):
                det_ms = (time.perf_counter() - t0) * 1000.0
                live_status = "uncertain"
                quality_reasons = (det.reason or "invalid_image",)
            else:
                faces_sorted = sorted(
                    det.faces, key=lambda f: float(f.box[2]) * float(f.box[3]), reverse=True
                )
                primary = faces_sorted[0]
                face_box = [round(v, 1) for v in primary.box]
                other_face_boxes = [[round(v, 1) for v in f.box] for f in faces_sorted[1:]]
                closest_selected = len(faces_sorted) > 1

                q_rep = assess_quality(frame, primary, self._preproc.quality)
                det_ms = (time.perf_counter() - t0) * 1000.0
                lighting = _classify_lighting(q_rep.metrics, self._preproc)
                face_covered = "face_covered" in q_rep.reasons
                quality_passed = q_rep.passed
                quality_reasons = q_rep.reasons

                if not q_rep.passed:
                    live_status = "uncertain"
                else:
                    try:
                        t_a = time.perf_counter()
                        aligned = align_face(
                            frame, primary.landmarks, self._preproc.template, crop_size=self._preproc.crop_size
                        )
                        align_ms = (time.perf_counter() - t_a) * 1000.0

                        t_e = time.perf_counter()
                        emb = self._embedder.embed(aligned.image)
                        emb_ms = (time.perf_counter() - t_e) * 1000.0
                        vec_list = [round(float(v), 6) for v in emb.vector.tolist()]

                        t_m = time.perf_counter()
                        m = self._matcher.match_embedding(emb)
                        match_ms = (time.perf_counter() - t_m) * 1000.0

                        live_status = m.recognition_status
                        live_pred_code = m.user_code if m.recognition_status == "matched" else None
                        live_sim = round(float(m.similarity_score), 4) if m.similarity_score is not None else None
                        live_margin = round(float(m.margin), 4) if m.margin is not None else None
                    except (AlignmentError, EmbeddingError) as exc:
                        quality_passed = False
                        quality_reasons = (f"embed_error:{type(exc).__name__}",)
                        live_status = "uncertain"

            e2e_ms = (time.perf_counter() - t_start) * 1000.0

            probe_record: dict[str, Any] = {
                "probe_id": f"p-{uuid4().hex[:10]}",
                "burst_id": bid,
                "captured_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "expected_user_code": exp_code,
                "condition": cond,
                "face_count": 1 if detected_count >= 1 else 0,
                "raw_face_count": detected_count,
                "quality_passed": quality_passed,
                "quality_reasons": list(quality_reasons),
                "face_covered": face_covered,
                "vector": vec_list,
                "latency_ms": {
                    "detection": round(det_ms, 3),
                    "alignment": round(align_ms, 3) if align_ms is not None else None,
                    "embedding": round(emb_ms, 3) if emb_ms is not None else None,
                    "matching": round(match_ms, 3) if match_ms is not None else None,
                    "end_to_end": round(e2e_ms, 3),
                },
            }
            self._probes.append(probe_record)
            assert self._probe_store is not None
            self._probe_store.save(self._probes)

            # Live outcome label for instant classroom feedback
            if cond == "mask_covered":
                grade = "MASK_CAUGHT" if face_covered else "MASK_MISSED"
            elif not quality_passed:
                grade = "QUALITY_REJECTED"
            elif exp_code is None:
                if live_status == "unknown":
                    grade = "CORRECT_UNKNOWN_REJECT"
                elif live_status == "matched":
                    grade = "UNKNOWN_FALSE_ACCEPT"
                else:
                    grade = "UNCERTAIN"
            else:
                if live_status == "matched" and live_pred_code == exp_code:
                    grade = "CORRECT_MATCH"
                elif live_status == "matched":
                    grade = "WRONG_USER_ACCEPT"
                elif live_status == "uncertain":
                    grade = "UNCERTAIN"
                else:
                    grade = "FALSE_REJECT"

            return {
                "probe_id": probe_record["probe_id"],
                "burst_id": bid,
                "expected_user_code": exp_code,
                "condition": cond,
                "grade": grade,
                "recognition_status": live_status,
                "predicted_user_code": live_pred_code,
                "predicted_label": self._labels.get(live_pred_code, live_pred_code) if live_pred_code else None,
                "similarity_score": live_sim,
                "margin": live_margin,
                "quality_passed": quality_passed,
                "quality_reasons": list(quality_reasons),
                "face_covered": face_covered,
                "lighting": lighting,
                "face_box": face_box,
                "other_face_boxes": other_face_boxes,
                "closest_face_selected": closest_selected,
                "frame_size": frame_size,
                "latency_ms": probe_record["latency_ms"],
                "total_probes": len(self._probes),
            }

    def list_bursts(self) -> list[dict[str, Any]]:
        with self._lock:
            groups: dict[str, list[dict[str, Any]]] = {}
            for p in self._probes:
                groups.setdefault(str(p["burst_id"]), []).append(p)
            out: list[dict[str, Any]] = []
            for bid, items in groups.items():
                first = items[0]
                exp = first.get("expected_user_code")
                cond = first.get("condition", "normal")
                passed = sum(1 for x in items if x.get("quality_passed"))
                masked = sum(1 for x in items if x.get("face_covered"))
                out.append(
                    {
                        "burst_id": bid,
                        "expected_user_code": exp,
                        "local_label": self._labels.get(exp, exp) if exp else "UNKNOWN (Unregistered)",
                        "condition": cond,
                        "frame_count": len(items),
                        "quality_passed_count": passed,
                        "face_covered_count": masked,
                        "captured_at_utc": first.get("captured_at_utc"),
                    }
                )
            out.sort(key=lambda r: str(r.get("captured_at_utc") or ""), reverse=True)
            return out

    def delete_burst(self, *, burst_id: str) -> dict[str, Any]:
        with self._lock:
            before = len(self._probes)
            self._probes = [p for p in self._probes if p.get("burst_id") != burst_id]
            removed = before - len(self._probes)
            assert self._probe_store is not None
            self._probe_store.save(self._probes)
            return {"deleted_burst_id": burst_id, "removed_probes": removed}

    def clear_all_probes(self) -> dict[str, Any]:
        """Clear all recorded test probes while keeping all enrolled participants intact."""
        with self._lock:
            removed = len(self._probes)
            self._probes.clear()
            assert self._probe_store is not None
            self._probe_store.save(self._probes)
            return {"cleared": True, "removed_probes": removed}

    # ------------------------------------------------------------ live 1-to-N re-scoring & charts
    def _build_eval_bundle(self) -> dict[str, Any]:
        """Re-evaluate ALL stored probes against the FULL current active gallery (1-to-N)."""
        self._require_ready()
        assert self._store is not None and self._matcher is not None and self._embedder is not None

        spec: EmbeddingSpec = self._embedder.spec
        gallery = self._store.active_templates()
        active_codes = {rec.user_code for rec in gallery}

        # Separate mask_covered quality-gate probes from open-set identity probes
        id_probes: list[ProbeSample] = []
        id_raw: list[dict[str, Any]] = []
        mask_raw: list[dict[str, Any]] = []
        glasses_raw: list[dict[str, Any]] = []

        det_ms: list[float] = []
        align_ms: list[float] = []
        emb_ms: list[float] = []
        match_ms: list[float] = []
        e2e_ms: list[float] = []

        for p in self._probes:
            lat = p.get("latency_ms") or {}
            if lat.get("detection") is not None:
                det_ms.append(float(lat["detection"]))
            if lat.get("alignment") is not None:
                align_ms.append(float(lat["alignment"]))
            if lat.get("embedding") is not None:
                emb_ms.append(float(lat["embedding"]))
            if lat.get("matching") is not None:
                match_ms.append(float(lat["matching"]))
            if lat.get("end_to_end") is not None:
                e2e_ms.append(float(lat["end_to_end"]))

            cond = str(p.get("condition", "normal"))
            if cond == "mask_covered":
                mask_raw.append(p)
                continue
            if cond == "glasses":
                glasses_raw.append(p)

            exp = p.get("expected_user_code")
            # If a user was later removed from gallery, skip stale known probes unless still enrolled
            if exp is not None and exp not in active_codes:
                continue

            vec_raw = p.get("vector")
            emb_obj = None
            if vec_raw is not None:
                vec = np.asarray(vec_raw, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vec = vec / norm
                    emb_obj = Embedding(vector=vec, spec=spec)

            id_raw.append(p)
            id_probes.append(
                ProbeSample(
                    probe_id=str(p["probe_id"]),
                    expected_user_code=exp,
                    embedding=emb_obj,
                    quality_passed=bool(p.get("quality_passed")),
                    quality_score=1.0 if p.get("quality_passed") else 0.0,
                    face_count=int(p.get("face_count", 1)),
                    condition=cond,
                )
            )

        # Pairwise trials & ROC/FAR/FRR across full current gallery
        trials = build_pairwise_trials(id_probes, gallery)
        op_point = evaluate_pairwise(trials, self._policy.accept_threshold)
        roc_curve = compute_roc_curve(trials)
        thr_curve = compute_threshold_curve(trials)
        roc_auc = compute_roc_auc(roc_curve)

        # Full open-set 1:N identification against current active gallery
        id_report = evaluate_identification(
            self._matcher,
            id_probes,
            split="evaluation",
            model_version=spec.model_version,
            protocol_only=False,
        )

        # Per-participant anonymized summary (U001..U010 + UNKNOWN)
        per_part: dict[str, dict[str, Any]] = {}
        for probe in id_probes:
            key = probe.expected_user_code or "UNKNOWN"
            slot = per_part.setdefault(
                key,
                {
                    "participant_id": key,
                    "type": "enrolled" if probe.expected_user_code else "unknown",
                    "probes": 0,
                    "correct": 0,
                    "wrong_accept": 0,
                    "uncertain": 0,
                    "quality_rejected": 0,
                },
            )
            slot["probes"] += 1
            if not probe.quality_passed or probe.embedding is None or probe.face_count != 1:
                slot["quality_rejected"] += 1
                slot["uncertain"] += 1
                continue
            m = self._matcher.match_embedding(probe.embedding)
            if probe.expected_user_code is None:
                if m.recognition_status == "unknown":
                    slot["correct"] += 1
                elif m.recognition_status == "matched":
                    slot["wrong_accept"] += 1
                else:
                    slot["uncertain"] += 1
            else:
                if m.recognition_status == "matched" and m.user_code == probe.expected_user_code:
                    slot["correct"] += 1
                elif m.recognition_status == "matched":
                    slot["wrong_accept"] += 1
                elif m.recognition_status == "uncertain":
                    slot["uncertain"] += 1

        per_participant_rows: list[dict[str, Any]] = []
        for key in sorted(per_part.keys(), key=lambda k: (k == "UNKNOWN", k)):
            r = per_part[key]
            r["accuracy"] = round(r["correct"] / r["probes"], 4) if r["probes"] > 0 else None
            per_participant_rows.append(r)

        latency_profile = {
            "protocol_only": False,
            "runs": len(e2e_ms),
            "hardware": hardware_metadata(runtime="cpu"),
            "stages": {
                "detection": summarize_latencies(det_ms).to_dict(),
                "alignment": summarize_latencies(align_ms).to_dict(),
                "embedding": summarize_latencies(emb_ms).to_dict(),
                "matching": summarize_latencies(match_ms).to_dict(),
                "end_to_end": summarize_latencies(e2e_ms).to_dict(),
            },
        }

        # Mask vs. Glasses quality gate summary
        unmasked_non_glasses = [p for p in id_raw if p.get("condition") != "glasses" and p.get("face_count", 0) >= 1]
        mask_glasses = {
            "unmasked": {
                "frames": len(unmasked_non_glasses),
                "flagged_face_covered": sum(1 for p in unmasked_non_glasses if p.get("face_covered")),
                "false_positive_rate": (
                    round(sum(1 for p in unmasked_non_glasses if p.get("face_covered")) / len(unmasked_non_glasses), 4)
                    if unmasked_non_glasses else None
                ),
            },
            "glasses": {
                "frames": len(glasses_raw),
                "flagged_face_covered": sum(1 for p in glasses_raw if p.get("face_covered")),
                "false_positive_rate": (
                    round(sum(1 for p in glasses_raw if p.get("face_covered")) / len(glasses_raw), 4)
                    if glasses_raw else None
                ),
            },
            "mask_covered": {
                "frames": len(mask_raw),
                "flagged_face_covered": sum(1 for p in mask_raw if p.get("face_covered")),
                "detection_rate": (
                    round(sum(1 for p in mask_raw if p.get("face_covered")) / len(mask_raw), 4)
                    if mask_raw else None
                ),
            },
        }

        charts_svg = {
            "roc_curve": render_roc_svg(
                roc_curve,
                operating_point=op_point,
                split="evaluation",
                model_version=spec.model_version,
                protocol_only=False,
            ),
            "far_frr_vs_threshold": render_far_frr_svg(
                thr_curve,
                accept_threshold=self._policy.accept_threshold,
                reject_threshold=self._policy.reject_threshold,
                split="evaluation",
                model_version=spec.model_version,
                protocol_only=False,
            ),
            "open_set_breakdown": render_open_set_svg(id_report),
            "stage_latency": render_latency_svg(latency_profile),
        }

        report_json = {
            "protocol_only": False,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": f"yolov11n-face-finetuned + {spec.model_version}",
            "enrolled_participants": len(gallery),
            "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
            "operating_point": op_point.to_dict(),
            "identification": id_report.to_dict(),
            "latency": latency_profile,
            "mask_glasses_gate": mask_glasses,
            "per_participant": per_participant_rows,
        }

        return {
            "report": report_json,
            "charts_svg": charts_svg,
            "trials": trials,
            "operating_point_obj": op_point,
            "identification_obj": id_report,
            "latency_profile": latency_profile,
        }

    def eval_summary(self) -> dict[str, Any]:
        with self._lock:
            bundle = self._build_eval_bundle()
            return {
                "report": bundle["report"],
                "charts_svg": bundle["charts_svg"],
            }

    def export_paper_bundle(self, *, png_data_urls: Mapping[str, str] | None = None) -> dict[str, Any]:
        """Export sanitized SVGs, optional 2x PNGs, eval_report.json, and paper-ready CSVs."""
        with self._lock:
            bundle = self._build_eval_bundle()
            out_dir = self._export_dir
            charts_dir = out_dir / "charts"
            charts_dir.mkdir(parents=True, exist_ok=True)

            # 1. Vector SVGs
            svg_files = write_evaluation_charts(
                charts_dir,
                trials=bundle["trials"],
                operating_point=bundle["operating_point_obj"],
                identification=bundle["identification_obj"],
                latency_profile=bundle["latency_profile"],
                accept_threshold=self._policy.accept_threshold,
                reject_threshold=self._policy.reject_threshold,
            )

            # 2. High-res PNGs (rendered cleanly on browser 2x canvas and sent in request)
            png_files: list[str] = []
            if png_data_urls:
                for name in _ALLOWED_CHART_NAMES:
                    data_url = png_data_urls.get(name)
                    if not isinstance(data_url, str) or not data_url.strip():
                        continue
                    raw_b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
                    try:
                        raw_bytes = base64.b64decode(raw_b64)
                    except Exception:
                        continue
                    if not raw_bytes.startswith(_PNG_MAGIC):
                        continue
                    png_path = charts_dir / f"{name}.png"
                    png_path.write_bytes(raw_bytes)
                    png_files.append(f"charts/{name}.png")

            # 3. Sanitized eval_report.json (strictly anonymized: zero names/images/embeddings)
            report_data = dict(bundle["report"])
            report_data["exported_files"] = [f"charts/{f}" for f in svg_files] + png_files
            (out_dir / "eval_report.json").write_text(
                json.dumps(report_data, indent=2), encoding="utf-8"
            )

            # 4. Paper-ready CSV tables
            self._write_csv_tables(out_dir, report_data)

            return {
                "export_dir": str(out_dir),
                "svg_files": [f"charts/{f}" for f in svg_files],
                "png_files": png_files,
                "json_file": "eval_report.json",
                "csv_files": [
                    "summary_metrics.csv",
                    "condition_breakdown.csv",
                    "latency_breakdown.csv",
                    "per_participant.csv",
                    "mask_glasses_gate.csv",
                ],
            }

    @staticmethod
    def _write_csv_tables(out_dir: Path, report: Mapping[str, Any]) -> None:
        ident = report["identification"]
        op = report["operating_point"]
        rates = ident["rates"]
        den = ident["denominators"]
        cnt = ident["counts"]

        # 1. summary_metrics.csv
        summary_rows = [
            ("enrolled_participants", report["enrolled_participants"]),
            ("total_probes", den["total_probes"]),
            ("known_probes", den["known_probes"]),
            ("unknown_probes", den["unknown_probes"]),
            ("roc_auc", report["roc_auc"]),
            ("accept_threshold", op["threshold"]),
            ("genuine_trials", op["genuine_trials"]),
            ("impostor_trials", op["impostor_trials"]),
            ("far", op["far"]),
            ("frr", op["frr"]),
            ("identification_accuracy", rates["identification_accuracy"]),
            ("unknown_detection_rate", rates["unknown_detection_rate"]),
            ("wrong_user_accept_rate", rates["wrong_user_accept_rate"]),
            ("unknown_false_accept_rate", rates["unknown_false_accept_rate"]),
            ("ambiguity_rate", rates["ambiguity_rate"]),
            ("quality_rejection_rate", rates["quality_rejection_rate"]),
            ("correct_known_matches", cnt["correct_known_matches"]),
            ("unknown_correct_rejects", cnt["unknown_correct_rejects"]),
            ("wrong_user_accepts", cnt["wrong_user_accepts"]),
            ("unknown_false_accepts", cnt["unknown_false_accepts"]),
            ("uncertain_count", cnt["uncertain"]),
        ]
        with open(out_dir / "summary_metrics.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["metric", "value"])
            w.writerows(summary_rows)

        # 2. condition_breakdown.csv
        with open(out_dir / "condition_breakdown.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["condition", "total", "known", "unknown", "correct_known", "unknown_reject", "uncertain", "identification_accuracy", "unknown_detection_rate"])
            for cond, st in sorted((ident.get("by_condition") or {}).items()):
                w.writerow([
                    cond, st["total"], st["known"], st["unknown"], st["correct_known"],
                    st["unknown_reject"], st["uncertain"], st["identification_accuracy"], st["unknown_detection_rate"],
                ])

        # 3. latency_breakdown.csv
        with open(out_dir / "latency_breakdown.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["stage", "count", "mean_ms", "p50_ms", "p95_ms", "max_ms"])
            for stage, st in (report["latency"].get("stages") or {}).items():
                w.writerow([stage, st["count"], st["mean_ms"], st["p50_ms"], st["p95_ms"], st["max_ms"]])

        # 4. per_participant.csv (anonymized IDs only: U001..U010, UNKNOWN)
        with open(out_dir / "per_participant.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["participant_id", "type", "probes", "correct", "wrong_accept", "uncertain", "quality_rejected", "accuracy"])
            for row in report.get("per_participant") or []:
                w.writerow([
                    row["participant_id"], row["type"], row["probes"], row["correct"],
                    row["wrong_accept"], row["uncertain"], row["quality_rejected"], row["accuracy"],
                ])

        # 5. mask_glasses_gate.csv
        mg = report.get("mask_glasses_gate") or {}
        with open(out_dir / "mask_glasses_gate.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["category", "frames", "flagged_face_covered", "rate"])
            for cat in ("unmasked", "glasses", "mask_covered"):
                row = mg.get(cat) or {}
                rate_val = row.get("detection_rate") if cat == "mask_covered" else row.get("false_positive_rate")
                w.writerow([cat, row.get("frames", 0), row.get("flagged_face_covered", 0), rate_val])

    def purge_biometrics(self) -> dict[str, Any]:
        """RA 10173 1-click purge: wipe all temporary templates, probe embeddings, labels, and key."""
        with self._lock:
            self._sessions.clear()
            self._probes.clear()
            self._labels.clear()
            if self._root.is_dir():
                for child in list(self._root.iterdir()):
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        try:
                            child.unlink()
                        except OSError:
                            pass
            # Re-initialize clean empty encrypted store ready for any future session
            self._init_storage_and_engine()
            return {
                "purged": True,
                "runtime_dir": str(self._root),
                "export_dir_preserved": str(self._export_dir),
            }


def create_eval_server(
    host: str = "127.0.0.1",
    port: int = 8768,
    *,
    runtime: EvalRuntime | None = None,
) -> ThreadingHTTPServer:
    """Create a loopback HTTP server serving the Evaluation Studio UI and API."""
    rt = runtime or EvalRuntime()
    html_bytes = STATIC_HTML.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
            raw = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length > 20 * 1024 * 1024:
                raise ValueError("Request body exceeds 20 MB limit")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path in ("/", "/index.html"):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html_bytes)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(html_bytes)
                    return
                if path == "/api/status":
                    self._send_json(HTTPStatus.OK, rt.status())
                    return
                if path == "/api/participants":
                    self._send_json(HTTPStatus.OK, rt.list_participants())
                    return
                if path == "/api/probes/bursts":
                    self._send_json(HTTPStatus.OK, {"bursts": rt.list_bursts()})
                    return
                if path == "/api/eval/summary":
                    self._send_json(HTTPStatus.OK, rt.eval_summary())
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/api/register/start":
                    res = rt.start_registration(
                        user_code=str(body.get("user_code") or ""),
                        local_label=str(body.get("local_label") or ""),
                        consent_ref=str(body.get("consent_ref") or ""),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/register/frame":
                    res = rt.submit_registration_frame(
                        registration_id=str(body.get("registration_id") or ""),
                        image_data_url=str(body.get("image_data_url") or ""),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/register/finalize":
                    res = rt.finalize_registration(registration_id=str(body.get("registration_id") or ""))
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/register/verify_and_activate":
                    urls = body.get("probe_data_urls")
                    if not isinstance(urls, list):
                        raise ValueError("probe_data_urls must be a list")
                    res = rt.verify_and_activate(
                        registration_id=str(body.get("registration_id") or ""),
                        probe_data_urls=[str(u) for u in urls],
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/register/cancel":
                    res = rt.cancel_registration(registration_id=str(body.get("registration_id") or ""))
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/participant/remove":
                    res = rt.remove_participant(
                        user_code=str(body.get("user_code") or ""),
                        delete_probes=bool(body.get("delete_probes", True)),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/probe/capture":
                    res = rt.capture_probe(
                        image_data_url=str(body.get("image_data_url") or ""),
                        expected_user_code=body.get("expected_user_code"),
                        condition=str(body.get("condition") or "normal"),
                        burst_id=body.get("burst_id"),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/probes/delete_burst":
                    res = rt.delete_burst(burst_id=str(body.get("burst_id") or ""))
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/probes/clear_all":
                    res = rt.clear_all_probes()
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/eval/export":
                    pngs = body.get("png_data_urls")
                    res = rt.export_paper_bundle(png_data_urls=pngs if isinstance(pngs, dict) else None)
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/eval/purge":
                    res = rt.purge_biometrics()
                    self._send_json(HTTPStatus.OK, res)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except (RegistrationError, ValueError, RuntimeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # pragma: no cover
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})

    return ThreadingHTTPServer((host, int(port)), Handler)
