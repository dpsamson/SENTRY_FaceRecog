"""SENTRY Face Service worker for Backend Contract 1.1.0.

Connects to the SENTRY backend dev server (`http://127.0.0.1:8765` by default) using
`BACKEND_BASE_URL`, `BACKEND_DEVICE_KEY`, and `PRODUCER_ID` (from `.env` or environment):
  - Sends `POST /api/v1/devices/heartbeats` every 60 s
  - Polls `GET /api/v1/face-service/work` every `poll_after_seconds` (~2 s), captures a
    live frame from the configured Hikvision IP camera (RTSP or ISAPI), runs YOLOv11-face
    + ArcFace against the local encrypted template store (selecting the closest face),
    and submits `R4FaceObservation` to `POST /api/v1/lanes/events`
  - Polls `GET /api/v1/face-service/enrollments` and reports mock enrollment lifecycle
    (`processing` -> `completed` with `template_id: "mock-..."`)

Use `--camera-mode synthetic` to smoke-test against the backend without a camera.
Never prints or logs `BACKEND_DEVICE_KEY`, `HIKVISION_PASS`, images, or embeddings.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

from face_recognition.alignment import AlignmentError, align_face
from face_recognition.backend_v1 import (
    EnrollmentTask,
    FaceWorkItem,
    SentryBackendV1Client,
    build_r4_face_observation,
)
from face_recognition.capture import CameraDisconnectedError, CaptureError
from face_recognition.detection import DetectionStatus, assess_quality, create_detector, detect_faces
from face_recognition.embeddings import EmbeddingError
from face_recognition.hikvision import HikvisionConfig, create_hikvision_source
from face_recognition.matching import FaceMatcher, RecognitionPolicy
from face_recognition.preprocessing import PreprocessingConfig
from face_recognition.template_store import LocalProtectedTemplateStore, generate_store_key, load_key_from_ref
from face_recognition.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "entry.example.yaml"


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def _default_live_store_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / ".local" / "share"))
    return base / "SENTRY_Face_Demo"


class _LiveIpCameraPipeline:
    """Runs YOLOv11-face + ArcFace on fresh Hikvision IP camera frames."""

    def __init__(self, config_path: Path, hik_cfg: HikvisionConfig):
        from face_recognition.arcface_onnx import create_embedder

        cfg = load_config(config_path)
        self._preproc = PreprocessingConfig.from_config(cfg)
        self._policy = RecognitionPolicy.from_config(cfg)
        self._detector = create_detector(cfg)
        self._embedder = create_embedder(cfg)
        self._model_version = self._embedder.spec.model_version

        store_root = Path(os.environ.get("PRIVATE_TEMPLATE_ROOT", "").strip() or (_default_live_store_dir() / "live_store"))
        key_ref = os.environ.get("TEMPLATE_STORE_KEY_REF", "").strip()
        if key_ref:
            key = load_key_from_ref(key_ref)
        else:
            key_file = _default_live_store_dir() / "store.key"
            key_file.parent.mkdir(parents=True, exist_ok=True)
            if key_file.is_file():
                key = load_key_from_ref(f"file:{key_file}")
            else:
                key = generate_store_key()
                key_file.write_text(key.hex(), encoding="utf-8")

        self._store = LocalProtectedTemplateStore(
            store_root,
            spec=self._embedder.spec,
            key=key,
            demo_mode=True,
            model_sha256=str((cfg.get("model") or {}).get("sha256") or ""),
        )
        self._matcher = FaceMatcher(self._store, self._policy, spec=self._embedder.spec)
        self._source = create_hikvision_source(hik_cfg)

    def recognize_once(self) -> tuple[str, str | None, float | None]:
        """Return `(internal_status, subject_ref, similarity_score)` from the latest IP frame."""
        captured = self._source.read_frame()
        if captured is None:
            return "no_face", None, None
        frame = captured.image_bgr
        det = detect_faces(frame, self._detector, max_pixels=self._preproc.limits.max_pixels)
        if det.status == DetectionStatus.NO_FACE or not det.faces:
            return "no_face", None, None
        # Closest face by largest bounding-box area (w * h)
        face = max(det.faces, key=lambda f: float(f.box[2]) * float(f.box[3]))
        q_rep = assess_quality(frame, face, self._preproc.quality)
        if not q_rep.passed:
            return "uncertain", None, None
        try:
            aligned = align_face(
                frame, face.landmarks, self._preproc.template, crop_size=self._preproc.crop_size
            )
            emb = self._embedder.embed(aligned.image)
            res = self._matcher.match_embedding(emb)
        except (AlignmentError, EmbeddingError):
            return "uncertain", None, None
        # Contract 1.2.1: MATCH must carry the exact enrollment template_id (never user_id or user_code).
        if res.recognition_status == "matched" and res.face_template_id:
            return "matched", res.face_template_id, res.similarity_score
        if res.recognition_status == "matched":
            return "uncertain", None, None
        return res.recognition_status, None, res.similarity_score

    def close(self) -> None:
        self._source.close()


def _submit_work_observation(
    client: SentryBackendV1Client,
    item: FaceWorkItem,
    *,
    internal_status: str,
    subject_ref: str | None,
    score: float | None,
    model_id: str,
    model_version: str,
) -> None:
    payload = build_r4_face_observation(
        work_item=item,
        source_id=client.producer_id,
        match_status=internal_status,
        model_id=model_id,
        model_version=model_version,
        subject_ref=subject_ref,
        score=score,
        mock_mode=client.mock_mode,
    )
    resp = client.submit_face_observation(payload)
    if resp.ok:
        print(
            f"[work] attempt={item.attempt_id} -> {payload['match_status']} "
            f"(http={resp.status_code}, req={resp.request_id})",
            flush=True,
        )
    elif resp.is_uncertain_503:
        print(
            f"[work] attempt={item.attempt_id} -> 503 SERVICE_UNAVAILABLE "
            f"(uncertain outcome; will re-read work list, req={resp.request_id})",
            file=sys.stderr,
            flush=True,
        )
    else:
        print(
            f"[work] attempt={item.attempt_id} -> error={resp.error_code} "
            f"detail={resp.detail_code} (http={resp.status_code}, req={resp.request_id})",
            file=sys.stderr,
            flush=True,
        )


def _handle_enrollment_mock(client: SentryBackendV1Client, task: EnrollmentTask) -> None:
    if task.state not in ("pending", "requested", "queued", "processing"):
        return
    r1 = client.submit_enrollment_result(task.enrollment_id, status="processing")
    if not r1.ok and r1.detail_code != "ENROLLMENT_ALREADY_COMPLETED":
        print(
            f"[enroll] id={task.enrollment_id} processing failed: "
            f"error={r1.error_code} detail={r1.detail_code} (req={r1.request_id})",
            file=sys.stderr,
            flush=True,
        )
        return
    mock_tid = f"mock-{uuid4().hex[:12]}"
    r2 = client.submit_enrollment_result(
        task.enrollment_id,
        status="completed",
        template_id=mock_tid,
        template_version="1",
    )
    if r2.ok:
        print(
            f"[enroll] id={task.enrollment_id} -> completed template_id={mock_tid} "
            f"(req={r2.request_id})",
            flush=True,
        )
    else:
        print(
            f"[enroll] id={task.enrollment_id} completed failed: "
            f"error={r2.error_code} detail={r2.detail_code} (req={r2.request_id})",
            file=sys.stderr,
            flush=True,
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SENTRY Face Service worker (Backend Contract 1.1.0 + Hikvision IP Cam).")
    p.add_argument("--base-url", default=None, help="Backend base URL (default: BACKEND_BASE_URL or http://127.0.0.1:8765)")
    p.add_argument("--producer-id", default=None, help="Device producer_id (default: PRODUCER_ID or demo-face-cam-01)")
    p.add_argument("--camera-mode", choices=["auto", "ip_camera", "synthetic"], default="auto", help="Frame source mode")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="Entry config YAML path")
    p.add_argument("--model-id", default="yolov11n-face-arcface", help="Model ID reported in R4FaceObservation")
    p.add_argument("--model-version", default="buffalo_l-w600k_r50-1", help="Model version (<= 40 chars)")
    p.add_argument("--heartbeat-interval", type=float, default=60.0, help="Seconds between heartbeats (default: 60)")
    p.add_argument("--once", action="store_true", help="Run a single heartbeat + poll pass and exit")
    return p


def main(argv: list[str] | None = None) -> int:
    _load_dotenv(ROOT / ".env")
    args = build_parser().parse_args(argv)

    base_url = args.base_url or os.environ.get("BACKEND_BASE_URL", "http://127.0.0.1:8765")
    producer_id = args.producer_id or os.environ.get("PRODUCER_ID", "demo-face-cam-01")
    device_key = os.environ.get("BACKEND_DEVICE_KEY", "").strip()
    if not device_key:
        print(
            "ERROR: BACKEND_DEVICE_KEY is not set. Put it in .env or environment (never commit it).",
            file=sys.stderr,
        )
        return 2

    live_pipeline: _LiveIpCameraPipeline | None = None
    hik_cfg = HikvisionConfig.from_env()
    if args.camera_mode == "ip_camera":
        live_pipeline = _LiveIpCameraPipeline(Path(args.config), hik_cfg)
        print(f"Camera source: Hikvision {hik_cfg.transport.upper()} ({hik_cfg.redacted_url})", flush=True)
    elif args.camera_mode == "auto" and hik_cfg.is_configured:
        try:
            live_pipeline = _LiveIpCameraPipeline(Path(args.config), hik_cfg)
            print(f"Camera source: Hikvision {hik_cfg.transport.upper()} ({hik_cfg.redacted_url})", flush=True)
        except Exception as exc:
            print(f"WARN: Hikvision live pipeline unavailable ({exc}); falling back to synthetic mode.", file=sys.stderr, flush=True)

    client = SentryBackendV1Client(
        base_url=base_url,
        device_key=device_key,
        producer_id=producer_id,
        mock_mode=True,
    )
    print(f"Starting SENTRY Face Worker ({client}, live_camera={live_pipeline is not None})", flush=True)

    seen_attempts: set[str] = set()
    last_hb = 0.0
    try:
        while True:
            now = time.monotonic()
            if now - last_hb >= args.heartbeat_interval:
                hb = client.send_heartbeat(status="online", model_version=args.model_version)
                last_hb = now
                if hb.ok:
                    print(f"[hb] ok (http={hb.status_code}, req={hb.request_id})", flush=True)
                else:
                    print(
                        f"[hb] error={hb.error_code} detail={hb.detail_code} "
                        f"(http={hb.status_code}, req={hb.request_id})",
                        file=sys.stderr,
                        flush=True,
                    )

            work_items, poll_s, work_resp = client.poll_work()
            if not work_resp.ok:
                print(
                    f"[work-poll] error={work_resp.error_code} "
                    f"(http={work_resp.status_code}, req={work_resp.request_id})",
                    file=sys.stderr,
                    flush=True,
                )
            for item in work_items:
                if item.attempt_id in seen_attempts:
                    continue
                if live_pipeline is not None:
                    try:
                        st, subj, sc = live_pipeline.recognize_once()
                    except (CameraDisconnectedError, CaptureError) as exc:
                        print(f"[camera] frame capture failed: {exc}", file=sys.stderr, flush=True)
                        st, subj, sc = "no_face", None, None
                else:
                    st, subj, sc = "no_face", None, None
                _submit_work_observation(
                    client,
                    item,
                    internal_status=st,
                    subject_ref=subj,
                    score=sc,
                    model_id=args.model_id,
                    model_version=args.model_version,
                )
                seen_attempts.add(item.attempt_id)

            enroll_items, enroll_poll_s, enroll_resp = client.poll_enrollments()
            if not enroll_resp.ok:
                print(
                    f"[enroll-poll] error={enroll_resp.error_code} "
                    f"(http={enroll_resp.status_code}, req={enroll_resp.request_id})",
                    file=sys.stderr,
                    flush=True,
                )
            for task in enroll_items:
                _handle_enrollment_mock(client, task)

            if args.once:
                return 0
            time.sleep(min(poll_s, enroll_poll_s))
    except KeyboardInterrupt:
        print("\nWorker stopped cleanly.", flush=True)
        return 0
    finally:
        if live_pipeline is not None:
            live_pipeline.close()


if __name__ == "__main__":
    raise SystemExit(main())
