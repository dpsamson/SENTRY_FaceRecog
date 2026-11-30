"""SENTRY Face Service worker for Backend Contract 1.1.0.

Connects to the SENTRY backend dev server (`http://127.0.0.1:8765` by default) using
`BACKEND_BASE_URL`, `BACKEND_DEVICE_KEY`, and `PRODUCER_ID` (from `.env` or environment):
  - Sends `POST /api/v1/devices/heartbeats` every 60 s
  - Polls `GET /api/v1/face-service/work` every `poll_after_seconds` (~2 s) and submits
    `R4FaceObservation` to `POST /api/v1/lanes/events`
  - Polls `GET /api/v1/face-service/enrollments` and reports mock enrollment lifecycle
    (`processing` -> `completed` with `template_id: "mock-..."`)

Never prints or logs `BACKEND_DEVICE_KEY`, images, or biometric embeddings.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

from face_recognition.backend_v1 import (
    EnrollmentTask,
    FaceWorkItem,
    SentryBackendV1Client,
    build_r4_face_observation,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def _handle_work_item_synthetic(
    client: SentryBackendV1Client,
    item: FaceWorkItem,
    *,
    model_id: str,
    model_version: str,
) -> None:
    payload = build_r4_face_observation(
        work_item=item,
        source_id=client.producer_id,
        match_status="NO_MATCH",
        model_id=model_id,
        model_version=model_version,
        subject_ref=None,
        score=None,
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
    p = argparse.ArgumentParser(description="SENTRY Face Service worker (Backend Contract 1.1.0).")
    p.add_argument("--base-url", default=None, help="Backend base URL (default: BACKEND_BASE_URL or http://127.0.0.1:8765)")
    p.add_argument("--producer-id", default=None, help="Device producer_id (default: PRODUCER_ID or demo-face-cam-01)")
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

    client = SentryBackendV1Client(
        base_url=base_url,
        device_key=device_key,
        producer_id=producer_id,
        mock_mode=True,
    )
    print(f"Starting SENTRY Face Worker ({client})", flush=True)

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
                _handle_work_item_synthetic(
                    client, item, model_id=args.model_id, model_version=args.model_version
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


if __name__ == "__main__":
    raise SystemExit(main())
