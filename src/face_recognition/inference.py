"""Task-bound real-time recognition pipeline service (Phase 7).

Connects capture -> detection -> quality -> alignment -> embedding -> matching ->
FACE observation emission through `Outbox` and `BackendPort`.

Guarantees:
- Entry tasks only (`direction == "entry"`), bound to exact `correlation_id`,
  `trigger_event_id`, `gate_id`, and `lane_id`.
- Exactly one FACE observation per completed task/encounter (repeated task
  polling never emits a duplicate event).
- Monotonic timers measure local processing duration; UTC capture timestamps
  are preserved unchanged across retries.
- Subject/frame state is cleared on new task or camera reconnect; a camera
  transport outage marks the lane degraded and abandons the task without
  fabricating face counts or similarity scores.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import time
from typing import Any, Callable, Mapping

import cv2
import numpy as np

from .alignment import AlignmentError, align_face
from .backend_client import BackendPort, MockFacePort
from .capture import (
    CameraConfig,
    CameraDisconnectedError,
    CaptureError,
    FrameSource,
    SyntheticFrameSource,
    load_cameras_config,
)
from .detection import DetectionStatus, FaceDetection, FaceDetector, assess_quality, detect_faces
from .embeddings import Embedder, EmbeddingError, FakeEmbedder
from .events import EventValidationError, build_face_event, parse_utc, validate_task
from .matching import FaceMatcher, FrameEvidence, RecognitionPolicy
from .outbox import Outbox
from .preprocessing import PreprocessingConfig
from .synthetic import correlation_uuid, event_uuid, template_uuid, user_uuid
from .templates import InMemoryTemplateStore, TemplateRecord


@dataclass(frozen=True)
class TaskOutcome:
    """Sanitized non-biometric result of processing one assigned entry task."""

    correlation_id: str
    lane_id: str
    status: str  # submitted | already_completed | expired | camera_degraded | no_camera_for_lane | invalid_task
    recognition_status: str | None = None
    event_id: str | None = None
    frames_processed: int = 0
    frames_dropped: int = 0
    processing_duration_ms: float = 0.0
    degraded: bool = False
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "correlation_id": self.correlation_id,
            "lane_id": self.lane_id,
            "status": self.status,
            "recognition_status": self.recognition_status,
            "event_id": self.event_id,
            "frames_processed": self.frames_processed,
            "frames_dropped": self.frames_dropped,
            "processing_duration_ms": round(self.processing_duration_ms, 3),
            "degraded": self.degraded,
            "reason": self.reason,
        }


class RecognitionPipeline:
    """Task-bound recognition service shared by `__main__.py` and `scripts/run_recognition.py`."""

    def __init__(
        self,
        *,
        producer_id: str,
        detector: FaceDetector,
        embedder: Embedder,
        preprocessing: PreprocessingConfig,
        matcher: FaceMatcher,
        backend: BackendPort,
        outbox: Outbox,
        sources_by_lane: Mapping[str, FrameSource],
        cameras_by_lane: Mapping[str, CameraConfig] | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        monotonic: Callable[[], float] = time.monotonic,
        max_reconnect_attempts: int = 1,
    ):
        self._producer_id = producer_id
        self._detector = detector
        self._embedder = embedder
        self._preprocessing = preprocessing
        self._matcher = matcher
        self._backend = backend
        self._outbox = outbox
        self._sources = dict(sources_by_lane)
        self._cameras = dict(cameras_by_lane or {})
        self._clock = clock
        self._monotonic = monotonic
        self._max_reconnect_attempts = max(0, int(max_reconnect_attempts))
        self._completed_correlations: set[str] = set()
        self._degraded_lanes: set[str] = set()

    @property
    def degraded_lanes(self) -> frozenset[str]:
        return frozenset(self._degraded_lanes)

    def _frame_to_evidence(self, image_bgr: np.ndarray) -> FrameEvidence:
        det = detect_faces(
            image_bgr,
            self._detector,
            max_pixels=self._preprocessing.limits.max_pixels,
        )
        if det.status == DetectionStatus.NO_FACE:
            return FrameEvidence(face_count=0, reason="no_face")
        if det.status == DetectionStatus.MULTIPLE_FACES:
            return FrameEvidence(face_count=det.face_count, reason="multiple_faces")
        if det.status != DetectionStatus.OK:
            return FrameEvidence(face_count=1, quality_passed=False, reason=det.reason or "invalid_image")

        face = det.faces[0]
        quality = assess_quality(image_bgr, face, self._preprocessing.quality)
        if not quality.passed:
            return FrameEvidence(
                face_count=1,
                quality_passed=False,
                reason=",".join(quality.reasons),
            )

        try:
            aligned = align_face(
                image_bgr,
                face.landmarks,
                self._preprocessing.template,
                crop_size=self._preprocessing.crop_size,
            )
            embedding = self._embedder.embed(aligned.image)
            return FrameEvidence(
                face_count=1,
                embedding=embedding,
                quality_passed=True,
                quality_score=float(face.score),
            )
        except (AlignmentError, EmbeddingError) as exc:
            return FrameEvidence(
                face_count=1,
                quality_passed=False,
                reason=f"embedding_error:{type(exc).__name__}",
            )

    def process_task(self, task: dict) -> TaskOutcome:
        """Process one assigned entry task and emit at most one FACE observation."""
        t0 = float(self._monotonic())
        try:
            validate_task(task)
        except EventValidationError as exc:
            return TaskOutcome(
                correlation_id=str(task.get("correlation_id", "")),
                lane_id=str(task.get("lane_id", "")),
                status="invalid_task",
                processing_duration_ms=max(0.0, (float(self._monotonic()) - t0) * 1000.0),
                reason=str(exc),
            )

        corr_id = task["correlation_id"]
        lane_id = task["lane_id"]
        deadline = parse_utc(task["expires_at"])

        if corr_id in self._completed_correlations:
            return TaskOutcome(
                correlation_id=corr_id,
                lane_id=lane_id,
                status="already_completed",
                processing_duration_ms=max(0.0, (float(self._monotonic()) - t0) * 1000.0),
            )

        if self._clock().astimezone(timezone.utc) >= deadline:
            return TaskOutcome(
                correlation_id=corr_id,
                lane_id=lane_id,
                status="expired",
                processing_duration_ms=max(0.0, (float(self._monotonic()) - t0) * 1000.0),
                reason="expired_before_capture",
            )

        source = self._sources.get(lane_id)
        if source is None:
            return TaskOutcome(
                correlation_id=corr_id,
                lane_id=lane_id,
                status="no_camera_for_lane",
                processing_duration_ms=max(0.0, (float(self._monotonic()) - t0) * 1000.0),
                reason=f"no_source_for_{lane_id}",
            )

        # Clear any stale buffered frames before starting a fresh task.
        source.reset_buffer()
        cam_cfg = self._cameras.get(lane_id)
        budget = self._matcher.policy.frame_budget
        dropped_before = source.dropped_frames

        evidence: list[FrameEvidence] = []
        occurred_at: datetime | None = None
        reconnects_used = 0

        while len(evidence) < budget:
            if self._clock().astimezone(timezone.utc) >= deadline:
                return TaskOutcome(
                    correlation_id=corr_id,
                    lane_id=lane_id,
                    status="expired",
                    frames_processed=len(evidence),
                    frames_dropped=max(0, source.dropped_frames - dropped_before),
                    processing_duration_ms=max(0.0, (float(self._monotonic()) - t0) * 1000.0),
                    reason="expired_during_capture",
                )

            try:
                frame = source.read_frame()
            except CameraDisconnectedError:
                # Clear partial subject/track state on disconnect; never fabricate a FACE event.
                evidence.clear()
                occurred_at = None
                self._degraded_lanes.add(lane_id)
                if reconnects_used >= self._max_reconnect_attempts or not source.reconnect():
                    return TaskOutcome(
                        correlation_id=corr_id,
                        lane_id=lane_id,
                        status="camera_degraded",
                        frames_processed=0,
                        frames_dropped=max(0, source.dropped_frames - dropped_before),
                        processing_duration_ms=max(0.0, (float(self._monotonic()) - t0) * 1000.0),
                        degraded=True,
                        reason="camera_disconnected",
                    )
                reconnects_used += 1
                source.reset_buffer()
                continue
            except CaptureError as exc:
                self._degraded_lanes.add(lane_id)
                return TaskOutcome(
                    correlation_id=corr_id,
                    lane_id=lane_id,
                    status="camera_degraded",
                    frames_processed=len(evidence),
                    frames_dropped=max(0, source.dropped_frames - dropped_before),
                    processing_duration_ms=max(0.0, (float(self._monotonic()) - t0) * 1000.0),
                    degraded=True,
                    reason=str(exc),
                )

            if frame is None:
                break

            # Healthy frame received -> lane is no longer degraded.
            self._degraded_lanes.discard(lane_id)
            img = cam_cfg.capture_region.apply(frame.image_bgr) if (cam_cfg and cam_cfg.capture_region) else frame.image_bgr
            if occurred_at is None:
                occurred_at = frame.captured_at_utc
            evidence.append(self._frame_to_evidence(img))

        if self._clock().astimezone(timezone.utc) >= deadline:
            return TaskOutcome(
                correlation_id=corr_id,
                lane_id=lane_id,
                status="expired",
                frames_processed=len(evidence),
                frames_dropped=max(0, source.dropped_frames - dropped_before),
                processing_duration_ms=max(0.0, (float(self._monotonic()) - t0) * 1000.0),
                reason="expired_before_emit",
            )

        match_result = self._matcher.match_frames(evidence)
        duration_ms = max(0.0, (float(self._monotonic()) - t0) * 1000.0)
        event_time = occurred_at or self._clock().astimezone(timezone.utc)

        event = build_face_event(
            task=task,
            producer_id=self._producer_id,
            recognition_status=match_result.recognition_status,
            face_count=match_result.face_count,
            model_version=match_result.model_version or self._embedder.spec.model_version,
            threshold_config_version=self._matcher.policy.threshold_config_version,
            occurred_at=event_time,
            similarity_score=match_result.similarity_score,
            user_id=match_result.user_id,
            face_template_id=match_result.face_template_id,
            processing_duration_ms=round(duration_ms, 3),
        )
        self._outbox.enqueue(event, deadline=deadline)
        self._outbox.flush()
        self._completed_correlations.add(corr_id)

        return TaskOutcome(
            correlation_id=corr_id,
            lane_id=lane_id,
            status="submitted",
            recognition_status=match_result.recognition_status,
            event_id=event["event_id"],
            frames_processed=len(evidence),
            frames_dropped=max(0, source.dropped_frames - dropped_before),
            processing_duration_ms=duration_ms,
            degraded=(lane_id in self._degraded_lanes),
            reason=match_result.reason,
        )

    def poll_and_process_once(self) -> list[TaskOutcome]:
        """Poll assigned tasks from BackendPort and process each independently."""
        tasks = self._backend.assigned_tasks()
        return [self.process_task(task) for task in tasks]


# ------------------------------------------------------- synthetic demo runner
def _synthetic_frame(seed: int = 0, size: int = 240) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((size, size, 3), 128, dtype=np.uint8)
    noise = rng.integers(-45, 46, size=(size, size, 3), dtype=np.int16)
    img = np.clip(base.astype(np.int16) + noise, 25, 230).astype(np.uint8)
    for k in range(30, size - 30, 14):
        cv2.line(img, (k, 30), (k, size - 30), (60, 180, 120), 1)
        cv2.line(img, (30, k), (size - 30, k), (180, 80, 160), 1)
    return img


def _frontal_detection() -> FaceDetection:
    lm = np.array(
        [[92.0, 96.0], [148.0, 96.0], [120.0, 124.0], [98.0, 152.0], [142.0, 152.0]],
        dtype=np.float32,
    )
    return FaceDetection(box=(60.0, 56.0, 120.0, 132.0), landmarks=lm, score=0.98)


class _DemoDetector:
    def detect(self, image_bgr: np.ndarray):
        return (_frontal_detection(),)


class _DemoEmbedder:
    def __init__(self, user_code: str, base: FakeEmbedder):
        self._user_code = user_code
        self._base = base
        self._n = 0

    @property
    def spec(self):
        return self._base.spec

    def embed(self, aligned_bgr: np.ndarray):
        self._n += 1
        return self._base.synthetic_embedding(self._user_code, sample=50 + self._n, noise=0.2)

    def embed_batch(self, aligned_bgrs):
        return [self.embed(x) for x in aligned_bgrs]


def run_synthetic_demo(config: Mapping[str, Any]) -> dict[str, Any]:
    """Run one complete synthetic mock recognition cycle (no weights, camera, or network)."""
    producer_id = str(config.get("device_id") or "face-entry-01")
    preproc = PreprocessingConfig.from_config(config)
    policy = RecognitionPolicy.from_config(config)
    cameras = load_cameras_config(config)

    now = datetime(2026, 11, 24, 2, 15, 0, tzinfo=timezone.utc)
    clock = lambda: now

    base_embedder = FakeEmbedder(preprocessing_version=preproc.version)
    store = InMemoryTemplateStore(base_embedder.spec)
    for n in range(1, 8):
        code = f"U{n:03d}"
        store.activate(
            TemplateRecord(
                template_id=template_uuid(n),
                user_id=user_uuid(n),
                user_code=code,
                version=1,
                spec=base_embedder.spec,
                vector=base_embedder.synthetic_embedding(code, sample=0).vector,
                source_image_ids=(f"{code}-synth-0",),
                approval_ref="synthetic-fixture",
                source_kind="synthetic",
                operation_id=f"demo-op-{code}",
                created_at=now,
            )
        )

    task = {
        "correlation_id": correlation_uuid(7),
        "trigger_event_id": event_uuid(7),
        "gate_id": "gate-north",
        "lane_id": "lane-car-in",
        "direction": "entry",
        "expires_at": (now + timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    backend = MockFacePort(producer_id, [task], clock)
    outbox = Outbox(backend, clock)
    matcher = FaceMatcher(store, policy, spec=base_embedder.spec)
    frames = [_synthetic_frame(seed=i + 1) for i in range(policy.frame_budget)]
    source = SyntheticFrameSource(
        lane_id="lane-car-in",
        camera_alias="camera-entry-car",
        items=frames,
        clock=clock,
    )

    pipeline = RecognitionPipeline(
        producer_id=producer_id,
        detector=_DemoDetector(),
        embedder=_DemoEmbedder("U007", base_embedder),
        preprocessing=preproc,
        matcher=matcher,
        backend=backend,
        outbox=outbox,
        sources_by_lane={"lane-car-in": source},
        cameras_by_lane=cameras,
        clock=clock,
    )
    outcomes = pipeline.poll_and_process_once()
    return {
        "backend_mode": "mock",
        "producer_id": producer_id,
        "outcomes": [o.to_dict() for o in outcomes],
        "delivered": len(outbox.delivered),
        "pending": outbox.pending(),
        "accepted_by_mock": backend.accepted_count,
    }
