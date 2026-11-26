"""Unit tests for Phase 7 real-time task-bound capture and recognition pipeline."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pytest

from face_recognition.backend_client import MockFacePort
from face_recognition.capture import (
    CaptureRegion,
    SyntheticFrameSource,
    load_cameras_config,
)
from face_recognition.detection import FaceDetection
from face_recognition.embeddings import Embedding, EmbeddingSpec, FakeEmbedder
from face_recognition.inference import RecognitionPipeline
from face_recognition.matching import FaceMatcher, RecognitionPolicy
from face_recognition.outbox import Outbox
from face_recognition.preprocessing import PreprocessingConfig
from face_recognition.synthetic import correlation_uuid, event_uuid, template_uuid, user_uuid
from face_recognition.templates import InMemoryTemplateStore, TemplateRecord
from face_recognition.utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
ENTRY_CONFIG = REPO_ROOT / "configs" / "entry.example.yaml"
START = datetime(2026, 11, 24, 2, 15, 0, tzinfo=timezone.utc)


def _good_frame(seed: int = 0, size: int = 240) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((size, size, 3), 128, dtype=np.uint8)
    noise = rng.integers(-45, 46, size=(size, size, 3), dtype=np.int16)
    img = np.clip(base.astype(np.int16) + noise, 25, 230).astype(np.uint8)
    for k in range(30, size - 30, 14):
        cv2.line(img, (k, 30), (k, size - 30), (60, 180, 120), 1)
        cv2.line(img, (30, k), (size - 30, k), (180, 80, 160), 1)
    return img


def _det(offset_x: float = 0.0) -> FaceDetection:
    lm = np.array(
        [
            [92.0 + offset_x, 96.0],
            [148.0 + offset_x, 96.0],
            [120.0 + offset_x, 124.0],
            [98.0 + offset_x, 152.0],
            [142.0 + offset_x, 152.0],
        ],
        dtype=np.float32,
    )
    return FaceDetection(box=(60.0 + offset_x, 56.0, 120.0, 132.0), landmarks=lm, score=0.98)


class TagDetector:
    """Inspects pixel (0,0) blue channel to decide how many faces to return."""

    def detect(self, image_bgr: np.ndarray) -> Sequence[FaceDetection]:
        tag = int(image_bgr[0, 0, 0])
        if tag == 0:
            return ()
        if tag == 2:
            return (_det(-10.0), _det(10.0))
        return (_det(),)


def _tagged_frame(user_tag: int, face_tag: int = 1, seed: int = 1) -> np.ndarray:
    img = _good_frame(seed=seed)
    img[0, 0, 0] = face_tag  # face count tag for TagDetector
    img[0, 0, 1] = user_tag  # identity tag for TagEmbedder
    return img


class TagEmbedder:
    """Returns a deterministic embedding based on the frame's pixel tag or fixed user."""

    def __init__(self, base: FakeEmbedder, user_code: str = "U007"):
        self._base = base
        self._user_code = user_code
        self._n = 0

    @property
    def spec(self) -> EmbeddingSpec:
        return self._base.spec

    def embed(self, aligned_bgr: np.ndarray) -> Embedding:
        self._n += 1
        return self._base.synthetic_embedding(self._user_code, sample=20 + self._n, noise=0.15)

    def embed_batch(self, aligned_bgrs: Sequence[np.ndarray]) -> list[Embedding]:
        return [self.embed(x) for x in aligned_bgrs]


class MutableClock:
    def __init__(self, start: datetime = START):
        self.now = start
        self.mono = 100.0

    def __call__(self) -> datetime:
        return self.now

    def monotonic(self) -> float:
        self.mono += 0.01
        return self.mono

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def _make_task(n: int, lane: str = "lane-car-in", expires_offset_s: int = 60) -> dict:
    return {
        "correlation_id": correlation_uuid(n),
        "trigger_event_id": event_uuid(n),
        "gate_id": "gate-north",
        "lane_id": lane,
        "direction": "entry",
        "expires_at": (START + timedelta(seconds=expires_offset_s)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


@pytest.fixture
def env():
    cfg = load_config(ENTRY_CONFIG)
    preproc = PreprocessingConfig.from_config(cfg)
    policy = RecognitionPolicy.from_config(cfg)
    cameras = load_cameras_config(cfg)
    base = FakeEmbedder(preprocessing_version=preproc.version)
    store = InMemoryTemplateStore(base.spec)
    for n in range(1, 8):
        code = f"U{n:03d}"
        store.activate(
            TemplateRecord(
                template_id=template_uuid(n),
                user_id=user_uuid(n),
                user_code=code,
                version=1,
                spec=base.spec,
                vector=base.synthetic_embedding(code, sample=0).vector,
                source_image_ids=(f"{code}-0",),
                approval_ref="synthetic-fixture",
                source_kind="synthetic",
                operation_id=f"op-{code}",
                created_at=START,
            )
        )
    matcher = FaceMatcher(store, policy, spec=base.spec)
    return cfg, preproc, policy, cameras, base, store, matcher


def test_bounded_buffer_drops_oldest_and_capture_region_crops():
    clock = MutableClock()
    region = CaptureRegion(x=10, y=20, width=100, height=80)
    src = SyntheticFrameSource(
        lane_id="lane-car-in",
        camera_alias="cam-car",
        clock=clock,
        monotonic=clock.monotonic,
        max_buffer_frames=2,
        capture_region=region,
    )
    for i in range(4):
        src.buffer_frame(_good_frame(seed=i))
    assert src.dropped_frames == 2  # 4 pushed into maxlen=2 -> 2 dropped
    f1 = src.read_frame()
    assert f1 is not None and f1.image_bgr.shape == (80, 100, 3)
    assert "array" not in repr(f1).lower()


def test_disconnect_reconnect_clears_partial_state_and_unrecoverable_degrades(env):
    _, preproc, policy, cameras, base, _, matcher = env
    clock = MutableClock()
    task = _make_task(7)
    backend = MockFacePort("face-entry-01", [task], clock)
    outbox = Outbox(backend, clock)

    # Disconnect after 1 frame, then reconnect succeeds with 2 clean frames -> emits 1 matched event
    src = SyntheticFrameSource(
        lane_id="lane-car-in",
        camera_alias="camera-entry-car",
        items=[_tagged_frame(7, 1, 1), "disconnect", _tagged_frame(7, 1, 2), _tagged_frame(7, 1, 3)],
        clock=clock,
        monotonic=clock.monotonic,
        reconnect_succeeds=True,
    )
    pipe = RecognitionPipeline(
        producer_id="face-entry-01",
        detector=TagDetector(),
        embedder=TagEmbedder(base, "U007"),
        preprocessing=preproc,
        matcher=matcher,
        backend=backend,
        outbox=outbox,
        sources_by_lane={"lane-car-in": src},
        cameras_by_lane=cameras,
        clock=clock,
        monotonic=clock.monotonic,
    )
    outcomes = pipe.poll_and_process_once()
    assert len(outcomes) == 1
    assert outcomes[0].status == "submitted"
    assert outcomes[0].recognition_status == "matched"
    assert outcomes[0].frames_processed == 2  # pre-disconnect frame was cleared!
    assert src.reconnect_count == 1
    assert "lane-car-in" not in pipe.degraded_lanes
    assert backend.accepted_count == 1

    # Unrecoverable disconnect -> marks lane degraded and emits ZERO fabricated events
    task2 = _make_task(8)
    backend2 = MockFacePort("face-entry-01", [task2], clock)
    outbox2 = Outbox(backend2, clock)
    bad_src = SyntheticFrameSource(
        lane_id="lane-car-in",
        camera_alias="camera-entry-car",
        items=["disconnect"],
        clock=clock,
        monotonic=clock.monotonic,
        reconnect_succeeds=False,
    )
    pipe2 = RecognitionPipeline(
        producer_id="face-entry-01",
        detector=TagDetector(),
        embedder=TagEmbedder(base, "U007"),
        preprocessing=preproc,
        matcher=matcher,
        backend=backend2,
        outbox=outbox2,
        sources_by_lane={"lane-car-in": bad_src},
        cameras_by_lane=cameras,
        clock=clock,
        monotonic=clock.monotonic,
    )
    out2 = pipe2.poll_and_process_once()[0]
    assert out2.status == "camera_degraded" and out2.degraded is True
    assert out2.event_id is None
    assert "lane-car-in" in pipe2.degraded_lanes
    assert backend2.accepted_count == 0


def test_repeated_task_polling_emits_exactly_one_event(env):
    _, preproc, _, cameras, base, _, matcher = env
    clock = MutableClock()
    task = _make_task(7)
    backend = MockFacePort("face-entry-01", [task], clock)
    outbox = Outbox(backend, clock)
    src = SyntheticFrameSource(
        lane_id="lane-car-in",
        camera_alias="camera-entry-car",
        items=[_tagged_frame(7, 1, i) for i in range(6)],
        clock=clock,
        monotonic=clock.monotonic,
    )
    pipe = RecognitionPipeline(
        producer_id="face-entry-01",
        detector=TagDetector(),
        embedder=TagEmbedder(base, "U007"),
        preprocessing=preproc,
        matcher=matcher,
        backend=backend,
        outbox=outbox,
        sources_by_lane={"lane-car-in": src},
        cameras_by_lane=cameras,
        clock=clock,
        monotonic=clock.monotonic,
    )
    first = pipe.poll_and_process_once()[0]
    second = pipe.poll_and_process_once()[0]
    assert first.status == "submitted" and first.recognition_status == "matched"
    assert second.status == "already_completed"
    assert backend.accepted_count == 1


def test_interleaved_lanes_stay_isolated_and_no_multiple_faces_handled(env):
    _, preproc, _, cameras, base, _, matcher = env
    clock = MutableClock()
    t_car = _make_task(7, lane="lane-car-in")
    t_moto = _make_task(2, lane="lane-moto-in")
    backend = MockFacePort("face-entry-01", [t_car, t_moto], clock)
    outbox = Outbox(backend, clock)

    # Car lane has 2 faces (multiple_faces); moto lane has 0 faces (no_face)
    src_car = SyntheticFrameSource(
        lane_id="lane-car-in",
        camera_alias="camera-entry-car",
        items=[_tagged_frame(7, face_tag=2, seed=1), _tagged_frame(7, face_tag=2, seed=2)],
        clock=clock,
        monotonic=clock.monotonic,
    )
    src_moto = SyntheticFrameSource(
        lane_id="lane-moto-in",
        camera_alias="camera-entry-moto",
        items=[_tagged_frame(2, face_tag=0, seed=3), _tagged_frame(2, face_tag=0, seed=4)],
        clock=clock,
        monotonic=clock.monotonic,
    )
    pipe = RecognitionPipeline(
        producer_id="face-entry-01",
        detector=TagDetector(),
        embedder=TagEmbedder(base, "U007"),
        preprocessing=preproc,
        matcher=matcher,
        backend=backend,
        outbox=outbox,
        sources_by_lane={"lane-car-in": src_car, "lane-moto-in": src_moto},
        cameras_by_lane=cameras,
        clock=clock,
        monotonic=clock.monotonic,
    )
    outcomes = pipe.poll_and_process_once()
    by_lane = {o.lane_id: o for o in outcomes}
    assert by_lane["lane-car-in"].recognition_status == "multiple_faces"
    assert by_lane["lane-moto-in"].recognition_status == "no_face"
    assert backend.accepted_count == 2


def test_expired_and_non_entry_tasks_emit_no_events(env):
    _, preproc, _, cameras, base, _, matcher = env
    clock = MutableClock()
    expired_task = _make_task(7, expires_offset_s=10)
    backend = MockFacePort("face-entry-01", [expired_task], clock)
    outbox = Outbox(backend, clock)
    src = SyntheticFrameSource(
        lane_id="lane-car-in",
        camera_alias="camera-entry-car",
        items=[_tagged_frame(7, 1, 1)],
        clock=clock,
        monotonic=clock.monotonic,
    )
    pipe = RecognitionPipeline(
        producer_id="face-entry-01",
        detector=TagDetector(),
        embedder=TagEmbedder(base, "U007"),
        preprocessing=preproc,
        matcher=matcher,
        backend=backend,
        outbox=outbox,
        sources_by_lane={"lane-car-in": src},
        cameras_by_lane=cameras,
        clock=clock,
        monotonic=clock.monotonic,
    )
    clock.advance(20)  # past deadline
    out_exp = pipe.poll_and_process_once()[0]
    assert out_exp.status == "expired" and out_exp.event_id is None
    assert backend.accepted_count == 0

    # Exit direction task is refused
    exit_task = {**_make_task(9), "direction": "exit"}
    out_exit = pipe.process_task(exit_task)
    assert out_exit.status == "invalid_task"
    assert backend.accepted_count == 0


def test_run_recognition_script_delegates_cleanly(capsys):
    script = REPO_ROOT / "scripts" / "run_recognition.py"
    spec = importlib.util.spec_from_file_location("run_recognition_cli", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    rc = mod.main(["--config", str(ENTRY_CONFIG), "--backend-mode", "mock"])
    assert rc == 0
    lines = capsys.readouterr().out.splitlines()
    assert "mock mode ready" in lines[0]
    payload = json.loads("\n".join(lines[1:]))
    assert payload["delivered"] == 1
    assert payload["outcomes"][0]["recognition_status"] == "matched"
