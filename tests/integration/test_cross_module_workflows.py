"""Phase 9 cross-module mock integration tests (T01, T02, T04, T05, T22, T26, T27, T29, T32).

Composes the real Phase 3-8 face recognition pipeline (`RecognitionPipeline`,
`FaceMatcher`, `Outbox`, `InMemoryTemplateStore`) with `MockSentryOrchestrator`.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pytest

from face_recognition.capture import SyntheticFrameSource, load_cameras_config
from face_recognition.detection import FaceDetection
from face_recognition.embeddings import Embedding, EmbeddingSpec, FakeEmbedder
from face_recognition.inference import RecognitionPipeline
from face_recognition.matching import FaceMatcher, RecognitionPolicy
from face_recognition.outbox import Outbox
from face_recognition.preprocessing import PreprocessingConfig
from face_recognition.synthetic import template_uuid, user_uuid
from face_recognition.templates import InMemoryTemplateStore, TemplateRecord
from face_recognition.utils import load_config

from tests.integration.mock_sentry import MockSentryOrchestrator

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


def _det(dx: float = 0.0) -> FaceDetection:
    lm = np.array(
        [[92.0 + dx, 96.0], [148.0 + dx, 96.0], [120.0 + dx, 124.0], [98.0 + dx, 152.0], [142.0 + dx, 152.0]],
        dtype=np.float32,
    )
    return FaceDetection(box=(60.0 + dx, 56.0, 120.0, 132.0), landmarks=lm, score=0.98)


def _frame_for(user_num: int, face_count: int = 1, seed: int = 1) -> np.ndarray:
    img = _good_frame(seed=seed)
    img[0, 0, 0] = face_count
    img[0, 0, 1] = user_num
    return img


class IntegrationDetector:
    """Reads face_count from pixel (0,0,0) and propagates user tag via crop."""

    def detect(self, image_bgr: np.ndarray) -> Sequence[FaceDetection]:
        fc = int(image_bgr[0, 0, 0])
        if fc == 0:
            return ()
        if fc >= 2:
            return (_det(-10.0), _det(10.0))
        return (_det(),)


class LaneAwareEmbedder:
    """Embedder whose active synthetic identity can be switched per test step."""

    def __init__(self, base: FakeEmbedder):
        self._base = base
        self.user_code = "U001"
        self._n = 0

    @property
    def spec(self) -> EmbeddingSpec:
        return self._base.spec

    def embed(self, aligned_bgr: np.ndarray) -> Embedding:
        self._n += 1
        return self._base.synthetic_embedding(self.user_code, sample=40 + self._n, noise=0.15)

    def embed_batch(self, aligned_bgrs: Sequence[np.ndarray]) -> list[Embedding]:
        return [self.embed(x) for x in aligned_bgrs]


class MutableClock:
    def __init__(self, start: datetime = START):
        self.now = start
        self.mono = 10.0

    def __call__(self) -> datetime:
        return self.now

    def monotonic(self) -> float:
        self.mono += 0.01
        return self.mono

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def stack():
    cfg = load_config(ENTRY_CONFIG)
    preproc = PreprocessingConfig.from_config(cfg)
    policy = RecognitionPolicy.from_config(cfg)
    cameras = load_cameras_config(cfg)
    clock = MutableClock()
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
    orch = MockSentryOrchestrator("face-entry-01", clock)
    outbox = Outbox(orch, clock)
    embedder = LaneAwareEmbedder(base)
    car_src = SyntheticFrameSource(
        lane_id="lane-car-in", camera_alias="camera-entry-car", clock=clock, monotonic=clock.monotonic
    )
    moto_src = SyntheticFrameSource(
        lane_id="lane-moto-in", camera_alias="camera-entry-moto", clock=clock, monotonic=clock.monotonic
    )
    pipe = RecognitionPipeline(
        producer_id="face-entry-01",
        detector=IntegrationDetector(),
        embedder=embedder,
        preprocessing=preproc,
        matcher=matcher,
        backend=orch,
        outbox=outbox,
        sources_by_lane={"lane-car-in": car_src, "lane-moto-in": moto_src},
        cameras_by_lane=cameras,
        clock=clock,
        monotonic=clock.monotonic,
    )
    return orch, pipe, store, embedder, car_src, moto_src, clock


def test_t01_car_entry_exit_and_passage_boundary(stack):
    orch, pipe, _, embedder, car_src, _, _ = stack
    embedder.user_code = "U001"
    for i in range(3):
        car_src.push_item(_frame_for(1, 1, seed=i))

    task = orch.initiate_entry("V001")
    out = pipe.poll_and_process_once()[0]
    assert out.status == "submitted" and out.recognition_status == "matched"
    # Receipt alone does NOT create a visit
    assert orch.visits == []

    decision, reason = orch.evaluate_entry_decision(task["correlation_id"])
    assert decision == "allowed" and reason is None
    # Backend decision alone STILL does NOT create a visit before independent passage
    assert orch.visits == []

    visit = orch.commit_passage_entry(task["correlation_id"], "passage-entry-1")
    assert visit is not None and visit.user_code == "U001" and visit.vehicle_code == "V001"
    # Replay of passage creates no duplicate visit
    orch.commit_passage_entry(task["correlation_id"], "passage-entry-1")
    assert len(orch.visits) == 1

    # Car exit dispatches NO face task
    before_tasks = len(orch.assigned_tasks())
    exit_att = orch.initiate_exit("V001")
    assert len(orch.assigned_tasks()) == before_tasks  # no new face task
    assert exit_att.decision == "allowed"
    assert orch.commit_passage_exit(exit_att.correlation_id, "passage-exit-1")
    assert orch.active_visit_for_user("U001") is None


def test_t04_motorcycle_rfid_entry_and_exit_no_face(stack):
    orch, pipe, _, embedder, _, moto_src, _ = stack
    embedder.user_code = "U004"
    for i in range(3):
        moto_src.push_item(_frame_for(4, 1, seed=i))

    task = orch.initiate_entry("V004")
    assert task["lane_id"] == "lane-moto-in"
    out = pipe.poll_and_process_once()[0]
    assert out.status == "submitted" and out.recognition_status == "matched"
    assert orch.attempts[task["correlation_id"]].face_event["data"]["trigger_event_id"] == task["trigger_event_id"]

    assert orch.evaluate_entry_decision(task["correlation_id"]) == ("allowed", None)
    assert orch.commit_passage_entry(task["correlation_id"], "p-moto-in-1") is not None

    # Motorcycle exit dispatches NO face task
    tasks_before = len(orch.assigned_tasks())
    exit_att = orch.initiate_exit("V004")
    assert len(orch.assigned_tasks()) == tasks_before
    assert orch.commit_passage_exit(exit_att.correlation_id, "p-moto-out-1")


def test_t22_u007_v007_then_v008_one_identity_two_histories_and_overlap_refused(stack):
    orch, pipe, _, embedder, car_src, _, _ = stack
    embedder.user_code = "U007"

    # 1. U007 enters with V007
    for i in range(3):
        car_src.push_item(_frame_for(7, 1, seed=i))
    t_v7 = orch.initiate_entry("V007")
    pipe.poll_and_process_once()
    assert orch.evaluate_entry_decision(t_v7["correlation_id"]) == ("allowed", None)
    assert orch.commit_passage_entry(t_v7["correlation_id"], "p-v7-in") is not None

    # 2. Overlapping U007 entry with V008 while V007 is still inside -> REFUSED
    for i in range(3):
        car_src.push_item(_frame_for(7, 1, seed=10 + i))
    t_overlap = orch.initiate_entry("V008")
    pipe.poll_and_process_once()
    assert orch.evaluate_entry_decision(t_overlap["correlation_id"]) == ("denied", "OVERLAPPING_VISIT")
    assert orch.attempt_guard_override(t_overlap["correlation_id"]) is False
    assert orch.commit_passage_entry(t_overlap["correlation_id"], "p-v8-overlap") is None

    # 3. U007 exits with V007, then enters cleanly with V008 using the same U007 face identity
    ex_v7 = orch.initiate_exit("V007")
    assert orch.commit_passage_exit(ex_v7.correlation_id, "p-v7-out")

    for i in range(3):
        car_src.push_item(_frame_for(7, 1, seed=20 + i))
    t_v8 = orch.initiate_entry("V008")
    pipe.poll_and_process_once()
    assert orch.evaluate_entry_decision(t_v8["correlation_id"]) == ("allowed", None)
    assert orch.commit_passage_entry(t_v8["correlation_id"], "p-v8-in") is not None

    # Same U007 identity, two separate vehicle histories
    e7 = orch.attempts[t_v7["correlation_id"]].face_event
    e8 = orch.attempts[t_v8["correlation_id"]].face_event
    assert e7["data"]["user_id"] == e8["data"]["user_id"] == user_uuid(7)
    assert e7["correlation_id"] != e8["correlation_id"]
    assert len(orch.visits_for_vehicle("V007")) == 1
    assert len(orch.visits_for_vehicle("V008")) == 1


def test_t05_plate_and_rfid_mismatch_hard_denied_no_override(stack):
    orch, pipe, _, embedder, car_src, moto_src, _ = stack

    # Car plate V001 (U001) + face U002 -> hard denial IDENTITY_MISMATCH
    embedder.user_code = "U002"
    for i in range(3):
        car_src.push_item(_frame_for(2, 1, seed=i))
    t_car = orch.initiate_entry("V001")
    pipe.poll_and_process_once()
    assert orch.evaluate_entry_decision(t_car["correlation_id"]) == ("denied", "IDENTITY_MISMATCH")
    assert orch.attempt_guard_override(t_car["correlation_id"]) is False
    assert orch.commit_passage_entry(t_car["correlation_id"], "p-car-bad") is None

    # Moto RFID V004 (U004) + face U005 -> hard denial IDENTITY_MISMATCH
    embedder.user_code = "U005"
    for i in range(3):
        moto_src.push_item(_frame_for(5, 1, seed=i))
    t_moto = orch.initiate_entry("V004")
    pipe.poll_and_process_once()
    assert orch.evaluate_entry_decision(t_moto["correlation_id"]) == ("denied", "IDENTITY_MISMATCH")
    assert orch.attempt_guard_override(t_moto["correlation_id"]) is False
    assert orch.visits == []


def test_t02_t26_unknown_and_multiple_faces_go_to_review_no_visit(stack):
    orch, pipe, _, embedder, car_src, moto_src, _ = stack

    # Unknown person (U099) on car lane
    embedder.user_code = "U099"
    for i in range(3):
        car_src.push_item(_frame_for(99, 1, seed=i))
    t_unk = orch.initiate_entry("V002")

    # Multiple faces on moto lane
    for i in range(2):
        moto_src.push_item(_frame_for(5, face_count=2, seed=10 + i))
    t_multi = orch.initiate_entry("V005")

    pipe.poll_and_process_once()
    assert orch.attempts[t_unk["correlation_id"]].face_event["data"]["user_id"] is None
    assert orch.attempts[t_multi["correlation_id"]].face_event["data"]["user_id"] is None
    assert orch.evaluate_entry_decision(t_unk["correlation_id"]) == ("review_required", "FACE_UNKNOWN")
    assert orch.evaluate_entry_decision(t_multi["correlation_id"]) == ("review_required", "FACE_MULTIPLE_FACES")
    assert orch.commit_passage_entry(t_unk["correlation_id"], "p-unk") is None
    assert orch.commit_passage_entry(t_multi["correlation_id"], "p-multi") is None
    assert orch.visits == []


def test_t27_t29_simultaneous_lanes_and_expired_attempt(stack):
    orch, pipe, _, embedder, car_src, moto_src, clock = stack

    # Simultaneous car + moto attempts: car has U001, moto has no face -> isolated per lane
    embedder.user_code = "U001"
    for i in range(3):
        car_src.push_item(_frame_for(1, 1, seed=i))
    for i in range(2):
        moto_src.push_item(_frame_for(4, face_count=0, seed=10 + i))

    t_car = orch.initiate_entry("V001")
    t_moto = orch.initiate_entry("V004")
    outcomes = {o.lane_id: o for o in pipe.poll_and_process_once()}
    assert outcomes["lane-car-in"].recognition_status == "matched"
    assert outcomes["lane-moto-in"].recognition_status == "no_face"
    assert orch.evaluate_entry_decision(t_car["correlation_id"]) == ("allowed", None)
    assert orch.evaluate_entry_decision(t_moto["correlation_id"]) == ("review_required", "FACE_NO_FACE")

    # Expired attempt emits no event and creates no visit
    t_exp = orch.initiate_entry("V003", ttl_seconds=10)
    clock.advance(20)
    out_exp = [o for o in pipe.poll_and_process_once() if o.correlation_id == t_exp["correlation_id"]][0]
    assert out_exp.status == "expired"
    assert orch.attempts[t_exp["correlation_id"]].face_event is None


def test_t32_withdrawal_blocks_matching_and_entry(stack):
    orch, pipe, store, embedder, car_src, _, _ = stack
    store.revoke_user("U003")
    orch.withdrawn_users.add("U003")

    embedder.user_code = "U003"
    for i in range(3):
        car_src.push_item(_frame_for(3, 1, seed=i))
    t_w = orch.initiate_entry("V003")
    out = pipe.poll_and_process_once()[0]
    assert out.recognition_status in ("unknown", "uncertain")
    assert orch.attempts[t_w["correlation_id"]].face_event["data"]["user_id"] is None
    dec, _ = orch.evaluate_entry_decision(t_w["correlation_id"])
    assert dec != "allowed"
    assert orch.commit_passage_entry(t_w["correlation_id"], "p-w") is None
