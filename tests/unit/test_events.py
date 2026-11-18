import math
from copy import deepcopy
from datetime import datetime, timezone

import pytest

from face_recognition.events import (
    EventValidationError, build_face_event, canonical_json, parse_utc, utc_iso,
    validate_face_event, validate_task,
)
from face_recognition.synthetic import template_uuid, user_uuid

from conftest import make_task

WHEN = datetime(2026, 10, 30, 2, 15, 4, tzinfo=timezone.utc)


def build(task, status="matched", **kw):
    base = dict(task=task, producer_id="face-entry-01", recognition_status=status, face_count=1,
                model_version="face-demo-1", threshold_config_version="face-policy-1", occurred_at=WHEN,
                similarity_score=0.81, user_id=user_uuid(7), face_template_id=template_uuid(7))
    if status != "matched":
        base.update(user_id=None, face_template_id=None)
    base.update(kw)
    return build_face_event(**base)


def test_matched_event_matches_guide_example(task):
    e = build(task, event_id="80000000-0000-4000-8000-000000000017")
    assert e["occurred_at"] == "2026-10-30T02:15:04Z"
    assert e["correlation_id"] == "70000000-0000-4000-8000-000000000007"
    assert e["data"]["trigger_event_id"] == "80000000-0000-4000-8000-000000000007"
    assert e["data"]["user_id"] == "10000000-0000-4000-8000-000000000007"
    assert e["data"]["face_template_id"] == "11000000-0000-4000-8000-000000000007"
    assert e["data"]["similarity_metric"] == "cosine_similarity"
    assert "image" not in e["data"] and "embedding" not in e["data"]


@pytest.mark.parametrize("status,count,score", [
    ("unknown", 1, 0.2), ("unknown", 1, None), ("uncertain", 1, 0.5), ("uncertain", 1, None),
    ("no_face", 0, None), ("multiple_faces", 2, None), ("multiple_faces", 3, None)])
def test_non_matched_states_valid_with_null_ids(task, status, count, score):
    e = build(task, status, face_count=count, similarity_score=score)
    assert e["data"]["user_id"] is None and e["data"]["face_template_id"] is None


@pytest.mark.parametrize("status,kw", [
    ("matched", dict(face_count=2)), ("matched", dict(similarity_score=None)),
    ("matched", dict(user_id=None)), ("matched", dict(face_template_id=None)),
    ("unknown", dict(user_id=user_uuid(1))), ("uncertain", dict(face_template_id=template_uuid(1))),
    ("unknown", dict(face_count=0)), ("uncertain", dict(face_count=2)),
    ("no_face", dict(face_count=1)), ("no_face", dict(similarity_score=0.1)),
    ("multiple_faces", dict(face_count=1)), ("multiple_faces", dict(similarity_score=0.3)),
    ("matched", dict(similarity_score=1.5)), ("matched", dict(similarity_score=math.nan)),
    ("matched", dict(similarity_score=True)), ("matched", dict(processing_duration_ms=-1)),
    ("bogus", dict())])
def test_invalid_semantics_rejected(task, status, kw):
    with pytest.raises(EventValidationError):
        build(task, status, **kw)


def mutate(task, fn):
    e = build(task)
    fn(e)
    return e


@pytest.mark.parametrize("fn", [
    lambda e: e.update(extra=1), lambda e: e.pop("producer_id"), lambda e: e.update(event_id="NOT-A-UUID"),
    lambda e: e.update(event_id=e["event_id"].upper()), lambda e: e.update(correlation_id=None),
    lambda e: e.update(occurred_at="2026-10-30T02:15:04+08:00"), lambda e: e.update(occurred_at="2026-10-30"),
    lambda e: e.update(schema_version="2.0.0"), lambda e: e.update(event_type="plate_observation"),
    lambda e: e["data"].update(direction="exit"), lambda e: e["data"].update(extra=1),
    lambda e: e["data"].pop("model_version"), lambda e: e["data"].update(similarity_metric="euclidean"),
    lambda e: e["data"].update(trigger_event_id="x"), lambda e: e["data"].update(face_count=1.5),
    lambda e: e["data"].update(gate_id=""), lambda e: e.update(data="nope")])
def test_structural_violations_rejected(task, fn):
    with pytest.raises(EventValidationError):
        validate_face_event(mutate(task, fn))


def test_optional_duration_allowed(task):
    assert build(task, processing_duration_ms=412.5)["data"]["processing_duration_ms"] == 412.5


def test_scope_comes_from_task(task):
    e = build(make_task(n=3, lane="lane-moto-in"))
    assert e["data"]["lane_id"] == "lane-moto-in"
    assert e["correlation_id"] == make_task(n=3)["correlation_id"]


def test_task_validation():
    validate_task(make_task())
    for bad in [{**make_task(), "direction": "exit"}, {**make_task(), "extra": 1},
                {**make_task(), "expires_at": "2026-10-30T02:16:00"}, {**make_task(), "correlation_id": "x"}]:
        with pytest.raises(EventValidationError):
            validate_task(bad)
    with pytest.raises(EventValidationError):
        validate_task(None)


def test_canonical_json_is_order_independent_and_strict(task):
    e = build(task)
    shuffled = dict(reversed(list(deepcopy(e).items())))
    assert canonical_json(e) == canonical_json(shuffled)
    with pytest.raises(EventValidationError):
        canonical_json({"x": math.nan})


def test_time_helpers():
    assert utc_iso(WHEN) == "2026-10-30T02:15:04Z"
    assert parse_utc("2026-10-30T02:15:04Z") == WHEN
    with pytest.raises(EventValidationError):
        utc_iso(datetime(2026, 1, 1))
    with pytest.raises(EventValidationError):
        parse_utc("2026-10-30T02:15:04+00:00")
