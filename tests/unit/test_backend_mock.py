import json
from copy import deepcopy
from datetime import datetime, timezone

import pytest

from face_recognition.backend_client import (
    BackendNotApprovedError, MockFacePort, candidate_face_validator, create_backend,
)
from face_recognition.events import build_face_event
from face_recognition.synthetic import template_uuid, user_uuid

from conftest import make_task

WHEN = datetime(2026, 10, 30, 2, 15, 4, tzinfo=timezone.utc)


def ev(task, status="matched", n_event=None, **kw):
    base = dict(task=task, producer_id="face-entry-01", recognition_status=status, face_count=1,
                model_version="face-demo-1", threshold_config_version="face-policy-1", occurred_at=WHEN,
                similarity_score=0.81, user_id=user_uuid(7), face_template_id=template_uuid(7))
    if status != "matched":
        base.update(user_id=None, face_template_id=None)
    base.update(kw)
    return build_face_event(**base)


@pytest.fixture
def port(clock, task):
    return MockFacePort("face-entry-01", [task], clock)


def test_first_delivery_202_is_receipt_only(port, task):
    status, body = port.submit_face(ev(task))
    assert status == 202 and body["ok"] is True
    assert body["data"]["state"] == "observation_received"
    assert set(body["data"]) == {"event_id", "correlation_id", "state"}  # no permission/decision
    assert body["meta"]["idempotent_replay"] is False and body["meta"]["contract_version"] == "1.0.0"


def test_exact_replay_200_one_effect(port, task):
    e = ev(task)
    port.submit_face(e)
    status, body = port.submit_face(deepcopy(e))
    assert status == 200 and body["meta"]["idempotent_replay"] is True
    assert port.accepted_count == 1


def test_altered_replay_409(port, task):
    e = ev(task)
    port.submit_face(e)
    altered = deepcopy(e)
    altered["data"]["similarity_score"] = 0.99
    status, body = port.submit_face(altered)
    assert status == 409 and body["error"]["code"] == "EVENT_ID_CONFLICT" and body["data"] is None
    assert port.accepted_count == 1


def test_wrong_task_lane_trigger_or_producer_403(port, task):
    status, _ = port.submit_face(ev(make_task(n=9)))  # unknown correlation
    assert status == 403
    other_lane = {**task, "lane_id": "lane-moto-in"}
    assert port.submit_face(ev(other_lane))[0] == 403
    other_trigger = {**task, "trigger_event_id": make_task(n=4)["trigger_event_id"]}
    assert port.submit_face(ev(other_trigger))[0] == 403
    wrong_producer = ev(task)
    wrong_producer["producer_id"] = "face-entry-99"
    assert port.submit_face(wrong_producer)[0] == 403
    assert port.accepted_count == 0


def test_expired_new_event_410_but_old_replay_acknowledged(port, clock, task):
    first = ev(task)
    assert port.submit_face(first)[0] == 202
    clock.advance(120)  # past the 02:16:00Z deadline
    assert port.submit_face(ev(task))[0] == 410
    status, body = port.submit_face(deepcopy(first))
    assert status == 200 and set(body["data"]) == {"event_id", "correlation_id", "state"}


def test_invalid_event_422(port, task):
    bad = ev(task)
    bad["data"]["direction"] = "exit"
    status, body = port.submit_face(bad)
    assert status == 422 and body["error"]["code"] == "VALIDATION_ERROR"


@pytest.mark.parametrize("status_name,count", [("unknown", 1), ("uncertain", 1), ("no_face", 0), ("multiple_faces", 2)])
def test_uncertain_outcomes_are_delivered_normally(port, task, status_name, count):
    score = None if status_name in ("no_face", "multiple_faces") else 0.3
    assert port.submit_face(ev(task, status_name, face_count=count, similarity_score=score))[0] == 202


def test_outage_then_recovery_with_same_event_id(port, task):
    e = ev(task)
    port.available = False
    assert port.submit_face(e)[0] == 503
    with pytest.raises(ConnectionError):
        port.assigned_tasks()
    port.available = True
    assert port.submit_face(e)[0] == 202 and port.accepted_count == 1


def test_timeout_after_acceptance_replays_to_200(port, task):
    e = ev(task)
    port.drop_next_response = True
    with pytest.raises(TimeoutError):
        port.submit_face(e)
    assert port.accepted_count == 1  # the backend DID accept it
    assert port.submit_face(e)[0] == 200 and port.accepted_count == 1


def test_assigned_tasks_returns_copies(port, task):
    port.assigned_tasks()[0]["lane_id"] = "tampered"
    assert port.assigned_tasks()[0]["lane_id"] == task["lane_id"]


def test_u007_two_cars_are_separate_attempts_same_identity(clock):
    t7, t8 = make_task(n=7), make_task(n=8)  # V007 trigger, V008 trigger
    port = MockFacePort("face-entry-01", [t7, t8], clock)
    e7, e8 = ev(t7), ev(t8)
    assert port.submit_face(e7)[0] == 202 and port.submit_face(e8)[0] == 202
    assert e7["data"]["user_id"] == e8["data"]["user_id"] == user_uuid(7)  # one identity
    assert e7["correlation_id"] != e8["correlation_id"]
    assert e7["data"]["trigger_event_id"] != e8["data"]["trigger_event_id"]
    assert port.accepted_count == 2


def test_interleaved_lanes_cannot_cross(clock):
    car, moto = make_task(n=1, lane="lane-car-in"), make_task(n=2, lane="lane-moto-in")
    port = MockFacePort("face-entry-01", [car, moto], clock)
    crossed = ev(car)
    crossed["data"]["lane_id"] = "lane-moto-in"  # car task's evidence claiming the moto lane
    assert port.submit_face(crossed)[0] == 403
    assert port.submit_face(ev(moto))[0] == 202


def test_real_mode_refused():
    with pytest.raises(BackendNotApprovedError):
        create_backend("real")
    assert isinstance(create_backend("mock", producer_id="p", tasks=[], clock=lambda: WHEN), MockFacePort)


def _write_schemas(d):
    common = {"$schema": "https://json-schema.org/draft/2020-12/schema",
              "$defs": {"uuid": {"type": "string", "format": "uuid"}}}
    face = {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
            "required": ["event_id"], "properties": {"event_id": {"$ref": "common.schema.json#/$defs/uuid"}}}
    (d / "common.schema.json").write_text(json.dumps(common))
    (d / "face_observation.schema.json").write_text(json.dumps(face))


def test_candidate_schema_validator_wiring(tmp_path, task):
    pytest.importorskip("jsonschema")
    _write_schemas(tmp_path)
    validate = candidate_face_validator(tmp_path)
    validate(ev(task))  # passes the stand-in schema AND our semantic checks
    bad = ev(task)
    bad["event_id"] = "not-a-uuid"
    with pytest.raises(ValueError):
        validate(bad)
