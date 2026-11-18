import random
from datetime import datetime, timedelta, timezone

import pytest

from face_recognition.backend_client import MockFacePort
from face_recognition.events import EventValidationError, build_face_event, canonical_json
from face_recognition.outbox import Outbox, OutboxFullError
from face_recognition.synthetic import template_uuid, user_uuid

from conftest import make_task

WHEN = datetime(2026, 10, 30, 2, 15, 4, tzinfo=timezone.utc)


def ev(task, **kw):
    base = dict(task=task, producer_id="face-entry-01", recognition_status="matched", face_count=1,
                model_version="face-demo-1", threshold_config_version="face-policy-1", occurred_at=WHEN,
                similarity_score=0.81, user_id=user_uuid(7), face_template_id=template_uuid(7))
    base.update(kw)
    return build_face_event(**base)


class Recording:
    """Wraps a port and records exactly what was sent on every attempt."""

    def __init__(self, port):
        self.port, self.sent = port, []

    def assigned_tasks(self):
        return self.port.assigned_tasks()

    def submit_face(self, event):
        self.sent.append(canonical_json(event))
        return self.port.submit_face(event)


@pytest.fixture
def setup(clock, task):
    port = MockFacePort("face-entry-01", [task], clock)
    rec = Recording(port)
    box = Outbox(rec, clock, sleep=clock.advance, rng=random.Random(1))
    return port, rec, box


def test_delivers_on_first_try(setup, task):
    port, rec, box = setup
    box.enqueue(ev(task))
    box.flush()
    assert box.pending() == 0 and box.delivered[0][1] == 202 and not box.failed


def test_retries_503_with_identical_event_then_succeeds(setup, task, clock):
    port, rec, box = setup
    e = ev(task)
    box.enqueue(e)
    port.available = False
    box.flush()
    assert box.pending() == 1
    port.available = True
    box.drain()
    assert box.delivered == [(e["event_id"], 202)]
    assert len(set(rec.sent)) == 1 and len(rec.sent) >= 2  # same bytes every attempt
    assert rec.sent[0] == canonical_json(e)  # original time/model/IDs untouched


def test_timeout_after_accept_is_resolved_by_replay(setup, task):
    port, rec, box = setup
    port.drop_next_response = True
    box.enqueue(ev(task))
    box.drain()
    assert box.delivered[0][1] == 200 and port.accepted_count == 1 and not box.failed


@pytest.mark.parametrize("make_bad", ["producer", "lane"])
def test_permanent_errors_are_not_retried(setup, task, make_bad):
    port, rec, box = setup
    e = ev(task)
    if make_bad == "producer":
        e["producer_id"] = "face-entry-99"
    else:
        e["data"]["lane_id"] = "lane-moto-in"
    box.enqueue(e)
    box.drain()
    assert len(rec.sent) == 1 and box.failed == [(e["event_id"], "permanent_403")]


def test_changed_body_conflict_is_permanent(setup, task):
    port, rec, box = setup
    e = ev(task)
    box.enqueue(e)
    box.flush()
    altered = ev(task, event_id=e["event_id"], similarity_score=0.5)
    box.enqueue(altered)
    box.drain()
    assert (e["event_id"], "permanent_409") in box.failed


def test_gives_up_after_max_attempts(clock, task):
    port = MockFacePort("face-entry-01", [task], clock)
    port.available = False
    box = Outbox(port, clock, sleep=clock.advance, max_attempts=3, rng=random.Random(0))
    box.enqueue(ev(task), deadline=clock() + timedelta(hours=1))
    box.drain()
    assert box.pending() == 0 and box.failed[0][1] == "max_attempts"


def test_stops_retrying_at_the_deadline(clock, task):
    port = MockFacePort("face-entry-01", [task], clock)
    port.available = False
    box = Outbox(port, clock, sleep=clock.advance, max_attempts=50, base_delay=10, max_delay=10,
                 rng=random.Random(0))
    box.enqueue(ev(task), deadline=clock() + timedelta(seconds=25))
    box.drain()
    assert box.failed[0][1] == "deadline_passed" and box.pending() == 0


def test_backoff_grows_and_is_capped(clock, task):
    port = MockFacePort("face-entry-01", [task], clock)
    port.available = False
    box = Outbox(port, clock, base_delay=1, max_delay=4, jitter=0, max_attempts=10)
    box.enqueue(ev(task))
    gaps, last = [], clock()
    for _ in range(5):
        box.flush()
        nxt = box._queue[0].next_at
        gaps.append((nxt - clock()).total_seconds())
        clock.advance(gaps[-1])
    assert gaps == [1, 2, 4, 4, 4]


def test_queue_is_bounded_and_never_drops_silently(clock, task):
    port = MockFacePort("face-entry-01", [task], clock)
    box = Outbox(port, clock, max_size=2)
    box.enqueue(ev(task))
    box.enqueue(ev(task))
    with pytest.raises(OutboxFullError):
        box.enqueue(ev(task))
    assert box.pending() == 2


def test_duplicate_enqueue_is_idempotent_and_conflict_is_refused(clock, task):
    box = Outbox(MockFacePort("face-entry-01", [task], clock), clock)
    e = ev(task)
    box.enqueue(e)
    box.enqueue(dict(e))
    assert box.pending() == 1
    with pytest.raises(EventValidationError):
        box.enqueue(ev(task, event_id=e["event_id"], similarity_score=0.1))


def test_invalid_event_is_refused_at_enqueue(clock, task):
    box = Outbox(MockFacePort("face-entry-01", [task], clock), clock)
    bad = ev(task)
    bad["data"]["direction"] = "exit"
    with pytest.raises(EventValidationError):
        box.enqueue(bad)


def test_queued_event_is_a_copy(setup, task):
    port, rec, box = setup
    e = ev(task)
    box.enqueue(e)
    e["data"]["similarity_score"] = -1.0  # caller mutates afterwards
    box.drain()
    assert box.delivered and port.accepted_count == 1


def test_order_is_preserved(setup, clock):
    port, rec, box = setup
    t1, t2 = make_task(n=7), make_task(n=8)
    port.tasks[t1["correlation_id"]], port.tasks[t2["correlation_id"]] = t1, t2
    a, b = ev(t1), ev(t2)
    box.enqueue(a)
    box.enqueue(b)
    box.flush()
    assert [d[0] for d in box.delivered] == [a["event_id"], b["event_id"]]
