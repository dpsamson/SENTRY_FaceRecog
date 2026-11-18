from datetime import datetime, timedelta, timezone

import pytest

from face_recognition.synthetic import correlation_uuid, event_uuid


class FakeClock:
    def __init__(self, start=None):
        self.now = start or datetime(2026, 10, 30, 2, 15, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)


def make_task(n=7, lane="lane-car-in", expires="2026-10-30T02:16:00Z"):
    return {
        "correlation_id": correlation_uuid(n), "trigger_event_id": event_uuid(n),
        "gate_id": "gate-north", "lane_id": lane, "direction": "entry", "expires_at": expires,
    }


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def task():
    return make_task()
