"""Bounded exact-event delivery with backoff.

Retries always send the ORIGINAL event unchanged (same event_id, body and UTC time).
A new event ID is never created to get around de-duplication. In-memory for now;
durable storage is a later step.
"""
from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable

from .backend_client import BackendPort
from .events import EventValidationError, canonical_json, validate_face_event

SUCCESS = {200, 202}
RETRYABLE = {408, 429, 500, 502, 503, 504}


class OutboxFullError(RuntimeError):
    """The queue is at capacity; the caller must handle it (nothing is dropped silently)."""


@dataclass
class _Pending:
    event: dict
    encoded: str
    deadline: datetime | None
    attempts: int
    next_at: datetime


class Outbox:
    def __init__(self, port: BackendPort, clock: Callable[[], datetime],
                 sleep: Callable[[float], None] | None = None, max_size: int = 100,
                 max_attempts: int = 5, base_delay: float = 0.5, max_delay: float = 8.0,
                 jitter: float = 0.25, rng: random.Random | None = None):
        self._port, self._clock = port, clock
        self._sleep = sleep or (lambda s: None)
        self._max_size, self._max_attempts = max_size, max_attempts
        self._base, self._max_delay, self._jitter = base_delay, max_delay, jitter
        self._rng = rng or random.Random()
        self._queue: list[_Pending] = []
        self.delivered: list[tuple[str, int]] = []
        self.failed: list[tuple[str, str]] = []

    def pending(self) -> int:
        return len(self._queue)

    def enqueue(self, event: dict, deadline: datetime | None = None) -> None:
        validate_face_event(event)
        encoded = canonical_json(event)
        for p in self._queue:
            if p.event["event_id"] == event["event_id"]:
                if p.encoded != encoded:
                    raise EventValidationError("event_id already queued with different content")
                return
        if len(self._queue) >= self._max_size:
            raise OutboxFullError("Outbox is full")
        self._queue.append(_Pending(deepcopy(event), encoded, deadline, 0, self._clock()))

    def _finish(self, p: _Pending) -> None:
        self._queue.remove(p)

    def _backoff(self, attempts: int) -> float:
        delay = min(self._max_delay, self._base * (2 ** (attempts - 1)))
        return delay + delay * self._rng.uniform(0, self._jitter)

    def flush(self) -> None:
        """One pass over everything that is due."""
        for p in list(self._queue):
            now = self._clock()
            if p.deadline is not None and now >= p.deadline:
                self.failed.append((p.event["event_id"], "deadline_passed"))
                self._finish(p)
                continue
            if p.next_at > now:
                continue
            p.attempts += 1
            try:
                status, _ = self._port.submit_face(deepcopy(p.event))
            except (ConnectionError, TimeoutError, OSError):
                status = 0  # transport failure; outcome unknown, so retry the SAME event
            eid = p.event["event_id"]
            if status in SUCCESS:
                self.delivered.append((eid, status))
                self._finish(p)
            elif status == 0 or status in RETRYABLE:
                if p.attempts >= self._max_attempts:
                    self.failed.append((eid, "max_attempts"))
                    self._finish(p)
                else:
                    p.next_at = now + timedelta(seconds=self._backoff(p.attempts))
            else:  # 401/403/404/409/410/422...: permanent, never auto-retried
                self.failed.append((eid, f"permanent_{status}"))
                self._finish(p)

    def drain(self, max_rounds: int = 1000) -> None:
        """Flush until empty, sleeping between rounds (inject a fake sleep in tests)."""
        for _ in range(max_rounds):
            if not self._queue:
                return
            self.flush()
            if self._queue:
                wait = (min(p.next_at for p in self._queue) - self._clock()).total_seconds()
                self._sleep(max(0.0, wait))
