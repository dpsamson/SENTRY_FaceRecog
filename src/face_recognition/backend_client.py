"""Backend port, candidate in-process mock, and the real-mode guard.

The mock performs no network or database access, exposes no gallery and makes no
authorization decision. A receipt means "observation received", never "allowed".
"""
from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol
from uuid import uuid4

from .events import EventValidationError, canonical_json, parse_utc, validate_face_event, validate_task

_MESSAGES = {
    "FORBIDDEN": "You are not permitted to perform this operation.",
    "EVENT_ID_CONFLICT": "Event ID was already used with different content.",
    "ATTEMPT_EXPIRED": "The access attempt has expired.",
    "VALIDATION_ERROR": "Request validation failed.",
    "SERVICE_UNAVAILABLE": "The backend is temporarily unavailable.",
}


class BackendNotApprovedError(RuntimeError):
    """Real backend mode is refused until approved contracts, auth and privacy exist."""


class BackendPort(Protocol):
    def assigned_tasks(self) -> list[dict]: ...

    def submit_face(self, event: dict) -> tuple[int, dict]: ...


class MockFacePort:
    """Candidate-only mock of TASK polling and FACE delivery (202 / 200 / 403 / 409 / 410 / 422 / 503)."""

    def __init__(self, producer_id: str, tasks: list[dict], clock: Callable[[], datetime],
                 validate: Callable[[dict], None] = validate_face_event):
        self.producer_id = producer_id
        self.tasks = {}
        for t in tasks:
            validate_task(t)
            self.tasks[t["correlation_id"]] = deepcopy(t)
        self.clock = clock
        self.validate = validate
        self.receipts: dict[str, tuple[str, dict]] = {}
        self.available = True
        self.drop_next_response = False  # simulate timeout AFTER the backend accepted the event
        self.accepted_count = 0

    def _reply(self, status: int, data=None, code: str | None = None, replay: bool = False):
        return status, {
            "ok": code is None, "data": data,
            "error": None if code is None else {"code": code, "message": _MESSAGES[code], "details": []},
            "meta": {"request_id": str(uuid4()),
                     "timestamp": self.clock().astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                     "contract_version": "1.0.0", "idempotent_replay": replay},
        }

    def assigned_tasks(self) -> list[dict]:
        if not self.available:
            raise ConnectionError("Synthetic transport unavailable")
        return deepcopy(list(self.tasks.values()))

    def submit_face(self, event: dict) -> tuple[int, dict]:
        if not self.available:
            return self._reply(503, code="SERVICE_UNAVAILABLE")
        try:
            self.validate(event)
            encoded = canonical_json(event)
        except ValueError:
            return self._reply(422, code="VALIDATION_ERROR")
        if event["producer_id"] != self.producer_id:
            return self._reply(403, code="FORBIDDEN")
        event_id = event["event_id"]
        if event_id in self.receipts:
            prior, receipt = self.receipts[event_id]
            if encoded != prior:
                return self._reply(409, code="EVENT_ID_CONFLICT")
            return self._reply(200, deepcopy(receipt), replay=True)
        task = self.tasks.get(event["correlation_id"])
        body = event["data"]
        if task is None or any(body[k] != task[k] for k in ("trigger_event_id", "gate_id", "lane_id", "direction")):
            return self._reply(403, code="FORBIDDEN")
        if self.clock() >= parse_utc(task["expires_at"]):
            return self._reply(410, code="ATTEMPT_EXPIRED")
        receipt = {"event_id": event_id, "correlation_id": event["correlation_id"],
                   "state": "observation_received"}
        self.receipts[event_id] = (encoded, deepcopy(receipt))
        self.accepted_count += 1
        if self.drop_next_response:
            self.drop_next_response = False
            raise TimeoutError("Synthetic timeout after acceptance")
        return self._reply(202, deepcopy(receipt))


def create_backend(mode: str, **kwargs) -> BackendPort:
    """Mock mode only. Real mode is refused until approved contracts and controls exist."""
    if mode == "mock":
        return MockFacePort(**kwargs)
    raise BackendNotApprovedError(
        "Real backend mode is blocked: approved task/observation contracts, device authentication "
        "and privacy approval are required."
    )


def candidate_face_validator(schema_dir) -> Callable[[dict], None]:
    """Validator built from the owner's proposed JSON Schema files (read-only; never fetches remotely).

    Point it at the implementation's contracts/events/v1 directory. A schema pass is not access approval.
    """
    from jsonschema import Draft202012Validator, FormatChecker
    from referencing import Registry, Resource

    schema_dir = Path(schema_dir)
    common = json.loads((schema_dir / "common.schema.json").read_text(encoding="utf-8"))
    face = json.loads((schema_dir / "face_observation.schema.json").read_text(encoding="utf-8"))
    registry = Registry().with_resource("common.schema.json", Resource.from_contents(common))
    validator = Draft202012Validator(face, registry=registry, format_checker=FormatChecker())

    def validate(event: dict) -> None:
        if any(validator.iter_errors(event)):
            raise EventValidationError("Candidate FACE structure invalid")
        validate_face_event(event)  # semantic rules are checked in addition to structure

    return validate
