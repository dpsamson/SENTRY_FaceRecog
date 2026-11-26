"""Module-local mock SENTRY orchestrator for Phase 9 cross-module integration tests.

Simulates plate/RFID attempt initiation, backend task dispatch, FACE receipt vs.
separate backend decision, hard-mismatch denial (non-overridable), one-active-visit
enforcement, and independent passage commit. Never touches another team's directory.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
from typing import Callable

from face_recognition.backend_client import MockFacePort
from face_recognition.synthetic import correlation_uuid, event_uuid, user_uuid

# Synthetic vehicle -> (owner_user_code, vehicle_type) mapping (5 cars, 3 motos; U007 has V007 & V008)
SYNTHETIC_VEHICLES: dict[str, tuple[str, str]] = {
    "V001": ("U001", "car"),
    "V002": ("U002", "car"),
    "V003": ("U003", "car"),
    "V004": ("U004", "motorcycle"),
    "V005": ("U005", "motorcycle"),
    "V006": ("U006", "motorcycle"),
    "V007": ("U007", "car"),
    "V008": ("U007", "car"),
}
USER_CODE_BY_UUID = {user_uuid(n): f"U{n:03d}" for n in range(1, 8)}
HARD_DENIAL_REASONS = frozenset({"IDENTITY_MISMATCH", "OVERLAPPING_VISIT", "USER_WITHDRAWN"})


@dataclass
class AttemptRecord:
    correlation_id: str
    trigger_event_id: str
    gate_id: str
    lane_id: str
    direction: str
    vehicle_code: str
    vehicle_type: str
    expected_owner_code: str
    expires_at: str
    face_event: dict | None = None
    decision: str | None = None  # allowed | denied | review_required
    decision_reason: str | None = None
    passage_committed: bool = False


@dataclass
class VisitRecord:
    visit_id: str
    user_code: str
    vehicle_code: str
    entry_correlation_id: str
    active: bool = True
    exit_correlation_id: str | None = None


class MockSentryOrchestrator:
    """In-process mock backend composing plate/RFID triggers, MockFacePort, decisions, and passage."""

    def __init__(self, producer_id: str, clock: Callable[[], datetime]):
        self.producer_id = producer_id
        self.clock = clock
        self.face_port = MockFacePort(producer_id, [], clock)
        self._seq = 0
        self.attempts: dict[str, AttemptRecord] = {}
        self.visits: list[VisitRecord] = []
        self._passage_ids: set[str] = set()
        self.withdrawn_users: set[str] = set()

    # BackendPort delegation so RecognitionPipeline talks to this orchestrator directly.
    def assigned_tasks(self) -> list[dict]:
        return self.face_port.assigned_tasks()

    def submit_face(self, event: dict) -> tuple[int, dict]:
        status, body = self.face_port.submit_face(event)
        if status in (200, 202):
            corr = event["correlation_id"]
            if corr in self.attempts and self.attempts[corr].face_event is None:
                self.attempts[corr].face_event = deepcopy(event)
        return status, body

    def submit_heartbeat(self, event: dict) -> tuple[int, dict]:
        return self.face_port.submit_heartbeat(event)

    @property
    def accepted_count(self) -> int:
        return self.face_port.accepted_count

    def _next_ids(self) -> tuple[str, str]:
        self._seq += 1
        return correlation_uuid(self._seq), event_uuid(self._seq)

    def initiate_entry(
        self,
        vehicle_code: str,
        *,
        gate_id: str = "gate-north",
        lane_id: str | None = None,
        ttl_seconds: int = 60,
    ) -> dict:
        owner_code, vtype = SYNTHETIC_VEHICLES[vehicle_code]
        resolved_lane = lane_id or ("lane-car-in" if vtype == "car" else "lane-moto-in")
        corr_id, trig_id = self._next_ids()
        expires = (self.clock() + timedelta(seconds=ttl_seconds)).astimezone(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        task = {
            "correlation_id": corr_id,
            "trigger_event_id": trig_id,
            "gate_id": gate_id,
            "lane_id": resolved_lane,
            "direction": "entry",
            "expires_at": expires,
        }
        self.face_port.tasks[corr_id] = deepcopy(task)
        self.attempts[corr_id] = AttemptRecord(
            correlation_id=corr_id,
            trigger_event_id=trig_id,
            gate_id=gate_id,
            lane_id=resolved_lane,
            direction="entry",
            vehicle_code=vehicle_code,
            vehicle_type=vtype,
            expected_owner_code=owner_code,
            expires_at=expires,
        )
        return task

    def initiate_exit(self, vehicle_code: str, *, gate_id: str = "gate-north") -> AttemptRecord:
        """Exits NEVER dispatch a face task."""
        owner_code, vtype = SYNTHETIC_VEHICLES[vehicle_code]
        lane = "lane-car-out" if vtype == "car" else "lane-moto-out"
        corr_id, trig_id = self._next_ids()
        expires = (self.clock() + timedelta(seconds=60)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        active_visit = self.active_visit_for_vehicle(vehicle_code)
        rec = AttemptRecord(
            correlation_id=corr_id,
            trigger_event_id=trig_id,
            gate_id=gate_id,
            lane_id=lane,
            direction="exit",
            vehicle_code=vehicle_code,
            vehicle_type=vtype,
            expected_owner_code=owner_code,
            expires_at=expires,
            decision="allowed" if active_visit is not None else "denied",
            decision_reason=None if active_visit is not None else "NO_ACTIVE_VISIT",
        )
        self.attempts[corr_id] = rec
        return rec

    def evaluate_entry_decision(self, correlation_id: str) -> tuple[str, str | None]:
        """Backend alone computes allow/deny/review_required. Never commits a visit."""
        att = self.attempts[correlation_id]
        if att.face_event is None:
            att.decision, att.decision_reason = "review_required", "MISSING_FACE_EVIDENCE"
            return att.decision, att.decision_reason

        data = att.face_event["data"]
        status = data["recognition_status"]
        if status != "matched":
            att.decision, att.decision_reason = "review_required", f"FACE_{status.upper()}"
            return att.decision, att.decision_reason

        matched_code = USER_CODE_BY_UUID.get(data["user_id"])
        if matched_code in self.withdrawn_users:
            att.decision, att.decision_reason = "denied", "USER_WITHDRAWN"
            return att.decision, att.decision_reason

        if matched_code != att.expected_owner_code:
            att.decision, att.decision_reason = "denied", "IDENTITY_MISMATCH"
            return att.decision, att.decision_reason

        if self.active_visit_for_user(matched_code) is not None:
            att.decision, att.decision_reason = "denied", "OVERLAPPING_VISIT"
            return att.decision, att.decision_reason

        att.decision, att.decision_reason = "allowed", None
        return att.decision, att.decision_reason

    def attempt_guard_override(self, correlation_id: str) -> bool:
        """Hard failures (IDENTITY_MISMATCH, OVERLAPPING_VISIT, USER_WITHDRAWN) cannot be overridden."""
        att = self.attempts[correlation_id]
        if att.decision_reason in HARD_DENIAL_REASONS:
            return False
        return True

    def commit_passage_entry(self, correlation_id: str, passage_event_id: str) -> VisitRecord | None:
        """Commit one visit ONLY after independent passage evidence and an 'allowed' decision."""
        if passage_event_id in self._passage_ids:
            # Idempotent replay: no duplicate visit
            return next((v for v in self.visits if v.entry_correlation_id == correlation_id), None)
        att = self.attempts[correlation_id]
        if att.decision != "allowed" or att.direction != "entry":
            return None
        self._passage_ids.add(passage_event_id)
        att.passage_committed = True
        visit = VisitRecord(
            visit_id=f"visit-{len(self.visits) + 1:03d}",
            user_code=att.expected_owner_code,
            vehicle_code=att.vehicle_code,
            entry_correlation_id=correlation_id,
            active=True,
        )
        self.visits.append(visit)
        return visit

    def commit_passage_exit(self, correlation_id: str, passage_event_id: str) -> bool:
        if passage_event_id in self._passage_ids:
            return True
        att = self.attempts[correlation_id]
        if att.decision != "allowed" or att.direction != "exit":
            return False
        active = self.active_visit_for_vehicle(att.vehicle_code)
        if active is None:
            return False
        self._passage_ids.add(passage_event_id)
        active.active = False
        active.exit_correlation_id = correlation_id
        att.passage_committed = True
        return True

    def active_visit_for_user(self, user_code: str) -> VisitRecord | None:
        return next((v for v in self.visits if v.user_code == user_code and v.active), None)

    def active_visit_for_vehicle(self, vehicle_code: str) -> VisitRecord | None:
        return next((v for v in self.visits if v.vehicle_code == vehicle_code and v.active), None)

    def visits_for_vehicle(self, vehicle_code: str) -> list[VisitRecord]:
        return [v for v in self.visits if v.vehicle_code == vehicle_code]
