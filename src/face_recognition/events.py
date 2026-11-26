"""FACE observation events and capture tasks (PROVISIONAL CANDIDATE-2026-10-30.2).

Wire fields follow the shared rulebook. A FACE event is candidate evidence only:
no images, no embeddings, no vehicle authorization. The backend decides access.
"""
from __future__ import annotations

import json
import math
import re
import uuid
from datetime import datetime, timezone

SCHEMA_VERSION = "1.0.0"
EVENT_TYPE = "face_observation"
HEARTBEAT_EVENT_TYPE = "device_heartbeat"
STATUSES = ("matched", "unknown", "uncertain", "no_face", "multiple_faces")
HEARTBEAT_STATUSES = ("online", "degraded", "offline")
SIMILARITY_METRIC = "cosine_similarity"

_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_ENVELOPE_KEYS = {"schema_version", "event_id", "event_type", "occurred_at",
                  "producer_id", "correlation_id", "data"}
_DATA_REQUIRED = {"gate_id", "lane_id", "direction", "trigger_event_id", "recognition_status",
                  "user_id", "face_template_id", "face_count", "similarity_metric",
                  "similarity_score", "model_version", "threshold_config_version"}
_DATA_OPTIONAL = {"processing_duration_ms"}
_HEARTBEAT_REQUIRED = {"status", "boot_id", "sequence_number", "uptime_seconds",
                       "software_version", "capabilities"}
_HEARTBEAT_OPTIONAL = {"last_error_code"}
_TASK_KEYS = {"correlation_id", "trigger_event_id", "gate_id", "lane_id", "direction", "expires_at"}


class EventValidationError(ValueError):
    """Raised when an event or task is structurally or semantically invalid."""


def new_event_id() -> str:
    return str(uuid.uuid4())


def utc_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        raise EventValidationError("Timestamps must be timezone-aware")
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(value: str) -> datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise EventValidationError("Timestamp must be RFC 3339 UTC ending in Z")
    try:
        return datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as exc:
        raise EventValidationError("Invalid timestamp") from exc


def canonical_json(event: dict) -> str:
    """Stable encoding used to tell an exact replay from an altered one."""
    try:
        return json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise EventValidationError("Event is not JSON-serializable") from exc


def _uuid_ok(value) -> bool:
    return isinstance(value, str) and bool(_UUID_RE.match(value))


def _need(cond: bool, message: str) -> None:
    if not cond:
        raise EventValidationError(message)


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate_task(task: dict) -> dict:
    _need(isinstance(task, dict) and set(task) == _TASK_KEYS, "Task fields do not match the contract")
    for k in ("correlation_id", "trigger_event_id"):
        _need(_uuid_ok(task[k]), f"Task {k} must be a lowercase UUID")
    for k in ("gate_id", "lane_id"):
        _need(isinstance(task[k], str) and task[k], f"Task {k} is required")
    _need(task["direction"] == "entry", "Face tasks exist for entry only")
    parse_utc(task["expires_at"])
    return task


def validate_face_event(event: dict) -> None:
    """Structural + semantic validation. Raises EventValidationError."""
    _need(isinstance(event, dict), "Event must be an object")
    _need(set(event) == _ENVELOPE_KEYS, "Envelope fields do not match the contract")
    _need(event["schema_version"] == SCHEMA_VERSION, "Unsupported schema_version")
    _need(event["event_type"] == EVENT_TYPE, "Wrong event_type")
    _need(_uuid_ok(event["event_id"]), "event_id must be a lowercase UUID")
    _need(_uuid_ok(event["correlation_id"]), "FACE events need a correlation_id UUID")
    _need(isinstance(event["producer_id"], str) and event["producer_id"], "producer_id is required")
    parse_utc(event["occurred_at"])

    d = event["data"]
    _need(isinstance(d, dict), "data must be an object")
    _need(_DATA_REQUIRED <= set(d) <= (_DATA_REQUIRED | _DATA_OPTIONAL), "data fields do not match the contract")
    for k in ("gate_id", "lane_id", "model_version", "threshold_config_version"):
        _need(isinstance(d[k], str) and d[k], f"{k} is required")
    _need(d["direction"] == "entry", "FACE events are entry only")
    _need(_uuid_ok(d["trigger_event_id"]), "trigger_event_id must be a lowercase UUID")
    _need(d["similarity_metric"] == SIMILARITY_METRIC, "similarity_metric must be cosine_similarity")
    count = d["face_count"]
    _need(isinstance(count, int) and not isinstance(count, bool) and count >= 0, "face_count must be an integer >= 0")
    score = d["similarity_score"]
    _need(score is None or (_is_number(score) and math.isfinite(score) and -1 <= score <= 1),
          "similarity_score must be null or a finite number in [-1, 1]")
    if "processing_duration_ms" in d:
        p = d["processing_duration_ms"]
        _need(_is_number(p) and math.isfinite(p) and p >= 0, "processing_duration_ms must be >= 0")

    status = d["recognition_status"]
    _need(status in STATUSES, "Unknown recognition_status")
    uid, tid = d["user_id"], d["face_template_id"]
    if status == "matched":
        _need(count == 1, "matched requires exactly one face")
        _need(_uuid_ok(uid) and _uuid_ok(tid), "matched requires user_id and face_template_id UUIDs")
        _need(score is not None, "matched requires a similarity_score")
        return
    _need(uid is None and tid is None, "Non-matched results must have null user_id and face_template_id")
    if status in ("unknown", "uncertain"):
        _need(count == 1, f"{status} requires exactly one face")
    elif status == "no_face":
        _need(count == 0 and score is None, "no_face requires face_count 0 and null score")
    else:  # multiple_faces
        _need(count >= 2 and score is None, "multiple_faces requires face_count >= 2 and null score")


def build_face_event(*, task: dict, producer_id: str, recognition_status: str, face_count: int,
                     model_version: str, threshold_config_version: str, occurred_at: datetime,
                     similarity_score: float | None = None, user_id: str | None = None,
                     face_template_id: str | None = None, event_id: str | None = None,
                     processing_duration_ms: float | None = None) -> dict:
    """Build a validated FACE event. Scope fields come from the assigned task so they cannot drift."""
    validate_task(task)
    data = {
        "gate_id": task["gate_id"], "lane_id": task["lane_id"], "direction": task["direction"],
        "trigger_event_id": task["trigger_event_id"],
        "recognition_status": recognition_status,
        "user_id": user_id, "face_template_id": face_template_id,
        "face_count": face_count,
        "similarity_metric": SIMILARITY_METRIC, "similarity_score": similarity_score,
        "model_version": model_version, "threshold_config_version": threshold_config_version,
    }
    if processing_duration_ms is not None:
        data["processing_duration_ms"] = processing_duration_ms
    event = {
        "schema_version": SCHEMA_VERSION, "event_id": event_id or new_event_id(),
        "event_type": EVENT_TYPE, "occurred_at": utc_iso(occurred_at),
        "producer_id": producer_id, "correlation_id": task["correlation_id"], "data": data,
    }
    validate_face_event(event)
    return event


def validate_heartbeat_event(event: dict) -> None:
    """Validate a candidate device_heartbeat event (§7.10). Safe health only; no biometrics."""
    _need(isinstance(event, dict), "Event must be an object")
    _need(set(event) == _ENVELOPE_KEYS, "Envelope fields do not match the contract")
    _need(event["schema_version"] == SCHEMA_VERSION, "Unsupported schema_version")
    _need(event["event_type"] == HEARTBEAT_EVENT_TYPE, "Wrong event_type")
    _need(_uuid_ok(event["event_id"]), "event_id must be a lowercase UUID")
    _need(event["correlation_id"] is None, "Heartbeat correlation_id must be null")
    _need(isinstance(event["producer_id"], str) and bool(event["producer_id"]), "producer_id is required")
    parse_utc(event["occurred_at"])

    d = event["data"]
    _need(isinstance(d, dict), "data must be an object")
    _need(_HEARTBEAT_REQUIRED <= set(d) <= (_HEARTBEAT_REQUIRED | _HEARTBEAT_OPTIONAL),
          "Heartbeat data fields do not match the contract")
    _need(d["status"] in HEARTBEAT_STATUSES, "Invalid heartbeat status")
    _need(_uuid_ok(d["boot_id"]), "boot_id must be a lowercase UUID")
    seq = d["sequence_number"]
    _need(isinstance(seq, int) and not isinstance(seq, bool) and seq >= 1,
          "sequence_number must be an integer >= 1")
    up = d["uptime_seconds"]
    _need(_is_number(up) and math.isfinite(up) and up >= 0, "uptime_seconds must be >= 0")
    _need(isinstance(d["software_version"], str) and bool(d["software_version"]),
          "software_version is required")
    caps = d["capabilities"]
    _need(isinstance(caps, list) and all(isinstance(c, str) and bool(c) for c in caps),
          "capabilities must be a list of non-empty strings")
    if "last_error_code" in d and d["last_error_code"] is not None:
        _need(isinstance(d["last_error_code"], str) and bool(d["last_error_code"]),
              "last_error_code must be null or a non-empty string")


def build_heartbeat_event(*, producer_id: str, status: str, boot_id: str, sequence_number: int,
                          uptime_seconds: float, software_version: str, capabilities: list[str],
                          occurred_at: datetime, last_error_code: str | None = None,
                          event_id: str | None = None) -> dict:
    """Build a validated device_heartbeat event (§7.10) with correlation_id=None."""
    data: dict = {
        "status": status,
        "boot_id": boot_id,
        "sequence_number": sequence_number,
        "uptime_seconds": uptime_seconds,
        "software_version": software_version,
        "capabilities": list(capabilities),
    }
    if last_error_code is not None:
        data["last_error_code"] = last_error_code
    event = {
        "schema_version": SCHEMA_VERSION,
        "event_id": event_id or new_event_id(),
        "event_type": HEARTBEAT_EVENT_TYPE,
        "occurred_at": utc_iso(occurred_at),
        "producer_id": producer_id,
        "correlation_id": None,
        "data": data,
    }
    validate_heartbeat_event(event)
    return event
