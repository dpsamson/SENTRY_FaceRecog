"""SENTRY Backend Contract 1.1.0 HTTP client and payload builders for the Face service.

Implements the 5 frozen routes from `guide/handoff_backend/openapi.yaml` (v1.1.0):
  1. GET  /api/v1/face-service/work
  2. POST /api/v1/lanes/events                       (R4FaceObservation, kind="face")
  3. GET  /api/v1/face-service/enrollments
  4. POST /api/v1/face-service/enrollments/{id}/result
  5. POST /api/v1/devices/heartbeats

Design rules from the handoff:
  - Authenticate every call with `Authorization: Bearer <device key>`; never log keys.
  - Every response uses `{ok, data, error, meta}` (`meta.contract_version == "1.1.0"`).
  - Branch strictly on `error.code` and `error.details[0].code`, never on `error.message`.
  - Unknown request fields are rejected (`additionalProperties: false`).
  - `503 SERVICE_UNAVAILABLE` is an uncertain outcome: never blindly auto-replay writes.
  - In mock mode (until consent/privacy approval), enrollment `template_id` MUST start
    with `mock-`, and no images, embeddings, vectors, or scores are sent to the backend.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import re
import time
from typing import Any, Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import UUID, uuid4

CONTRACT_VERSION = "1.2.1"
MOCK_MATCH_SCORE = 0.99

_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")
_MODEL_VERSION_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,40}$")
_PRODUCER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,63}$")
_HB_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:+/-]{0,99}$")
_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?(Z|\+00:00)$")

_R4_FACE_REQUIRED = frozenset({
    "checkpoint_id", "lane_id", "direction", "schema_version", "source_id",
    "event_id", "occurred_at", "kind", "match_status", "score_type",
    "model_id", "model_version", "trigger",
})
_R4_FACE_OPTIONAL = frozenset({"attempt_id", "subject_ref", "score"})
_R4_FACE_ALL = _R4_FACE_REQUIRED | _R4_FACE_OPTIONAL

_HB_ENVELOPE_KEYS = frozenset({
    "event_id", "schema_version", "event_type", "occurred_at",
    "producer_id", "correlation_id", "data",
})
_HB_DATA_REQUIRED = frozenset({"boot_id", "sequence_number"})
_HB_DATA_OPTIONAL = frozenset({
    "calibration_version", "firmware_version", "last_error_code",
    "model_version", "status", "uptime_seconds",
})
_HB_DATA_ALL = _HB_DATA_REQUIRED | _HB_DATA_OPTIONAL

_ENROLL_RESULT_STATUSES = frozenset({"processing", "completed", "failed", "rejected"})
_ENROLL_RESULT_KEYS = frozenset({"status", "template_id", "template_version", "reason_code"})
_HB_STATUSES = frozenset({"online", "degraded", "offline"})
_MATCH_STATUSES = frozenset({"MATCH", "NO_MATCH", "MULTIPLE"})
_SCORE_TYPES = frozenset({"cosine_similarity", "probability"})
_DIRECTIONS = frozenset({"entry", "exit"})
_MAX_SAFE_INT = 9007199254740991


class ContractV1Error(ValueError):
    """Raised when a Contract 1.1.0 request payload violates OpenAPI schema rules."""


def _is_uuid(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        UUID(value)
        return True
    except ValueError:
        return False


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise ContractV1Error(msg)


def _utc_iso(dt: datetime | None = None) -> str:
    ts = (dt or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def map_recognition_status_to_r4(internal_status: str) -> str:
    """Map internal 5-state FACE status to Contract 1.1.0 R4 `match_status` enum."""
    norm = internal_status.strip().lower()
    if norm == "matched":
        return "MATCH"
    if norm == "multiple_faces":
        return "MULTIPLE"
    if norm in ("unknown", "unknown_person", "uncertain", "no_face", "low_quality"):
        return "NO_MATCH"
    raise ContractV1Error(f"Unsupported internal recognition status: {internal_status!r}")


# ---------------------------------------------------------------------------
# Data models parsed from backend responses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EventTrigger:
    source_id: str
    event_id: str

    def to_dict(self) -> dict[str, str]:
        return {"source_id": self.source_id, "event_id": self.event_id}


@dataclass(frozen=True)
class FaceWorkItem:
    attempt_id: str
    checkpoint_id: str
    lane_id: str
    direction: str
    vehicle_type: str
    trigger: EventTrigger
    opened_at: str
    expires_at: str
    receipt_closes_at: str

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "FaceWorkItem":
        trig = raw.get("trigger") or {}
        return cls(
            attempt_id=str(raw["attempt_id"]),
            checkpoint_id=str(raw["checkpoint_id"]),
            lane_id=str(raw["lane_id"]),
            direction=str(raw["direction"]),
            vehicle_type=str(raw["vehicle_type"]),
            trigger=EventTrigger(source_id=str(trig["source_id"]), event_id=str(trig["event_id"])),
            opened_at=str(raw["opened_at"]),
            expires_at=str(raw["expires_at"]),
            receipt_closes_at=str(raw["receipt_closes_at"]),
        )


@dataclass(frozen=True)
class EnrollmentTask:
    enrollment_id: str
    consent_reference: str
    state: str
    started_at: str
    expires_at: str

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "EnrollmentTask":
        return cls(
            enrollment_id=str(raw["enrollment_id"]),
            consent_reference=str(raw["consent_reference"]),
            state=str(raw["state"]),
            started_at=str(raw["started_at"]),
            expires_at=str(raw["expires_at"]),
        )


@dataclass(frozen=True)
class ApiResponse:
    """Normalized Contract 1.1.0 `{ok, data, error, meta}` response."""

    status_code: int
    ok: bool
    data: dict[str, Any] | None
    error_code: str | None
    detail_code: str | None
    error_message: str | None
    request_id: str | None
    contract_version: str | None
    idempotent_replay: bool
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def is_uncertain_503(self) -> bool:
        return self.status_code == 503 or self.error_code == "SERVICE_UNAVAILABLE"


# ---------------------------------------------------------------------------
# Payload builders & strict validators (matching openapi.yaml 1.1.0)
# ---------------------------------------------------------------------------
def validate_r4_face_observation(payload: Mapping[str, Any], *, mock_mode: bool = True) -> None:
    """Validate an `R4FaceObservation` payload before sending to `POST /api/v1/lanes/events`."""
    _need(isinstance(payload, Mapping), "R4FaceObservation must be an object")
    keys = set(payload.keys())
    _need(_R4_FACE_REQUIRED <= keys <= _R4_FACE_ALL, f"Unexpected or missing R4FaceObservation keys: {sorted(keys)}")
    _need(payload["kind"] == "face", "kind must be 'face'")
    _need(payload["schema_version"] in ("1.0", "1.0.0"), "schema_version must be '1.0' or '1.0.0'")
    _need(payload["direction"] in _DIRECTIONS, "direction must be 'entry' or 'exit'")
    _need(payload["match_status"] in _MATCH_STATUSES, "match_status must be MATCH, NO_MATCH, or MULTIPLE")
    _need(payload["score_type"] in _SCORE_TYPES, "score_type must be cosine_similarity or probability")
    _need(_is_uuid(payload["event_id"]), "event_id must be a valid UUID")
    _need(isinstance(payload["occurred_at"], str) and bool(_UTC_RE.match(payload["occurred_at"])), "occurred_at must be UTC ISO-8601")

    for k in ("checkpoint_id", "lane_id", "source_id", "model_id"):
        v = payload[k]
        _need(isinstance(v, str) and bool(_ID_RE.match(v)), f"{k} does not match ^[A-Za-z0-9_.:-]{{1,80}}$")
    mv = payload["model_version"]
    _need(isinstance(mv, str) and bool(_MODEL_VERSION_RE.match(mv)), "model_version must match ^[A-Za-z0-9_.:-]{1,40}$")

    attempt_id = payload.get("attempt_id")
    _need(_is_uuid(attempt_id), "attempt_id must be a valid UUID from the work item")

    match_status = payload["match_status"]
    subject_ref = payload.get("subject_ref")
    score = payload.get("score")

    if match_status == "MATCH":
        _need(
            isinstance(subject_ref, str) and bool(_ID_RE.match(subject_ref)),
            "MATCH requires a valid subject_ref (the enrollment template_id)",
        )
        if mock_mode:
            _need(
                subject_ref.startswith("mock-"),
                "In mock_mode, MATCH subject_ref must be the 'mock-...' template_id from enrollment",
            )
        _need(
            isinstance(score, (int, float))
            and not isinstance(score, bool)
            and math.isfinite(score)
            and -1.0 <= float(score) <= 1.0,
            "MATCH requires a finite numeric score in [-1, 1] (e.g. 0.99 placeholder in mock_mode)",
        )
    else:
        _need(subject_ref is None, f"{match_status} must have subject_ref=null")
        _need(score is None, f"{match_status} must have score=null")

    trig = payload["trigger"]
    _need(isinstance(trig, Mapping) and set(trig.keys()) == {"source_id", "event_id"}, "trigger must have exact keys source_id and event_id")
    _need(isinstance(trig["source_id"], str) and bool(_ID_RE.match(trig["source_id"])), "trigger.source_id invalid")
    _need(_is_uuid(trig["event_id"]), "trigger.event_id must be a UUID")


def build_r4_face_observation(
    *,
    work_item: FaceWorkItem,
    source_id: str,
    match_status: str,
    model_id: str,
    model_version: str,
    subject_ref: str | None = None,
    score: float | None = None,
    score_type: str = "cosine_similarity",
    schema_version: str = "1.0.0",
    occurred_at: datetime | None = None,
    event_id: str | None = None,
    mock_mode: bool = True,
) -> dict[str, Any]:
    """Build and validate an `R4FaceObservation` for `POST /api/v1/lanes/events`."""
    wire_status = match_status if match_status in _MATCH_STATUSES else map_recognition_status_to_r4(match_status)
    if wire_status == "MATCH":
        wire_subject = subject_ref
        wire_score: float | None = MOCK_MATCH_SCORE if mock_mode else score
    else:
        wire_subject = None
        wire_score = None
    payload: dict[str, Any] = {
        "schema_version": schema_version,
        "kind": "face",
        "source_id": source_id,
        "event_id": event_id or str(uuid4()),
        "attempt_id": work_item.attempt_id,
        "occurred_at": _utc_iso(occurred_at),
        "checkpoint_id": work_item.checkpoint_id,
        "lane_id": work_item.lane_id,
        "direction": work_item.direction,
        "match_status": wire_status,
        "subject_ref": wire_subject,
        "score": wire_score,
        "score_type": score_type,
        "model_id": model_id,
        "model_version": model_version[:40],
        "trigger": work_item.trigger.to_dict(),
    }
    validate_r4_face_observation(payload, mock_mode=mock_mode)
    return payload


def validate_v1_heartbeat(payload: Mapping[str, Any]) -> None:
    """Validate a Contract 1.1.0 `POST /api/v1/devices/heartbeats` payload."""
    _need(isinstance(payload, Mapping), "Heartbeat must be an object")
    _need(set(payload.keys()) == _HB_ENVELOPE_KEYS, "Heartbeat envelope keys do not match Contract 1.1.0")
    _need(_is_uuid(payload["event_id"]), "event_id must be a UUID")
    _need(payload["schema_version"] == "1.0.0", "schema_version must be '1.0.0'")
    _need(payload["event_type"] == "device_heartbeat", "event_type must be 'device_heartbeat'")
    _need(isinstance(payload["occurred_at"], str) and bool(_UTC_RE.match(payload["occurred_at"])), "occurred_at must be UTC ISO-8601")
    _need(isinstance(payload["producer_id"], str) and bool(_PRODUCER_ID_RE.match(payload["producer_id"])), "producer_id invalid")
    _need(payload["correlation_id"] is None, "correlation_id must be null")

    data = payload["data"]
    _need(isinstance(data, Mapping), "data must be an object")
    dkeys = set(data.keys())
    _need(_HB_DATA_REQUIRED <= dkeys <= _HB_DATA_ALL, f"Unexpected or missing heartbeat data keys: {sorted(dkeys)}")
    _need(_is_uuid(data["boot_id"]), "data.boot_id must be a UUID")
    seq = data["sequence_number"]
    _need(isinstance(seq, int) and not isinstance(seq, bool) and 1 <= seq <= _MAX_SAFE_INT, "data.sequence_number must be int >= 1")

    if "status" in data:
        _need(data["status"] in _HB_STATUSES, "data.status must be online, degraded, or offline")
    if "uptime_seconds" in data:
        up = data["uptime_seconds"]
        _need(isinstance(up, int) and not isinstance(up, bool) and 0 <= up <= _MAX_SAFE_INT, "data.uptime_seconds must be int >= 0")
    for k in ("calibration_version", "firmware_version", "model_version"):
        if k in data:
            _need(isinstance(data[k], str) and bool(_HB_VERSION_RE.match(data[k])), f"data.{k} invalid")
    if "last_error_code" in data and data["last_error_code"] is not None:
        _need(isinstance(data["last_error_code"], str) and bool(_HB_VERSION_RE.match(data["last_error_code"])), "data.last_error_code invalid")


def build_v1_heartbeat(
    *,
    producer_id: str,
    boot_id: str,
    sequence_number: int,
    status: str = "online",
    uptime_seconds: int | None = None,
    model_version: str | None = None,
    firmware_version: str | None = None,
    calibration_version: str | None = None,
    last_error_code: str | None = None,
    occurred_at: datetime | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    """Build and validate a Contract 1.1.0 device heartbeat payload."""
    data: dict[str, Any] = {
        "boot_id": boot_id,
        "sequence_number": int(sequence_number),
        "status": status,
    }
    if uptime_seconds is not None:
        data["uptime_seconds"] = int(uptime_seconds)
    if model_version is not None:
        data["model_version"] = model_version
    if firmware_version is not None:
        data["firmware_version"] = firmware_version
    if calibration_version is not None:
        data["calibration_version"] = calibration_version
    if last_error_code is not None:
        data["last_error_code"] = last_error_code

    payload = {
        "event_id": event_id or str(uuid4()),
        "schema_version": "1.0.0",
        "event_type": "device_heartbeat",
        "occurred_at": _utc_iso(occurred_at),
        "producer_id": producer_id,
        "correlation_id": None,
        "data": data,
    }
    validate_v1_heartbeat(payload)
    return payload


def validate_enrollment_result(payload: Mapping[str, Any], *, mock_mode: bool = True) -> None:
    """Validate `DeviceResult` for `POST /api/v1/face-service/enrollments/{id}/result` (FIX-02 C5)."""
    _need(isinstance(payload, Mapping), "DeviceResult must be an object")
    keys = set(payload.keys())
    _need("status" in keys and keys <= _ENROLL_RESULT_KEYS, f"Unexpected keys in DeviceResult: {sorted(keys)}")
    status = payload["status"]
    _need(isinstance(status, str) and status in _ENROLL_RESULT_STATUSES, f"Invalid status: {status!r}")

    tid = payload.get("template_id")
    tver = payload.get("template_version")
    reason = payload.get("reason_code")

    for name, val in (("template_id", tid), ("template_version", tver), ("reason_code", reason)):
        if val is not None:
            _need(isinstance(val, str) and 1 <= len(val) <= 100, f"{name} must be a non-empty string <= 100 chars")

    if status == "processing":
        _need(tid is None and tver is None and reason is None, "processing must not include template_id, template_version, or reason_code")
    elif status == "completed":
        _need(tid is not None and tver is not None, "completed requires template_id and template_version")
        _need(reason is None, "completed must not include reason_code")
        if mock_mode:
            _need(str(tid).startswith("mock-"), "In mock_mode, template_id must start with 'mock-'")
    else:  # failed or rejected
        _need(reason is not None, f"{status} requires reason_code")
        _need(tid is None and tver is None, f"{status} must not include template_id or template_version")


def build_enrollment_result(
    status: str,
    *,
    template_id: str | None = None,
    template_version: str | int | None = None,
    reason_code: str | None = None,
    mock_mode: bool = True,
) -> dict[str, Any]:
    """Build and validate a Contract 1.1.0 enrollment result payload."""
    payload: dict[str, Any] = {"status": status}
    if template_id is not None:
        payload["template_id"] = str(template_id)
    if template_version is not None:
        payload["template_version"] = str(template_version)
    if reason_code is not None:
        payload["reason_code"] = str(reason_code)
    validate_enrollment_result(payload, mock_mode=mock_mode)
    return payload


# ---------------------------------------------------------------------------
# HTTP Client for all 5 frozen Contract 1.1.0 routes
# ---------------------------------------------------------------------------
TransportFn = Callable[[str, str, dict[str, str], bytes | None, float], tuple[int, dict[str, str], bytes]]


_DIRECT_OPENER = build_opener(ProxyHandler({}))


def _urllib_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout_s: float,
) -> tuple[int, dict[str, str], bytes]:
    req = Request(url, data=body, headers=headers, method=method)
    try:
        with _DIRECT_OPENER.open(req, timeout=timeout_s) as resp:
            return int(resp.status), dict(resp.headers.items()), resp.read()
    except HTTPError as exc:
        raw = exc.read() if exc.fp is not None else b""
        return int(exc.code), dict(exc.headers.items()) if exc.headers else {}, raw
    except URLError as exc:
        raise ConnectionError(f"Backend unreachable: {exc.reason}") from exc


def _parse_envelope(status_code: int, raw_bytes: bytes) -> ApiResponse:
    try:
        parsed = json.loads(raw_bytes.decode("utf-8")) if raw_bytes else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}
    ok = bool(parsed.get("ok", False)) and 200 <= status_code < 300
    data = parsed.get("data") if isinstance(parsed.get("data"), dict) else None
    err = parsed.get("error") if isinstance(parsed.get("error"), dict) else None
    meta = parsed.get("meta") if isinstance(parsed.get("meta"), dict) else {}

    error_code = str(err["code"]) if err and err.get("code") else None
    error_message = str(err["message"]) if err and err.get("message") else None
    detail_code = None
    if err and isinstance(err.get("details"), list) and err["details"]:
        first = err["details"][0]
        if isinstance(first, dict) and first.get("code"):
            detail_code = str(first["code"])

    return ApiResponse(
        status_code=status_code,
        ok=ok,
        data=data,
        error_code=error_code,
        detail_code=detail_code,
        error_message=error_message,
        request_id=str(meta["request_id"]) if meta.get("request_id") else None,
        contract_version=str(meta["contract_version"]) if meta.get("contract_version") else None,
        idempotent_replay=bool(meta.get("idempotent_replay", False)),
        raw=parsed,
    )


class SentryBackendV1Client:
    """HTTP client for the 5 frozen Contract 1.1.0 Face service endpoints.

    Never logs or exposes `device_key` in `repr()`.
    """

    def __init__(
        self,
        *,
        base_url: str,
        device_key: str,
        producer_id: str,
        timeout_seconds: float = 5.0,
        mock_mode: bool = True,
        boot_id: str | None = None,
        transport: TransportFn | None = None,
        clock: Callable[[], datetime] | None = None,
    ):
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url.startswith(("http://", "https://")):
            raise ContractV1Error("base_url must start with http:// or https://")
        if not device_key or not device_key.strip():
            raise ContractV1Error("device_key is required")
        if not _PRODUCER_ID_RE.match(producer_id):
            raise ContractV1Error("producer_id must match ^[a-z0-9][a-z0-9_-]{2,63}$")

        self.base_url = cleaned_url
        self._device_key = device_key.strip()
        self.producer_id = producer_id
        self.timeout_seconds = float(timeout_seconds)
        self.mock_mode = bool(mock_mode)
        self.boot_id = boot_id or str(uuid4())
        self._hb_seq = 0
        self._started_mono = time.monotonic()
        self._transport = transport or _urllib_transport
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def __repr__(self) -> str:
        return (
            f"SentryBackendV1Client(base_url={self.base_url!r}, "
            f"producer_id={self.producer_id!r}, mock_mode={self.mock_mode!r})"
        )

    def _request(self, method: str, path: str, payload: Mapping[str, Any] | None = None) -> ApiResponse:
        url = f"{self.base_url}{path}"
        headers = {
            "Authorization": f"Bearer {self._device_key}",
            "Accept": "application/json",
        }
        body: bytes | None = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        status_code, _resp_headers, raw = self._transport(method, url, headers, body, self.timeout_seconds)
        return _parse_envelope(status_code, raw)

    # 1. GET /api/v1/face-service/work
    def poll_work(self) -> tuple[list[FaceWorkItem], int, ApiResponse]:
        resp = self._request("GET", "/api/v1/face-service/work")
        if not resp.ok or resp.data is None:
            return [], 2, resp
        items = [FaceWorkItem.from_dict(item) for item in resp.data.get("items", [])]
        poll_after = int(resp.data.get("poll_after_seconds", 2))
        return items, max(1, poll_after), resp

    # 2. POST /api/v1/lanes/events
    def submit_face_observation(self, payload: Mapping[str, Any]) -> ApiResponse:
        validate_r4_face_observation(payload, mock_mode=self.mock_mode)
        return self._request("POST", "/api/v1/lanes/events", payload)

    # 3. GET /api/v1/face-service/enrollments
    def poll_enrollments(self) -> tuple[list[EnrollmentTask], int, ApiResponse]:
        resp = self._request("GET", "/api/v1/face-service/enrollments")
        if not resp.ok or resp.data is None:
            return [], 2, resp
        items = [EnrollmentTask.from_dict(item) for item in resp.data.get("items", [])]
        poll_after = int(resp.data.get("poll_after_seconds", 2))
        return items, max(1, poll_after), resp

    # 4. POST /api/v1/face-service/enrollments/{enrollment_id}/result
    def submit_enrollment_result(
        self,
        enrollment_id: str,
        *,
        status: str,
        template_id: str | None = None,
        template_version: str | int | None = None,
        reason_code: str | None = None,
    ) -> ApiResponse:
        _need(_is_uuid(enrollment_id), "enrollment_id must be a valid UUID")
        payload = build_enrollment_result(
            status,
            template_id=template_id,
            template_version=template_version,
            reason_code=reason_code,
            mock_mode=self.mock_mode,
        )
        return self._request("POST", f"/api/v1/face-service/enrollments/{enrollment_id}/result", payload)

    # 5. POST /api/v1/devices/heartbeats
    def send_heartbeat(
        self,
        *,
        status: str = "online",
        model_version: str | None = None,
        firmware_version: str | None = None,
        calibration_version: str | None = None,
        last_error_code: str | None = None,
    ) -> ApiResponse:
        self._hb_seq += 1
        uptime = int(max(0, time.monotonic() - self._started_mono))
        payload = build_v1_heartbeat(
            producer_id=self.producer_id,
            boot_id=self.boot_id,
            sequence_number=self._hb_seq,
            status=status,
            uptime_seconds=uptime,
            model_version=model_version,
            firmware_version=firmware_version,
            calibration_version=calibration_version,
            last_error_code=last_error_code,
            occurred_at=self._clock(),
        )
        return self._request("POST", "/api/v1/devices/heartbeats", payload)
