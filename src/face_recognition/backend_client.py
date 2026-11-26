"""Backend port, candidate in-process mock, HTTPS adapter seam, and WS-01 notice client.

The mock performs no network or database access, exposes no gallery and makes no
authorization decision. A receipt means "observation received", never "allowed".
Real HTTPS/WSS adapters remain blocked (`BackendNotApprovedError`) until approved
contracts, device authentication, and privacy controls exist.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence
from uuid import uuid4

from .events import (
    EventValidationError,
    canonical_json,
    parse_utc,
    validate_face_event,
    validate_heartbeat_event,
    validate_task,
)

_MESSAGES = {
    "FORBIDDEN": "You are not permitted to perform this operation.",
    "EVENT_ID_CONFLICT": "Event ID was already used with different content.",
    "ATTEMPT_EXPIRED": "The access attempt has expired.",
    "VALIDATION_ERROR": "Request validation failed.",
    "SERVICE_UNAVAILABLE": "The backend is temporarily unavailable.",
}
_FORBIDDEN_NOTICE_KEYS = {"image", "images", "embedding", "embeddings", "vector", "template_vector"}


class BackendNotApprovedError(RuntimeError):
    """Real backend mode is refused until approved contracts, auth and privacy exist."""


class BackendPort(Protocol):
    def assigned_tasks(self) -> list[dict]: ...

    def submit_face(self, event: dict) -> tuple[int, dict]: ...

    def submit_heartbeat(self, event: dict) -> tuple[int, dict]: ...


class MockFacePort:
    """Candidate-only mock of TASK polling, FACE delivery, and HEARTBEAT delivery."""

    def __init__(
        self,
        producer_id: str,
        tasks: list[dict],
        clock: Callable[[], datetime],
        validate: Callable[[dict], None] = validate_face_event,
    ):
        self.producer_id = producer_id
        self.tasks: dict[str, dict] = {}
        for t in tasks:
            validate_task(t)
            self.tasks[t["correlation_id"]] = deepcopy(t)
        self.clock = clock
        self.validate = validate
        self.receipts: dict[str, tuple[str, dict]] = {}
        self.heartbeat_receipts: dict[str, tuple[str, dict]] = {}
        self.available = True
        self.drop_next_response = False  # simulate timeout AFTER the backend accepted the event
        self.accepted_count = 0
        self.heartbeat_count = 0

    def _reply(self, status: int, data=None, code: str | None = None, replay: bool = False):
        return status, {
            "ok": code is None,
            "data": data,
            "error": None if code is None else {"code": code, "message": _MESSAGES[code], "details": []},
            "meta": {
                "request_id": str(uuid4()),
                "timestamp": self.clock().astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "contract_version": "1.0.0",
                "idempotent_replay": replay,
            },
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
        receipt = {
            "event_id": event_id,
            "correlation_id": event["correlation_id"],
            "state": "observation_received",
        }
        self.receipts[event_id] = (encoded, deepcopy(receipt))
        self.accepted_count += 1
        if self.drop_next_response:
            self.drop_next_response = False
            raise TimeoutError("Synthetic timeout after acceptance")
        return self._reply(202, deepcopy(receipt))

    def submit_heartbeat(self, event: dict) -> tuple[int, dict]:
        """Candidate POST /api/v1/devices/heartbeats (202 first, 200 exact replay, 409 conflict)."""
        if not self.available:
            return self._reply(503, code="SERVICE_UNAVAILABLE")
        try:
            validate_heartbeat_event(event)
            encoded = canonical_json(event)
        except ValueError:
            return self._reply(422, code="VALIDATION_ERROR")
        if event["producer_id"] != self.producer_id:
            return self._reply(403, code="FORBIDDEN")
        event_id = event["event_id"]
        if event_id in self.heartbeat_receipts:
            prior, receipt = self.heartbeat_receipts[event_id]
            if encoded != prior:
                return self._reply(409, code="EVENT_ID_CONFLICT")
            return self._reply(200, deepcopy(receipt), replay=True)
        receipt = {
            "event_id": event_id,
            "correlation_id": None,
            "state": "heartbeat_received",
        }
        self.heartbeat_receipts[event_id] = (encoded, deepcopy(receipt))
        self.heartbeat_count += 1
        return self._reply(202, deepcopy(receipt))


@dataclass(frozen=True)
class HttpsAdapterConfig:
    """Validated runtime settings for the future real HTTPS adapter (never logged)."""

    base_url: str
    producer_id: str
    device_token: str = field(repr=False)
    tls_ca_file: Path
    timeout_seconds: float = 5.0

    def __post_init__(self) -> None:
        if not self.base_url.startswith("https://"):
            raise ValueError("Real backend base_url must use validated https://")
        if not self.producer_id.strip():
            raise ValueError("producer_id is required")
        if not self.device_token.strip():
            raise ValueError("Runtime device_token is required")
        if not Path(self.tls_ca_file).is_file():
            raise ValueError("tls_ca_file must point to an existing CA bundle")
        if self.timeout_seconds <= 0 or self.timeout_seconds > 30:
            raise ValueError("timeout_seconds must be in (0, 30]")


class HttpsFacePort:
    """Replaceable HTTPS adapter seam implementing `BackendPort`.

    Refuses all network calls while backend contracts, device provisioning, and
    privacy approvals remain open (blockers B03/B04/B05).
    """

    def __init__(self, config: HttpsAdapterConfig):
        self._config = config

    def _refuse(self) -> None:
        raise BackendNotApprovedError(
            "Real HTTPS backend adapter is disabled: approved FACE/TASK/HEARTBEAT contracts, "
            "device authentication, and privacy approval are required."
        )

    def assigned_tasks(self) -> list[dict]:
        self._refuse()

    def submit_face(self, event: dict) -> tuple[int, dict]:
        validate_face_event(event)
        self._refuse()

    def submit_heartbeat(self, event: dict) -> tuple[int, dict]:
        validate_heartbeat_event(event)
        self._refuse()


def create_backend(mode: str, **kwargs) -> BackendPort:
    """Mock mode only. Real mode is refused until approved contracts and controls exist."""
    if mode == "mock":
        return MockFacePort(**kwargs)
    raise BackendNotApprovedError(
        "Real backend mode is blocked: approved task/observation contracts, device authentication "
        "and privacy approval are required."
    )


# ------------------------------------------------ WS-01 notice client seam
class NoticeStream(Protocol):
    """Injected WebSocket notice stream (WS-01 / §7.11) carrying small notices only."""

    @property
    def connected(self) -> bool: ...

    def next_notice(self) -> dict[str, Any] | None: ...


class MockNoticeStream:
    """In-process fake WebSocket stream for unit/contract tests."""

    def __init__(self, notices: Sequence[dict[str, Any] | str] = ()):
        self._queue: deque[dict[str, Any] | str] = deque(notices)
        self._connected = True
        self.close_code: int | None = None

    @property
    def connected(self) -> bool:
        return self._connected

    def push(self, item: dict[str, Any] | str) -> None:
        self._queue.append(item)

    def next_notice(self) -> dict[str, Any] | None:
        if not self._connected or not self._queue:
            return None
        item = self._queue.popleft()
        if isinstance(item, str) and item.startswith("close:"):
            self._connected = False
            self.close_code = int(item.split(":", 1)[1])
            raise ConnectionError(f"WebSocket closed with code {self.close_code}")
        return deepcopy(item)  # type: ignore[arg-type]


class TaskAndInvalidationClient:
    """Consumes WS-01 notices with deduplication, version checks, and polling fallback.

    Per agreement.md §5.4 & §6.2:
    - Receives small notices (`capture_task`, `template_invalidation`) over WS.
    - Never accepts images, embeddings, or personal data in notices.
    - Deduplicates `event_id`s and ignores stale `resource_version`s.
    - Falls back to `backend.assigned_tasks()` whenever WS is disconnected or
      signals `resync_required`.
    """

    def __init__(
        self,
        *,
        backend: BackendPort,
        stream: NoticeStream | None = None,
        on_invalidate_user: Callable[[str], Any] | None = None,
    ):
        self._backend = backend
        self._stream = stream
        self._on_invalidate = on_invalidate_user
        self._seen_event_ids: set[str] = set()
        self._latest_versions: dict[tuple[str, str], int] = {}
        self.used_polling_fallback = False
        self.invalidated_users: list[str] = []

    def _reject_biometrics(self, obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k).lower() in _FORBIDDEN_NOTICE_KEYS:
                    raise EventValidationError(f"WS notice must not contain biometric field '{k}'")
                self._reject_biometrics(v)
        elif isinstance(obj, list):
            for item in obj:
                self._reject_biometrics(item)

    def fetch_tasks_and_apply_notices(self) -> list[dict]:
        """Drain WS notices; fall back to REST polling if WS is unavailable or requests resync."""
        self.used_polling_fallback = False
        if self._stream is None or not self._stream.connected:
            self.used_polling_fallback = True
            return self._backend.assigned_tasks()

        tasks: list[dict] = []
        needs_resync = False
        while True:
            try:
                notice = self._stream.next_notice()
            except ConnectionError:
                needs_resync = True
                break
            if notice is None:
                break
            self._reject_biometrics(notice)
            eid = str(notice.get("event_id", ""))
            if eid and eid in self._seen_event_ids:
                continue
            if eid:
                self._seen_event_ids.add(eid)

            rtype = str(notice.get("resource_type", ""))
            rid = str(notice.get("resource_id", ""))
            rver = notice.get("resource_version")
            if rtype and rid and isinstance(rver, int):
                key = (rtype, rid)
                if rver <= self._latest_versions.get(key, 0):
                    continue
                self._latest_versions[key] = rver

            if notice.get("resync_required"):
                needs_resync = True

            if rtype == "capture_task" and isinstance(notice.get("task"), dict):
                task = notice["task"]
                validate_task(task)
                tasks.append(deepcopy(task))
            elif rtype == "template_invalidation":
                user_code = str(notice.get("user_code") or rid)
                if user_code:
                    self.invalidated_users.append(user_code)
                    if self._on_invalidate is not None:
                        self._on_invalidate(user_code)

        if needs_resync:
            self.used_polling_fallback = True
            polled = self._backend.assigned_tasks()
            seen_corrs = {t["correlation_id"] for t in tasks}
            for t in polled:
                if t["correlation_id"] not in seen_corrs:
                    tasks.append(t)
        return tasks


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
