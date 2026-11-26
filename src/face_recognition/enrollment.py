"""Controlled enrollment preparation (SYNTHETIC mode only for now).

Turns approved enrollment-session embeddings into ONE versioned template per
user and stages only non-biometric metadata through a replaceable
`EnrollmentPort`. It never creates official users, never connects to a
database and never sends vectors or images anywhere.

Real enrollment is refused until the privacy custodian approves purpose-specific
consent and the owner supplies an approved template storage/enrollment contract.
The metadata below is a LOCAL format, not an HTTP DTO: no enrollment endpoint
exists yet.

Order of effects (fail-closed): validate -> stage metadata -> owner acknowledgment
-> activate in the cache. If staging fails or times out nothing is activated, and
retrying the same preparation reuses the same operation ID.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Mapping, Protocol, Sequence
from uuid import UUID, uuid5

import numpy as np

from .embeddings import Embedding, l2_normalize
from .templates import InMemoryTemplateStore, TemplateRecord

_USER_CODE = re.compile(r"^U[0-9]{3,8}$")
_TEMPLATE_NS = UUID("5b1b6f60-3a7e-4d63-9a43-0c1f7f6d2e11")  # fixed namespace for synthetic template IDs
_FORBIDDEN_KEYS = {"vector", "embedding", "embeddings", "image", "images", "template_vector"}
ENROLLMENT_STAGED = "enrollment_staged"
WITHDRAWAL_STAGED = "withdrawal_staged"


class EnrollmentError(ValueError):
    """The enrollment request is refused (validation, approval or scope)."""


class EnrollmentNotApprovedError(RuntimeError):
    """Real enrollment is blocked until consent, privacy approval and an owner contract exist."""


class EnrollmentConflict(ValueError):
    """The same operation ID was staged earlier with different content."""


@dataclass(frozen=True)
class EnrollmentSample:
    """One embedded enrollment image. The vector is hidden from repr/logs."""

    image_id: str
    user_code: str
    embedding: Embedding = field(repr=False)
    quality: float
    approval_ref: str
    split: str = "enrollment"
    source_kind: str = "synthetic"
    approved_usage_scope: tuple[str, ...] = ("enrollment",)


@dataclass(frozen=True)
class EnrollmentResult:
    user_code: str
    template_id: str
    version: int
    operation_id: str
    state: str  # "activated" | "already_enrolled"
    samples_used: int
    samples_rejected_low_quality: int


class EnrollmentPort(Protocol):
    """Owner-controlled staging/acknowledgment. Replaceable; no HTTP contract exists yet."""

    def stage(self, operation_id: str, metadata: dict) -> dict: ...

    def stage_withdrawal(self, operation_id: str, metadata: dict) -> dict: ...


def _assert_no_biometrics(obj, path: str = "metadata") -> None:
    if isinstance(obj, np.ndarray) or isinstance(obj, (bytes, bytearray)):
        raise ValueError(f"Biometric data must not be staged ({path})")
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k).lower() in _FORBIDDEN_KEYS:
                raise ValueError(f"Biometric field must not be staged ({path}.{k})")
            _assert_no_biometrics(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_no_biometrics(v, f"{path}[{i}]")


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


class MockEnrollmentPort:
    """In-process stand-in for the owner's enrollment storage. No network, no database.

    Idempotent per operation ID: identical replay returns the earlier acknowledgment,
    changed content raises EnrollmentConflict. Fault switches simulate outages and a
    timeout AFTER acceptance. Local operation IDs are not a claimed HTTP protocol.
    """

    def __init__(self) -> None:
        self.available = True
        self.drop_next_ack = False
        self.accepted_count = 0
        self.staged: dict[str, dict] = {}
        self._ops: dict[str, tuple[str, dict]] = {}

    def stage(self, operation_id: str, metadata: dict) -> dict:
        return self._accept(operation_id, metadata, ENROLLMENT_STAGED)

    def stage_withdrawal(self, operation_id: str, metadata: dict) -> dict:
        return self._accept(operation_id, metadata, WITHDRAWAL_STAGED)

    def _accept(self, operation_id: str, metadata: dict, state: str) -> dict:
        if not self.available:
            raise ConnectionError("Synthetic enrollment port unavailable")
        _assert_no_biometrics(metadata)
        body = _canonical(metadata)
        prior = self._ops.get(operation_id)
        if prior is not None:
            if prior[0] != body:
                raise EnrollmentConflict("Operation ID reused with different content")
            return {**prior[1], "replayed": True}
        ack = {"operation_id": operation_id, "state": state, "replayed": False}
        self._ops[operation_id] = (body, dict(ack))
        self.staged[operation_id] = json.loads(body)
        self.accepted_count += 1
        if self.drop_next_ack:
            self.drop_next_ack = False
            raise TimeoutError("Synthetic timeout after acceptance")
        return ack


def _utc_z(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class EnrollmentService:
    """Prepares, versions and withdraws templates for approved, mapped users only."""

    def __init__(
        self,
        *,
        store: InMemoryTemplateStore,
        port: EnrollmentPort,
        user_map: Mapping[str, str],
        clock: Callable[[], datetime],
        mode: str = "synthetic",
        min_samples: int = 3,
        min_quality: float = 0.5,
    ):
        if mode != "synthetic":
            raise EnrollmentNotApprovedError(
                "Real enrollment is blocked: purpose-specific consent, privacy approval and an "
                "approved owner enrollment/template contract are required."
            )
        if min_samples < 1 or not (0.0 <= min_quality <= 1.0):
            raise EnrollmentError("Invalid min_samples/min_quality")
        for code, user_id in user_map.items():
            if not _USER_CODE.match(code):
                raise EnrollmentError("user_map contains an invalid user code")
            UUID(user_id)  # raises ValueError for a non-UUID
        self._store = store
        self._port = port
        self._user_map = dict(user_map)
        self._clock = clock
        self._min_samples = min_samples
        self._min_quality = min_quality

    # ------------------------------------------------------------------ enroll
    def enroll(self, user_code: str, samples: Sequence[EnrollmentSample]) -> EnrollmentResult:
        """Prepare (or re-prepare) the user's template. Raises EnrollmentError on refusal.

        ConnectionError/TimeoutError from the port propagate with nothing activated;
        call again with the same samples and the same operation is reused.
        """
        user_id = self._user_map.get(user_code)
        if user_id is None:
            raise EnrollmentError("No approved identity mapping for this user code")
        if self._store.is_revoked(user_code):
            raise EnrollmentError("User access was withdrawn; enrollment refused")
        usable, rejected = self._validate(user_code, samples)

        image_ids = sorted(s.image_id for s in usable)
        spec = self._store.spec
        operation_id = hashlib.sha256(_canonical({
            "user_code": user_code, "image_ids": image_ids,
            "model_version": spec.model_version, "preprocessing_version": spec.preprocessing_version,
        }).encode()).hexdigest()

        existing = self._store.find_operation(operation_id)
        if existing is not None:
            return EnrollmentResult(user_code, existing["template_id"], existing["version"],
                                    operation_id, "already_enrolled", len(usable), rejected)

        vector = self._aggregate(usable)
        version = self._store.latest_version(user_code) + 1
        template_id = str(uuid5(_TEMPLATE_NS, f"{user_code}:{version}:{operation_id}"))
        approval_ref = usable[0].approval_ref
        prepared_at = self._clock()

        metadata = {  # local, non-biometric; not an HTTP DTO
            "user_code": user_code, "user_id": user_id, "face_template_id": template_id,
            "template_version": version, "source_image_ids": image_ids,
            "model_version": spec.model_version, "preprocessing_version": spec.preprocessing_version,
            "vector_dimension": spec.dim, "metric": spec.metric, "normalized": spec.normalized,
            "source_kind": "synthetic", "approval_ref": approval_ref,
            "status": "pending_activation", "prepared_at": _utc_z(prepared_at),
        }
        ack = self._port.stage(operation_id, metadata)  # may raise; nothing is active yet
        if ack.get("operation_id") != operation_id or ack.get("state") != ENROLLMENT_STAGED:
            raise EnrollmentError("Enrollment acknowledgment did not match the staged operation")

        self._store.activate(TemplateRecord(
            template_id=template_id, user_id=user_id, user_code=user_code, version=version,
            spec=spec, vector=vector, source_image_ids=tuple(image_ids), approval_ref=approval_ref,
            source_kind="synthetic", operation_id=operation_id, created_at=prepared_at,
        ))
        return EnrollmentResult(user_code, template_id, version, operation_id, "activated",
                                len(usable), rejected)

    # --------------------------------------------------------------- withdraw
    def withdraw(self, user_code: str, approval_ref: str) -> dict:
        """Block the user first, then ask the owner to acknowledge. Safe to repeat.

        The returned receipt is non-biometric. If the owner port is unreachable the
        user stays blocked locally and the state is `revoked_ack_pending`; call again
        later to obtain the acknowledgment.
        """
        user_id = self._user_map.get(user_code)
        if user_id is None:
            raise EnrollmentError("No approved identity mapping for this user code")
        if not approval_ref:
            raise EnrollmentError("approval_ref is required")
        invalidated = self._store.revoke_user(user_code)  # stop matching before anything else
        operation_id = hashlib.sha256(_canonical(
            {"withdraw": user_code, "approval_ref": approval_ref}).encode()).hexdigest()
        metadata = {"user_code": user_code, "user_id": user_id, "status": "revoked",
                    "approval_ref": approval_ref, "revoked_at": _utc_z(self._clock())}
        try:
            self._port.stage_withdrawal(operation_id, metadata)
            state = "revoked_acknowledged"
        except (ConnectionError, TimeoutError):
            state = "revoked_ack_pending"
        return {"user_code": user_code, "state": state, "templates_invalidated": invalidated,
                "cache_version": self._store.cache_version, "operation_id": operation_id}

    # --------------------------------------------------------------- internals
    def _validate(self, user_code: str, samples: Sequence[EnrollmentSample]):
        if not samples:
            raise EnrollmentError("No samples supplied")
        seen: set[str] = set()
        approvals: set[str] = set()
        usable: list[EnrollmentSample] = []
        rejected = 0
        for s in samples:
            if s.user_code != user_code:
                raise EnrollmentError("Sample belongs to a different user code")
            if s.split != "enrollment":
                raise EnrollmentError("Only enrollment-split samples may be enrolled")
            if "enrollment" not in s.approved_usage_scope:
                raise EnrollmentError("Sample is not approved for enrollment")
            if s.source_kind != "synthetic":
                raise EnrollmentError("Only synthetic samples are accepted in synthetic mode")
            if not s.approval_ref:
                raise EnrollmentError("Sample has no approval reference")
            if not s.image_id or s.image_id in seen:
                raise EnrollmentError("Missing or duplicate image_id")
            seen.add(s.image_id)
            approvals.add(s.approval_ref)
            s.embedding.spec.require_compatible(self._store.spec)  # EmbeddingError -> refusal
            if not math.isfinite(s.quality) or not (0.0 <= s.quality <= 1.0):
                raise EnrollmentError("Sample quality must be a finite number in [0, 1]")
            if s.quality < self._min_quality:
                rejected += 1
                continue
            usable.append(s)
        if len(approvals) != 1:
            raise EnrollmentError("All samples must share one approval reference")
        if len(usable) < self._min_samples:
            raise EnrollmentError(
                f"Need at least {self._min_samples} samples of sufficient quality, got {len(usable)}")
        return usable, rejected

    @staticmethod
    def _aggregate(samples: Sequence[EnrollmentSample]) -> np.ndarray:
        weights = np.array([s.quality for s in samples], dtype=np.float64)
        stack = np.stack([s.embedding.vector.astype(np.float64) for s in samples])
        mean = (weights[:, None] * stack).sum(axis=0) / weights.sum()
        return l2_normalize(mean)  # raises EmbeddingError on a degenerate (zero) mean