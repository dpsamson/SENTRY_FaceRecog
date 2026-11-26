"""Protected face-template cache (in-memory, synthetic) and the TemplatePort.

A template is a protected biometric derivative: one aggregated, versioned,
L2-normalized vector per user. This module never talks to a backend or database.
Real template storage/distribution has no approved contract yet, so the owner's
future adapter must implement `TemplatePort` behind this same interface.

Fail-closed rules:
* the store is pinned to one EmbeddingSpec; incompatible templates are refused;
* only ONE active template per user; a newer version supersedes the old one;
* revoking a user deletes every vector for that user and blocks reactivation,
  including after a snapshot/restore ("restart");
* `cache_version` changes on every change so consumers (matching) can drop caches.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

import numpy as np

from .embeddings import EmbeddingSpec, validate_vector

ACTIVE = "active"
SUPERSEDED = "superseded"
REVOKED = "revoked"


class TemplateError(ValueError):
    """Raised when a template cannot be activated, loaded or restored."""


@dataclass(frozen=True)
class TemplateRecord:
    """One validated template. The vector is hidden from repr/logs."""

    template_id: str | None
    user_id: str | None
    user_code: str
    version: int
    spec: EmbeddingSpec
    vector: np.ndarray = field(repr=False)
    source_image_ids: tuple[str, ...]
    approval_ref: str
    source_kind: str
    operation_id: str
    created_at: datetime
    exemplars: tuple[np.ndarray, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if self.version < 1:
            raise TemplateError("version must be >= 1")
        vec = np.array(self.vector, dtype=np.float32, copy=True)
        validate_vector(vec, self.spec)
        vec.setflags(write=False)
        object.__setattr__(self, "vector", vec)
        object.__setattr__(self, "source_image_ids", tuple(self.source_image_ids))
        checked_ex: list[np.ndarray] = []
        for ex in self.exemplars:
            ev = np.array(ex, dtype=np.float32, copy=True)
            validate_vector(ev, self.spec)
            ev.setflags(write=False)
            checked_ex.append(ev)
        object.__setattr__(self, "exemplars", tuple(checked_ex))


class TemplatePort(Protocol):
    """What matching needs: the compatible, currently active templates."""

    @property
    def cache_version(self) -> int: ...

    def active_templates(self) -> list[TemplateRecord]: ...


class InMemoryTemplateStore:
    """Synthetic template cache implementing TemplatePort."""

    def __init__(self, spec: EmbeddingSpec):
        self._spec = spec
        self._active: dict[str, TemplateRecord] = {}  # user_code -> record
        self._history: list[dict] = []  # metadata only, no vectors
        self._revoked_users: set[str] = set()
        self._cache_version = 0

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    @property
    def cache_version(self) -> int:
        return self._cache_version

    def active_templates(self) -> list[TemplateRecord]:
        return list(self._active.values())

    def active_for_user(self, user_code: str) -> TemplateRecord | None:
        return self._active.get(user_code)

    def is_revoked(self, user_code: str) -> bool:
        return user_code in self._revoked_users

    def latest_version(self, user_code: str) -> int:
        return max((h["version"] for h in self._history if h["user_code"] == user_code), default=0)

    def find_operation(self, operation_id: str) -> dict | None:
        """History entry (no vector) for a previously activated preparation operation."""
        for h in self._history:
            if h["operation_id"] == operation_id:
                return dict(h)
        return None

    def activate(self, record: TemplateRecord) -> None:
        """Make `record` the user's only active template. Validates before changing anything."""
        record.spec.require_compatible(self._spec)
        if record.user_code in self._revoked_users:
            raise TemplateError("User access is revoked; template refused")
        if any(h["template_id"] == record.template_id for h in self._history):
            raise TemplateError("Template ID was already used")
        if record.version <= self.latest_version(record.user_code):
            raise TemplateError("Template version must be newer than every earlier version")
        previous = self._active.get(record.user_code)
        if previous is not None:
            self._set_status(previous.template_id, SUPERSEDED)
        self._active[record.user_code] = record
        self._history.append({
            "template_id": record.template_id, "user_code": record.user_code,
            "version": record.version, "operation_id": record.operation_id, "status": ACTIVE,
        })
        self._cache_version += 1

    def revoke_user(self, user_code: str) -> int:
        """Withdraw a user: delete their vectors, block reactivation. Idempotent.

        Returns how many active templates were invalidated. Reinstating a user
        is deliberately not offered here; it needs new approval from the owner.
        """
        removed = self._active.pop(user_code, None)
        changed = removed is not None or user_code not in self._revoked_users
        self._revoked_users.add(user_code)
        for h in self._history:
            if h["user_code"] == user_code and h["status"] != REVOKED:
                h["status"] = REVOKED
        if changed:
            self._cache_version += 1
        return 1 if removed is not None else 0

    def snapshot(self) -> dict:
        """Persistable state, used to simulate a restart. Revocations survive it."""
        return {
            "spec": self._spec,
            "active": dict(self._active),
            "history": copy.deepcopy(self._history),
            "revoked_users": set(self._revoked_users),
            "cache_version": self._cache_version,
        }

    @classmethod
    def restore(cls, state: dict) -> "InMemoryTemplateStore":
        store = cls(state["spec"])
        revoked = set(state["revoked_users"])
        # Never trust a snapshot to bring a revoked user's vector back.
        store._active = {u: r for u, r in state["active"].items() if u not in revoked}
        store._history = copy.deepcopy(state["history"])
        store._revoked_users = revoked
        store._cache_version = int(state["cache_version"]) + 1
        return store

    def _set_status(self, template_id: str, status: str) -> None:
        for h in self._history:
            if h["template_id"] == template_id:
                h["status"] = status
                return
        raise TemplateError("Unknown template")