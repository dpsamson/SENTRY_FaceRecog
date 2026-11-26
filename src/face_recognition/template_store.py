"""Local protected template store (Phase 5A demo adapter).

Implements `EnrollmentPort` and `TemplatePort` backed by AES-256-GCM encrypted
template files on disk, outside Git/LFS/CI artifacts:

    <PRIVATE_TEMPLATE_ROOT>/
      templates/<user_code>/v<N>.enc   # AES-256-GCM encrypted vector payload
      index.json                       # non-biometric metadata only

No approved backend template storage or distribution contract exists yet, so
this adapter serves as a replaceable demo stand-in. `staged_demo` templates
load ONLY when `demo_mode=True` is explicitly selected; real mode (`demo_mode=False`)
accepts only `active` templates that carry official non-null `user_id` and
`face_template_id`.
"""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping, Sequence

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import numpy as np

from .embeddings import EmbeddingSpec, validate_vector
from .enrollment import (
    ENROLLMENT_STAGED,
    WITHDRAWAL_STAGED,
    EnrollmentConflict,
    _assert_no_biometrics,
    _canonical,
)
from .templates import REVOKED, SUPERSEDED, TemplateError, TemplateRecord

_MAGIC = b"SFT1"
_NONCE_BYTES = 12
_KEY_BYTES = 32
_USER_CODE_RE = re.compile(r"^U[0-9]{3,8}$")

STAGED_DEMO = "staged_demo"
ACTIVE_OFFICIAL = "active"


class TemplateStoreError(TemplateError):
    """Raised when encrypted template storage, decryption, or policy fails."""


def generate_store_key() -> bytes:
    """Generate a random 256-bit (32-byte) AES-GCM key."""
    return AESGCM.generate_key(bit_length=256)


def parse_key_material(raw: str | bytes) -> bytes:
    """Decode a 32-byte key from raw bytes, 64-char hex, or URL-safe/standard base64."""
    if isinstance(raw, (bytes, bytearray)):
        key = bytes(raw)
        if len(key) != _KEY_BYTES:
            raise TemplateStoreError(f"AES-256-GCM key must be {_KEY_BYTES} bytes, got {len(key)}")
        return key
    text = raw.strip()
    if not text:
        raise TemplateStoreError("Template store key material is empty")
    if len(text) == _KEY_BYTES * 2 and all(c in "0123456789abcdefABCDEF" for c in text):
        return bytes.fromhex(text)
    for decoder in (base64.urlsafe_b64decode, base64.b64decode):
        try:
            padded = text + "=" * (-len(text) % 4)
            decoded = decoder(padded.encode("ascii"))
            if len(decoded) == _KEY_BYTES:
                return decoded
        except Exception:
            continue
    raise TemplateStoreError("Template store key must decode to exactly 32 bytes (hex or base64)")


def load_key_from_ref(key_ref: str | None = None, *, env: Mapping[str, str] | None = None) -> bytes:
    """Resolve a 32-byte key from `TEMPLATE_STORE_KEY_REF`.

    Supported reference formats:
    - `env:<ENV_VAR_NAME>` — read base64/hex key from that environment variable
    - `file:<PATH>` — read base64/hex/raw key from a restricted local key file
    - `<PATH>` — if `key_ref` points to an existing file on disk
    """
    environ = os.environ if env is None else env
    ref = key_ref if key_ref is not None else environ.get("TEMPLATE_STORE_KEY_REF", "")
    ref = ref.strip()
    if not ref:
        raise TemplateStoreError("TEMPLATE_STORE_KEY_REF is not set")
    if ref.startswith("env:"):
        var_name = ref[4:].strip()
        if not var_name or var_name not in environ:
            raise TemplateStoreError("Referenced key environment variable is not set")
        return parse_key_material(environ[var_name])
    if ref.startswith("file:"):
        path = Path(ref[5:].strip())
        if not path.is_file():
            raise TemplateStoreError("Referenced key file does not exist")
        raw = path.read_bytes()
        return raw if len(raw) == _KEY_BYTES else parse_key_material(raw.decode("utf-8"))
    path = Path(ref)
    if path.is_file():
        raw = path.read_bytes()
        return raw if len(raw) == _KEY_BYTES else parse_key_material(raw.decode("utf-8"))
    raise TemplateStoreError("Invalid TEMPLATE_STORE_KEY_REF; use 'env:<VAR>' or 'file:<PATH>'")


def _module_repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / ".git").exists():
            return candidate
    return here.parents[2]


def _is_inside_git_repo(path: Path) -> bool:
    resolved = path.resolve()
    module_root = _module_repo_root()
    if resolved == module_root or module_root in resolved.parents:
        return True
    temp_root = Path(tempfile.gettempdir()).resolve()
    if resolved == temp_root or temp_root in resolved.parents:
        return False
    home = Path.home().resolve()
    for candidate in (resolved, *resolved.parents):
        if candidate == home:
            break
        if (candidate / ".git").exists():
            return True
    return False


def _utc_z(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def _aad_bytes(
    *,
    user_code: str,
    version: int,
    model_version: str,
    preprocessing_version: str,
    dimension: int,
) -> bytes:
    return _canonical({
        "user_code": user_code,
        "template_version": version,
        "model_version": model_version,
        "preprocessing_version": preprocessing_version,
        "dimension": dimension,
    }).encode("utf-8")


def _encrypt_payload(
    key: bytes,
    vector: np.ndarray,
    exemplars: Sequence[np.ndarray],
    aad: bytes,
) -> bytes:
    payload = {
        "vector": [float(x) for x in vector.astype(np.float32).tolist()],
        "exemplars": [[float(x) for x in ex.astype(np.float32).tolist()] for ex in exemplars],
    }
    plaintext = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    nonce = os.urandom(_NONCE_BYTES)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, aad)
    return _MAGIC + nonce + ciphertext


def _decrypt_payload(key: bytes, blob: bytes, aad: bytes) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    if len(blob) < len(_MAGIC) + _NONCE_BYTES + 16 or not blob.startswith(_MAGIC):
        raise TemplateStoreError("Corrupt encrypted template payload")
    nonce = blob[len(_MAGIC):len(_MAGIC) + _NONCE_BYTES]
    ciphertext = blob[len(_MAGIC) + _NONCE_BYTES:]
    try:
        plaintext = AESGCM(key).decrypt(nonce, ciphertext, aad)
    except InvalidTag as exc:
        raise TemplateStoreError("Template decryption failed (wrong key or tampered payload)") from exc
    try:
        data = json.loads(plaintext.decode("utf-8"))
        vector = np.asarray(data["vector"], dtype=np.float32)
        exemplars = tuple(np.asarray(ex, dtype=np.float32) for ex in data.get("exemplars", ()))
    except (KeyError, TypeError, ValueError, UnicodeDecodeError) as exc:
        raise TemplateStoreError("Decrypted template payload is malformed") from exc
    return vector, exemplars


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class LocalProtectedTemplateStore:
    """AES-256-GCM encrypted local template store implementing TemplatePort & EnrollmentPort."""

    def __init__(
        self,
        root: str | Path,
        *,
        spec: EmbeddingSpec,
        key: bytes | None = None,
        key_ref: str | None = None,
        demo_mode: bool = True,
        allow_in_repo: bool = False,
        model_sha256: str = "",
    ):
        self._root = Path(root).resolve()
        if not allow_in_repo and _is_inside_git_repo(self._root):
            raise TemplateStoreError(
                "PRIVATE_TEMPLATE_ROOT must be outside any Git repository"
            )
        self._spec = spec
        self._key = parse_key_material(key) if key is not None else load_key_from_ref(key_ref)
        self._demo_mode = bool(demo_mode)
        self._model_sha256 = str(model_sha256)
        self._index_path = self._root / "index.json"
        self._templates_dir = self._root / "templates"
        self._ops: dict[str, tuple[str, dict]] = {}
        self.accepted_count = 0
        self.available = True
        self._cache_version = 0

        self._root.mkdir(parents=True, exist_ok=True)
        self._templates_dir.mkdir(parents=True, exist_ok=True)
        self._index = self._load_or_init_index()
        self._cache_version = int(self._index.get("cache_version", 0))

    @property
    def root(self) -> Path:
        return self._root

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    @property
    def demo_mode(self) -> bool:
        return self._demo_mode

    @property
    def cache_version(self) -> int:
        return self._cache_version

    def _load_or_init_index(self) -> dict[str, Any]:
        if not self._index_path.is_file():
            data: dict[str, Any] = {
                "store_version": "local-protected-1",
                "cache_version": 0,
                "revoked_users": [],
                "entries": [],
            }
            self._persist_index(data)
            return data
        try:
            data = json.loads(self._index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TemplateStoreError("Unable to read template store index.json") from exc
        if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
            raise TemplateStoreError("Invalid template store index.json structure")
        _assert_no_biometrics(data, "index")
        data.setdefault("revoked_users", [])
        data.setdefault("cache_version", 0)
        return data

    def _persist_index(self, data: dict[str, Any]) -> None:
        _assert_no_biometrics(data, "index")
        raw = json.dumps(data, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
        _write_atomic(self._index_path, raw)

    def _template_file(self, user_code: str, version: int) -> Path:
        if not _USER_CODE_RE.match(user_code):
            raise TemplateStoreError("Invalid user_code")
        path = (self._templates_dir / user_code / f"v{int(version)}.enc").resolve()
        if self._templates_dir.resolve() not in path.parents:
            raise TemplateStoreError("Template path escapes store root")
        return path

    # ----------------------------------------------------------------- queries
    def is_revoked(self, user_code: str) -> bool:
        return user_code in set(self._index["revoked_users"])

    def latest_version(self, user_code: str) -> int:
        return max(
            (int(e["template_version"]) for e in self._index["entries"] if e["user_code"] == user_code),
            default=0,
        )

    def metadata_entries(self, user_code: str | None = None) -> list[dict[str, Any]]:
        """Return copies of non-biometric index entries."""
        entries = self._index["entries"]
        if user_code is not None:
            entries = [e for e in entries if e["user_code"] == user_code]
        return [dict(e) for e in entries]

    def _entry_is_loadable(self, entry: Mapping[str, Any]) -> bool:
        if entry["user_code"] in set(self._index["revoked_users"]):
            return False
        status = entry.get("status")
        if self._demo_mode:
            return status in (STAGED_DEMO, ACTIVE_OFFICIAL)
        # Real mode accepts ONLY active templates with official non-null IDs.
        return (
            status == ACTIVE_OFFICIAL
            and bool(entry.get("user_id"))
            and bool(entry.get("face_template_id"))
        )

    def _entry_spec(self, entry: Mapping[str, Any]) -> EmbeddingSpec:
        return EmbeddingSpec(
            model_version=str(entry["model_version"]),
            dim=int(entry["dimension"]),
            preprocessing_version=str(entry["preprocessing_version"]),
            metric=str(entry["metric"]),
            normalized=(entry.get("normalization") == "l2"),
        )

    def _load_record(self, entry: Mapping[str, Any]) -> TemplateRecord:
        entry_spec = self._entry_spec(entry)
        entry_spec.require_compatible(self._spec)
        path = self._template_file(entry["user_code"], int(entry["template_version"]))
        if not path.is_file():
            raise TemplateStoreError(
                f"Encrypted template file missing for {entry['user_code']} v{entry['template_version']}"
            )
        aad = _aad_bytes(
            user_code=entry["user_code"],
            version=int(entry["template_version"]),
            model_version=entry_spec.model_version,
            preprocessing_version=entry_spec.preprocessing_version,
            dimension=entry_spec.dim,
        )
        vector, exemplars = _decrypt_payload(self._key, path.read_bytes(), aad)
        validate_vector(vector, entry_spec)
        return TemplateRecord(
            template_id=entry.get("face_template_id") or entry["registration_id"],
            user_id=entry.get("user_id"),
            user_code=entry["user_code"],
            version=int(entry["template_version"]),
            spec=entry_spec,
            vector=vector,
            source_image_ids=tuple(entry.get("source_image_ids", ())),
            approval_ref=str(entry["consent_ref"]),
            source_kind=str(entry.get("source_kind", "registration")),
            operation_id=str(entry["registration_id"]),
            created_at=_parse_utc(str(entry["created_at"])),
            exemplars=exemplars,
        )

    def active_templates(self) -> list[TemplateRecord]:
        """TemplatePort: return all compatible, loadable, non-revoked active templates."""
        records: list[TemplateRecord] = []
        for entry in self._index["entries"]:
            if not self._entry_is_loadable(entry):
                continue
            entry_spec = self._entry_spec(entry)
            try:
                entry_spec.require_compatible(self._spec)
            except Exception:
                # Never match a template from another model/preprocessing/dimension version (R6).
                continue
            records.append(self._load_record(entry))
        return records

    def active_for_user(self, user_code: str) -> TemplateRecord | None:
        for entry in self._index["entries"]:
            if entry["user_code"] == user_code and self._entry_is_loadable(entry):
                return self._load_record(entry)
        return None

    # -------------------------------------------------------------- mutations
    def save_template(
        self,
        *,
        registration_id: str,
        user_code: str,
        vector: np.ndarray,
        spec: EmbeddingSpec,
        sample_count: int,
        consent_ref: str,
        created_at: datetime,
        exemplars: Sequence[np.ndarray] = (),
        user_id: str | None = None,
        face_template_id: str | None = None,
        status: str = STAGED_DEMO,
        model_sha256: str | None = None,
        source_kind: str = "synthetic",
        source_image_ids: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Encrypt and persist a new template version; supersedes any prior version."""
        if not _USER_CODE_RE.match(user_code):
            raise TemplateStoreError("Invalid user_code")
        if self.is_revoked(user_code):
            raise TemplateStoreError("User access is revoked; template refused")
        if status not in (STAGED_DEMO, ACTIVE_OFFICIAL):
            raise TemplateStoreError(f"Unsupported template status: {status!r}")
        if status == ACTIVE_OFFICIAL and (not user_id or not face_template_id):
            raise TemplateStoreError("Active official templates require non-null user_id and face_template_id")
        if not consent_ref:
            raise TemplateStoreError("consent_ref is required")
        spec.require_compatible(self._spec)

        vec = np.array(vector, dtype=np.float32, copy=True)
        validate_vector(vec, spec)
        checked_exemplars: list[np.ndarray] = []
        for ex in exemplars:
            ev = np.array(ex, dtype=np.float32, copy=True)
            validate_vector(ev, spec)
            checked_exemplars.append(ev)

        version = self.latest_version(user_code) + 1
        aad = _aad_bytes(
            user_code=user_code,
            version=version,
            model_version=spec.model_version,
            preprocessing_version=spec.preprocessing_version,
            dimension=spec.dim,
        )
        blob = _encrypt_payload(self._key, vec, checked_exemplars, aad)
        enc_path = self._template_file(user_code, version)
        _write_atomic(enc_path, blob)

        # Supersede any prior active/staged_demo entries for this user ONLY after new file is written (R7).
        for entry in self._index["entries"]:
            if entry["user_code"] == user_code and entry["status"] in (STAGED_DEMO, ACTIVE_OFFICIAL):
                entry["status"] = SUPERSEDED
                old_file = self._template_file(user_code, int(entry["template_version"]))
                if old_file.is_file():
                    old_file.unlink()

        metadata: dict[str, Any] = {
            "registration_id": registration_id,
            "user_code": user_code,
            "user_id": user_id,
            "face_template_id": face_template_id,
            "template_version": version,
            "model_version": spec.model_version,
            "model_sha256": self._model_sha256 if model_sha256 is None else str(model_sha256),
            "preprocessing_version": spec.preprocessing_version,
            "dimension": spec.dim,
            "metric": spec.metric,
            "normalization": "l2" if spec.normalized else "none",
            "sample_count": int(sample_count),
            "consent_ref": consent_ref,
            "status": status,
            "created_at": _utc_z(created_at),
            "revoked_at": None,
            "source_kind": source_kind,
            "source_image_ids": list(source_image_ids),
        }
        self._index["entries"].append(metadata)
        self._cache_version += 1
        self._index["cache_version"] = self._cache_version
        self._persist_index(self._index)
        return dict(metadata)

    def revoke_user(self, user_code: str, revoked_at: datetime | None = None) -> int:
        """Delete all encrypted templates for `user_code` and permanently block reload (R8)."""
        if not _USER_CODE_RE.match(user_code):
            raise TemplateStoreError("Invalid user_code")
        ts = _utc_z(revoked_at or datetime.now(timezone.utc))
        invalidated = 0
        for entry in self._index["entries"]:
            if entry["user_code"] == user_code:
                if entry["status"] in (STAGED_DEMO, ACTIVE_OFFICIAL):
                    invalidated += 1
                if entry["status"] != REVOKED:
                    entry["status"] = REVOKED
                    entry["revoked_at"] = ts

        user_dir = self._templates_dir / user_code
        if user_dir.is_dir():
            for enc in user_dir.glob("*.enc"):
                enc.unlink()
            try:
                user_dir.rmdir()
            except OSError:
                pass

        changed = invalidated > 0 or user_code not in set(self._index["revoked_users"])
        if user_code not in self._index["revoked_users"]:
            self._index["revoked_users"].append(user_code)
            self._index["revoked_users"].sort()
        if changed:
            self._cache_version += 1
            self._index["cache_version"] = self._cache_version
        self._persist_index(self._index)
        return invalidated

    # --------------------------------------------------------- EnrollmentPort
    def stage(self, operation_id: str, metadata: dict) -> dict:
        """EnrollmentPort: idempotently stage non-biometric registration metadata."""
        return self._accept(operation_id, metadata, ENROLLMENT_STAGED)

    def stage_withdrawal(self, operation_id: str, metadata: dict) -> dict:
        """EnrollmentPort: idempotently stage non-biometric withdrawal metadata."""
        return self._accept(operation_id, metadata, WITHDRAWAL_STAGED)

    def _accept(self, operation_id: str, metadata: dict, state: str) -> dict:
        if not self.available:
            raise ConnectionError("Local protected template store unavailable")
        _assert_no_biometrics(metadata)
        body = _canonical(metadata)
        prior = self._ops.get(operation_id)
        if prior is not None:
            if prior[0] != body:
                raise EnrollmentConflict("Operation ID reused with different content")
            return {**prior[1], "replayed": True}
        ack = {"operation_id": operation_id, "state": state, "replayed": False}
        self._ops[operation_id] = (body, dict(ack))
        self.accepted_count += 1
        return ack
