"""New-user face registration service (Phase 5A).

Implements the supervised registration flow from UPDATED_FACE_RECOGNITION_DEVELOPMENT.md:
  started -> consent_verified -> capturing -> samples_accepted -> embedded
  -> consistency_checked -> duplicate_checked -> verified -> staged -> active
  (or rejected / cancelled / withdrawn at any point).

Registration builds a versioned, encrypted template for later entry recognition.
It never creates user accounts or vehicle authorizations, never grants access,
never emits a FACE observation event, and never retains raw frames/crops on disk.

Known limitation (R10): liveness and anti-spoofing are not implemented; guided
pose prompts in a supervised session are a weak mitigation only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Protocol, Sequence
from uuid import uuid4

import numpy as np

from .alignment import AlignmentError, align_face
from .detection import DetectionStatus, FaceDetector, assess_quality, detect_faces
from .embeddings import Embedder, Embedding, EmbeddingError, l2_normalize
from .enrollment import ENROLLMENT_STAGED, EnrollmentPort, _canonical
from .preprocessing import PreprocessingConfig
from .template_store import ACTIVE_OFFICIAL, STAGED_DEMO, LocalProtectedTemplateStore
from .templates import TemplateRecord

_USER_CODE_RE = re.compile(r"^U[0-9]{3,8}$")
SYNTHETIC_CONSENT_REF = "synthetic-fixture"
VALID_POSE_BINS = (
    "frontal",
    "left",
    "right",
    "slight_left",
    "far_left",
    "slight_right",
    "far_right",
    "up",
    "down",
)


class RegistrationError(ValueError):
    """Raised when a registration operation is refused by policy or state."""


# ------------------------------------------------------------------ consent
class ConsentRegistry(Protocol):
    """Verifies purpose-specific registration consent references."""

    def verify(self, user_code: str, consent_ref: str) -> bool: ...


class InMemoryConsentRegistry:
    """Injectable consent registry for tests."""

    def __init__(self, entries: Sequence[Mapping[str, Any]] = ()):
        self._entries = [dict(e) for e in entries]

    def verify(self, user_code: str, consent_ref: str) -> bool:
        for e in self._entries:
            if (
                e.get("user_code") == user_code
                and e.get("consent_ref") == consent_ref
                and e.get("purpose") == "registration"
                and e.get("status") == "active"
            ):
                return True
        return False


class FileConsentRegistry:
    """Loads a restricted consent registry JSON from CONSENT_REGISTRY_PATH (outside Git)."""

    def __init__(self, path: str | Path):
        self._path = Path(path)

    def verify(self, user_code: str, consent_ref: str) -> bool:
        if not self._path.is_file():
            return False
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        records = payload.get("records") if isinstance(payload, dict) else None
        if not isinstance(records, list):
            return False
        return InMemoryConsentRegistry(records).verify(user_code, consent_ref)


# ------------------------------------------------------------------- config
@dataclass(frozen=True)
class PoseBinConfig:
    yaw_threshold: float = 0.12
    yaw_far_threshold: float | None = None
    pitch_up_threshold: float = 0.49
    pitch_down_threshold: float = 0.59

    def __post_init__(self) -> None:
        if self.yaw_threshold <= 0:
            raise RegistrationError("pose_bins.yaw_threshold must be > 0")
        if self.yaw_far_threshold is not None and self.yaw_far_threshold <= self.yaw_threshold:
            raise RegistrationError("pose_bins.yaw_far_threshold must be > yaw_threshold")
        if self.pitch_up_threshold >= self.pitch_down_threshold:
            raise RegistrationError("pose_bins.pitch_up_threshold must be < pitch_down_threshold")


@dataclass(frozen=True)
class RegistrationConfig:
    min_samples: int = 5
    target_samples: int = 8
    max_samples: int = 10
    min_samples_per_pose_bin: int = 1
    max_samples_per_pose_bin: int | None = None
    session_timeout_seconds: float = 120.0
    min_frame_spacing_seconds: float = 0.5
    min_embedding_distance: float = 0.02
    max_exemplars: int = 3
    probe_min_frames: int = 2
    required_pose_bins: tuple[str, ...] = VALID_POSE_BINS
    pose_bins: PoseBinConfig = field(default_factory=PoseBinConfig)
    thresholds_calibrated: bool = False
    consistency_min_similarity: float = 0.60
    duplicate_max_similarity: float = 0.70
    verify_min_similarity: float = 0.65
    verify_runner_up_margin: float = 0.05

    def __post_init__(self) -> None:
        if self.min_samples < 1:
            raise RegistrationError("min_samples must be >= 1")
        if self.target_samples < self.min_samples or self.max_samples < self.target_samples:
            raise RegistrationError("Require min_samples <= target_samples <= max_samples")
        if self.min_samples_per_pose_bin < 1:
            raise RegistrationError("min_samples_per_pose_bin must be >= 1")
        if self.max_samples_per_pose_bin is not None and self.max_samples_per_pose_bin < self.min_samples_per_pose_bin:
            raise RegistrationError("max_samples_per_pose_bin must be >= min_samples_per_pose_bin when set")
        if self.session_timeout_seconds <= 0:
            raise RegistrationError("session_timeout_seconds must be > 0")
        if self.min_frame_spacing_seconds < 0:
            raise RegistrationError("min_frame_spacing_seconds must be >= 0")
        if not (0.0 <= self.min_embedding_distance <= 2.0):
            raise RegistrationError("min_embedding_distance must be in [0, 2]")
        if self.max_exemplars < 0:
            raise RegistrationError("max_exemplars must be >= 0")
        if self.probe_min_frames < 1:
            raise RegistrationError("probe_min_frames must be >= 1")
        for b in self.required_pose_bins:
            if b not in VALID_POSE_BINS:
                raise RegistrationError(f"Unknown pose bin: {b!r}")
        for name in ("consistency_min_similarity", "duplicate_max_similarity", "verify_min_similarity"):
            val = getattr(self, name)
            if not math.isfinite(val) or not (-1.0 <= val <= 1.0):
                raise RegistrationError(f"{name} must be finite in [-1, 1]")
        if not math.isfinite(self.verify_runner_up_margin) or self.verify_runner_up_margin < 0:
            raise RegistrationError("verify_runner_up_margin must be >= 0")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "RegistrationConfig":
        section = config.get("registration")
        if not isinstance(section, Mapping):
            raise RegistrationError("'registration' section is missing from config")
        pb = section.get("pose_bins", {})
        if not isinstance(pb, Mapping):
            raise RegistrationError("'registration.pose_bins' must be a mapping")
        pose_bins = PoseBinConfig(
            yaw_threshold=float(pb.get("yaw_threshold", 0.12)),
            yaw_far_threshold=(
                float(pb["yaw_far_threshold"]) if pb.get("yaw_far_threshold") is not None else None
            ),
            pitch_up_threshold=float(pb.get("pitch_up_threshold", 0.49)),
            pitch_down_threshold=float(pb.get("pitch_down_threshold", 0.59)),
        )
        return cls(
            min_samples=int(section["min_samples"]),
            target_samples=int(section["target_samples"]),
            max_samples=int(section["max_samples"]),
            min_samples_per_pose_bin=int(section.get("min_samples_per_pose_bin", 1)),
            max_samples_per_pose_bin=(
                int(section["max_samples_per_pose_bin"])
                if section.get("max_samples_per_pose_bin") is not None
                else None
            ),
            session_timeout_seconds=float(section["session_timeout_seconds"]),
            min_frame_spacing_seconds=float(section["min_frame_spacing_seconds"]),
            min_embedding_distance=float(section["min_embedding_distance"]),
            max_exemplars=int(section.get("max_exemplars", 3)),
            probe_min_frames=int(section.get("probe_min_frames", 2)),
            required_pose_bins=tuple(section.get("required_pose_bins", VALID_POSE_BINS)),
            pose_bins=pose_bins,
            thresholds_calibrated=bool(section.get("thresholds_calibrated", False)),
            consistency_min_similarity=float(section["consistency_min_similarity"]),
            duplicate_max_similarity=float(section["duplicate_max_similarity"]),
            verify_min_similarity=float(section["verify_min_similarity"]),
            verify_runner_up_margin=float(section["verify_runner_up_margin"]),
        )


def classify_pose_bin(yaw_ratio: float, pitch_ratio: float, cfg: PoseBinConfig) -> str:
    """Assign a face's landmark pose ratios to a guided pose bin (unmirrored IP camera perspective).

    On an unmirrored camera (e.g. Hikvision IP / rear camera), when the subject turns
    their head to their LEFT, their nose shifts toward image-right (yaw_ratio > 0).
    """
    if not (math.isfinite(yaw_ratio) and math.isfinite(pitch_ratio)):
        raise RegistrationError("Pose metrics must be finite")
    if cfg.yaw_far_threshold is not None:
        if abs(yaw_ratio) >= cfg.yaw_far_threshold:
            return "far_left" if yaw_ratio > 0 else "far_right"
        if abs(yaw_ratio) >= cfg.yaw_threshold:
            return "slight_left" if yaw_ratio > 0 else "slight_right"
    elif abs(yaw_ratio) >= cfg.yaw_threshold:
        return "left" if yaw_ratio > 0 else "right"
    if pitch_ratio <= cfg.pitch_up_threshold:
        return "up"
    if pitch_ratio >= cfg.pitch_down_threshold:
        return "down"
    return "frontal"


# --------------------------------------------------------------- data types
@dataclass(frozen=True)
class _AcceptedSample:
    """In-memory accepted sample. Never persisted to disk; vector hidden from repr."""

    sample_id: str
    captured_at_utc: datetime
    pose_bin: str
    embedding: Embedding = field(repr=False)


@dataclass
class RegistrationSession:
    """Mutable state for one supervised registration session. Biometrics hidden from repr."""

    registration_id: str
    user_code: str
    consent_ref: str
    operator_ref: str
    started_at_utc: datetime
    state: str = "capturing"
    _samples: list[_AcceptedSample] = field(default_factory=list, repr=False)
    _candidate_vector: np.ndarray | None = field(default=None, repr=False)
    _candidate_exemplars: tuple[np.ndarray, ...] = field(default=(), repr=False)
    _consistent_sample_ids: tuple[str, ...] = field(default=(), repr=False)
    _last_rejection_reason: str | None = field(default=None)

    @property
    def accepted_count(self) -> int:
        return len(self._samples)

    @property
    def covered_pose_bins(self) -> tuple[str, ...]:
        return tuple(sorted({s.pose_bin for s in self._samples}))

    @property
    def pose_bin_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for s in self._samples:
            counts[s.pose_bin] = counts.get(s.pose_bin, 0) + 1
        return counts

    def clear_biometrics(self) -> None:
        self._samples.clear()
        self._candidate_vector = None
        self._candidate_exemplars = ()


@dataclass(frozen=True)
class FrameResult:
    accepted: bool
    reason: str | None
    pose_bin: str | None
    accepted_count: int
    target_count: int
    covered_pose_bins: tuple[str, ...]


@dataclass(frozen=True)
class RegistrationResult:
    registration_id: str
    user_code: str
    status: str  # "ready_for_verification" | "review_required" | "rejected"
    reason: str | None
    samples_kept: int
    outliers_dropped: int
    covered_pose_bins: tuple[str, ...]
    duplicate_candidate_code: str | None = None
    duplicate_similarity: float | None = None


@dataclass(frozen=True)
class VerificationResult:
    registration_id: str
    user_code: str
    verified: bool
    reason: str | None
    probe_samples_used: int
    self_similarity: float | None
    runner_up_similarity: float | None


@dataclass(frozen=True)
class Receipt:
    """Non-biometric registration or withdrawal receipt (R9)."""

    registration_id: str
    user_code: str
    template_version: int | None
    status: str
    occurred_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "registration_id": self.registration_id,
            "user_code": self.user_code,
            "template_version": self.template_version,
            "status": self.status,
            "occurred_at_utc": self.occurred_at_utc,
        }


# --------------------------------------------------------------- helpers
def _utc_z(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)))


def _user_template_similarity(query: np.ndarray, record: TemplateRecord) -> float:
    scores = [_cosine(query, record.vector)]
    for ex in record.exemplars:
        scores.append(_cosine(query, ex))
    return max(scores)


def _select_exemplars(samples: Sequence[_AcceptedSample], max_k: int) -> tuple[np.ndarray, ...]:
    """Select up to K diverse exemplar vectors across covered pose bins."""
    if max_k <= 0 or not samples:
        return ()
    # Prefer one representative per distinct pose bin first, then farthest-point.
    chosen: list[np.ndarray] = []
    seen_bins: set[str] = set()
    for s in samples:
        if len(chosen) >= max_k:
            break
        if s.pose_bin not in seen_bins:
            chosen.append(s.embedding.vector.copy())
            seen_bins.add(s.pose_bin)
    if len(chosen) < max_k:
        for s in samples:
            if len(chosen) >= max_k:
                break
            v = s.embedding.vector
            if all(_cosine(v, c) < 0.9999 for c in chosen):
                chosen.append(v.copy())
    return tuple(chosen)


# --------------------------------------------------------------- service
class RegistrationService:
    """Orchestrates supervised new-user face registration without touching raw storage directly."""

    def __init__(
        self,
        *,
        detector: FaceDetector,
        embedder: Embedder,
        preprocessing: PreprocessingConfig,
        template_store: LocalProtectedTemplateStore,
        enrollment_port: EnrollmentPort | None = None,
        consent_registry: ConsentRegistry | None = None,
        config: RegistrationConfig | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        mode: str = "synthetic",
        demo_mode: bool = True,
        model_sha256: str = "",
    ):
        if mode not in ("synthetic", "webcam"):
            raise RegistrationError(f"Unsupported registration mode: {mode!r}")
        self._detector = detector
        self._embedder = embedder
        self._preprocessing = preprocessing
        self._store = template_store
        self._port: EnrollmentPort = enrollment_port if enrollment_port is not None else template_store
        self._consent = consent_registry
        self._config = config or RegistrationConfig()
        self._clock = clock
        self._mode = mode
        self._demo_mode = bool(demo_mode)
        self._model_sha256 = str(model_sha256)

    @property
    def config(self) -> RegistrationConfig:
        return self._config

    # ------------------------------------------------------------ start_session
    def start_session(
        self,
        user_code: str,
        consent_ref: str,
        operator_ref: str,
    ) -> RegistrationSession:
        """Verify consent and open a new supervised registration session."""
        if not isinstance(user_code, str) or not _USER_CODE_RE.match(user_code):
            raise RegistrationError("Invalid user_code; expected format ^U[0-9]{3,8}$")
        if not isinstance(operator_ref, str) or not operator_ref.strip():
            raise RegistrationError("operator_ref is required")
        if not isinstance(consent_ref, str) or not consent_ref.strip():
            raise RegistrationError("consent_ref is required")
        if self._store.is_revoked(user_code):
            raise RegistrationError("User access was withdrawn; registration refused")

        ref = consent_ref.strip()
        if ref == SYNTHETIC_CONSENT_REF:
            if self._mode != "synthetic":
                raise RegistrationError("synthetic-fixture consent is refused outside synthetic mode")
        else:
            if self._consent is None or not self._consent.verify(user_code, ref):
                raise RegistrationError("Consent reference could not be verified for registration")

        return RegistrationSession(
            registration_id=str(uuid4()),
            user_code=user_code,
            consent_ref=ref,
            operator_ref=operator_ref.strip(),
            started_at_utc=self._clock().astimezone(timezone.utc),
            state="capturing",
        )

    # ------------------------------------------------------------- submit_frame
    def submit_frame(
        self,
        session: RegistrationSession,
        frame: np.ndarray,
        captured_at_utc: datetime,
        *,
        expected_pose_bin: str | None = None,
    ) -> FrameResult:
        """Quality-gate, classify pose, align, embed, and accept or reject one frame.

        Raw frames and aligned crops live in memory only and are discarded immediately.
        """
        if session.state != "capturing":
            raise RegistrationError(f"Cannot submit frames in session state {session.state!r}")

        ts = captured_at_utc.astimezone(timezone.utc)
        elapsed = (ts - session.started_at_utc).total_seconds()
        if elapsed < 0:
            return self._reject_frame(session, "timestamp_before_session_start", None)
        if elapsed > self._config.session_timeout_seconds:
            session.clear_biometrics()
            session.state = "rejected"
            session._last_rejection_reason = "session_timeout"
            return self._reject_frame(session, "session_timeout", None)

        if session.accepted_count >= self._config.max_samples:
            return self._reject_frame(session, "max_samples_reached", None)

        det = detect_faces(
            frame,
            self._detector,
            max_pixels=self._preprocessing.limits.max_pixels,
        )
        if det.status != DetectionStatus.OK:
            return self._reject_frame(session, det.reason or det.status.value, None)

        face = det.faces[0]
        quality = assess_quality(frame, face, self._preprocessing.quality)
        if not quality.passed:
            return self._reject_frame(session, ",".join(quality.reasons), None)

        pose_bin = classify_pose_bin(
            quality.metrics["yaw_ratio"],
            quality.metrics["pitch_ratio"],
            self._config.pose_bins,
        )
        if expected_pose_bin is not None and pose_bin != expected_pose_bin:
            return self._reject_frame(
                session, f"wrong_pose:expected_{expected_pose_bin}_got_{pose_bin}", pose_bin
            )
        cap = self._config.max_samples_per_pose_bin
        if cap is not None and session.pose_bin_counts.get(pose_bin, 0) >= cap:
            return self._reject_frame(session, f"pose_bin_full:{pose_bin}", pose_bin)

        adds_new_pose = (
            pose_bin in self._config.required_pose_bins
            and pose_bin not in set(session.covered_pose_bins)
        )

        # Enforce time spacing unless this frame adds an uncovered required pose bin.
        if session._samples and not adds_new_pose:
            dt = (ts - session._samples[-1].captured_at_utc).total_seconds()
            if dt < self._config.min_frame_spacing_seconds:
                return self._reject_frame(session, "frame_spacing_too_short", pose_bin)

        try:
            aligned = align_face(
                frame,
                face.landmarks,
                self._preprocessing.template,
                crop_size=self._preprocessing.crop_size,
            )
            embedding = self._embedder.embed(aligned.image)
            embedding.spec.require_compatible(self._store.spec)
        except (AlignmentError, EmbeddingError) as exc:
            return self._reject_frame(session, f"embedding_failed:{type(exc).__name__}", pose_bin)
        finally:
            aligned = None  # discard aligned crop from local scope

        # Enforce embedding-distance spacing unless this frame adds new pose coverage.
        if session._samples and not adds_new_pose:
            max_sim = max(_cosine(embedding.vector, s.embedding.vector) for s in session._samples)
            if (1.0 - max_sim) < self._config.min_embedding_distance:
                return self._reject_frame(session, "duplicate_frame", pose_bin)

        sample = _AcceptedSample(
            sample_id=f"{session.registration_id}-s{session.accepted_count + 1:03d}",
            captured_at_utc=ts,
            pose_bin=pose_bin,
            embedding=embedding,
        )
        session._samples.append(sample)
        return FrameResult(
            accepted=True,
            reason=None,
            pose_bin=pose_bin,
            accepted_count=session.accepted_count,
            target_count=self._config.target_samples,
            covered_pose_bins=session.covered_pose_bins,
        )

    def _reject_frame(
        self,
        session: RegistrationSession,
        reason: str,
        pose_bin: str | None,
    ) -> FrameResult:
        return FrameResult(
            accepted=False,
            reason=reason,
            pose_bin=pose_bin,
            accepted_count=session.accepted_count,
            target_count=self._config.target_samples,
            covered_pose_bins=session.covered_pose_bins,
        )

    # ---------------------------------------------------------------- finalize
    def finalize(self, session: RegistrationSession) -> RegistrationResult:
        """Run count/coverage, consistency/outlier, duplicate-identity, and template aggregation."""
        if session.state != "capturing":
            raise RegistrationError(f"Cannot finalize session in state {session.state!r}")

        now = self._clock().astimezone(timezone.utc)
        if (now - session.started_at_utc).total_seconds() > self._config.session_timeout_seconds:
            session.clear_biometrics()
            session.state = "rejected"
            return RegistrationResult(
                registration_id=session.registration_id,
                user_code=session.user_code,
                status="rejected",
                reason="session_timeout",
                samples_kept=0,
                outliers_dropped=0,
                covered_pose_bins=(),
            )

        if session.accepted_count < self._config.min_samples:
            covered = session.covered_pose_bins
            session.clear_biometrics()
            session.state = "rejected"
            return RegistrationResult(
                registration_id=session.registration_id,
                user_code=session.user_code,
                status="rejected",
                reason="insufficient_samples",
                samples_kept=0,
                outliers_dropped=0,
                covered_pose_bins=covered,
            )

        pose_counts = session.pose_bin_counts
        missing_bins = sorted(
            b for b in self._config.required_pose_bins
            if pose_counts.get(b, 0) < self._config.min_samples_per_pose_bin
        )
        if missing_bins:
            covered = session.covered_pose_bins
            session.clear_biometrics()
            session.state = "rejected"
            return RegistrationResult(
                registration_id=session.registration_id,
                user_code=session.user_code,
                status="rejected",
                reason=f"missing_pose_bins:{','.join(missing_bins)}",
                samples_kept=0,
                outliers_dropped=0,
                covered_pose_bins=covered,
            )

        # Step 5: within-session consistency check (drop outliers such as a bystander).
        kept: list[_AcceptedSample] = []
        outliers_dropped = 0
        all_samples = list(session._samples)
        for idx, sample in enumerate(all_samples):
            if len(all_samples) == 1:
                kept.append(sample)
                continue
            sims = [
                _cosine(sample.embedding.vector, other.embedding.vector)
                for j, other in enumerate(all_samples)
                if j != idx
            ]
            median_sim = float(np.median(sims))
            if median_sim < self._config.consistency_min_similarity:
                outliers_dropped += 1
            else:
                kept.append(sample)

        kept_bins = tuple(sorted({s.pose_bin for s in kept}))
        if len(kept) < self._config.min_samples:
            session.clear_biometrics()
            session.state = "rejected"
            return RegistrationResult(
                registration_id=session.registration_id,
                user_code=session.user_code,
                status="rejected",
                reason="insufficient_consistent_samples",
                samples_kept=len(kept),
                outliers_dropped=outliers_dropped,
                covered_pose_bins=kept_bins,
            )

        # Step 7: build L2-normalized mean template + up to K exemplars.
        stack = np.stack([s.embedding.vector.astype(np.float64) for s in kept])
        candidate_vec = l2_normalize(stack.mean(axis=0))
        exemplars = _select_exemplars(kept, self._config.max_exemplars)

        # Step 6: duplicate-identity check against active gallery (excluding self re-registration).
        best_other_code: str | None = None
        best_other_sim: float | None = None
        for rec in self._store.active_templates():
            if rec.user_code == session.user_code:
                continue
            sim = _user_template_similarity(candidate_vec, rec)
            if best_other_sim is None or sim > best_other_sim:
                best_other_sim = sim
                best_other_code = rec.user_code

        if best_other_sim is not None and best_other_sim >= self._config.duplicate_max_similarity:
            session.clear_biometrics()
            session.state = "rejected"
            return RegistrationResult(
                registration_id=session.registration_id,
                user_code=session.user_code,
                status="review_required",
                reason="duplicate_identity_detected",
                samples_kept=len(kept),
                outliers_dropped=outliers_dropped,
                covered_pose_bins=kept_bins,
                duplicate_candidate_code=best_other_code,
                duplicate_similarity=best_other_sim,
            )

        session._candidate_vector = candidate_vec
        session._candidate_exemplars = exemplars
        session._consistent_sample_ids = tuple(s.sample_id for s in kept)
        session._samples.clear()  # no longer needed once aggregated
        session.state = "duplicate_checked"
        return RegistrationResult(
            registration_id=session.registration_id,
            user_code=session.user_code,
            status="ready_for_verification",
            reason=None,
            samples_kept=len(kept),
            outliers_dropped=outliers_dropped,
            covered_pose_bins=kept_bins,
        )

    # ------------------------------------------------------------------ verify
    def verify(
        self,
        session: RegistrationSession,
        probe_frames: Sequence[np.ndarray],
    ) -> VerificationResult:
        """Step 8: verify the candidate template with fresh probe frames before activation."""
        if session.state != "duplicate_checked" or session._candidate_vector is None:
            raise RegistrationError(f"Cannot verify session in state {session.state!r}")

        probe_vectors: list[np.ndarray] = []
        for frame in probe_frames:
            det = detect_faces(
                frame,
                self._detector,
                max_pixels=self._preprocessing.limits.max_pixels,
            )
            if det.status != DetectionStatus.OK:
                continue
            face = det.faces[0]
            quality = assess_quality(frame, face, self._preprocessing.quality)
            if not quality.passed:
                continue
            try:
                aligned = align_face(
                    frame,
                    face.landmarks,
                    self._preprocessing.template,
                    crop_size=self._preprocessing.crop_size,
                )
                emb = self._embedder.embed(aligned.image)
                emb.spec.require_compatible(self._store.spec)
                probe_vectors.append(emb.vector)
            except (AlignmentError, EmbeddingError):
                continue

        if len(probe_vectors) < self._config.probe_min_frames:
            return VerificationResult(
                registration_id=session.registration_id,
                user_code=session.user_code,
                verified=False,
                reason="insufficient_probe_frames",
                probe_samples_used=len(probe_vectors),
                self_similarity=None,
                runner_up_similarity=None,
            )

        probe_mean = l2_normalize(np.stack([v.astype(np.float64) for v in probe_vectors]).mean(axis=0))
        candidate_scores = [_cosine(probe_mean, session._candidate_vector)]
        candidate_scores.extend(_cosine(probe_mean, ex) for ex in session._candidate_exemplars)
        self_sim = max(candidate_scores)

        other_scores: list[tuple[float, str]] = []
        for rec in self._store.active_templates():
            if rec.user_code == session.user_code:
                continue
            other_scores.append((_user_template_similarity(probe_mean, rec), rec.user_code))
        other_scores.sort(key=lambda item: item[0], reverse=True)
        runner_up = other_scores[0][0] if other_scores else None

        if self_sim < self._config.verify_min_similarity:
            return VerificationResult(
                registration_id=session.registration_id,
                user_code=session.user_code,
                verified=False,
                reason="probe_below_threshold",
                probe_samples_used=len(probe_vectors),
                self_similarity=self_sim,
                runner_up_similarity=runner_up,
            )

        if runner_up is not None and (
            runner_up >= self_sim or (self_sim - runner_up) < self._config.verify_runner_up_margin
        ):
            return VerificationResult(
                registration_id=session.registration_id,
                user_code=session.user_code,
                verified=False,
                reason="probe_not_unique_best_match",
                probe_samples_used=len(probe_vectors),
                self_similarity=self_sim,
                runner_up_similarity=runner_up,
            )

        session.state = "verified"
        return VerificationResult(
            registration_id=session.registration_id,
            user_code=session.user_code,
            verified=True,
            reason=None,
            probe_samples_used=len(probe_vectors),
            self_similarity=self_sim,
            runner_up_similarity=runner_up,
        )

    # ---------------------------------------------------------------- activate
    def activate(
        self,
        session: RegistrationSession,
        *,
        user_id: str | None = None,
        face_template_id: str | None = None,
    ) -> Receipt:
        """Step 9: stage metadata through EnrollmentPort, then persist encrypted template."""
        if session.state != "verified" or session._candidate_vector is None:
            raise RegistrationError(f"Cannot activate session in state {session.state!r}")

        now = self._clock().astimezone(timezone.utc)
        spec = self._store.spec
        next_version = self._store.latest_version(session.user_code) + 1
        status = STAGED_DEMO if self._demo_mode else ACTIVE_OFFICIAL

        # Non-biometric metadata only (R9).
        metadata = {
            "registration_id": session.registration_id,
            "user_code": session.user_code,
            "user_id": user_id,
            "face_template_id": face_template_id,
            "template_version": next_version,
            "model_version": spec.model_version,
            "model_sha256": self._model_sha256,
            "preprocessing_version": spec.preprocessing_version,
            "dimension": spec.dim,
            "metric": spec.metric,
            "normalization": "l2" if spec.normalized else "none",
            "sample_count": len(session._consistent_sample_ids),
            "consent_ref": session.consent_ref,
            "status": status,
            "created_at": _utc_z(now),
            "revoked_at": None,
        }
        operation_id = hashlib.sha256(
            _canonical({"registration_id": session.registration_id, "user_code": session.user_code}).encode("utf-8")
        ).hexdigest()

        ack = self._port.stage(operation_id, metadata)
        if ack.get("operation_id") != operation_id or ack.get("state") != ENROLLMENT_STAGED:
            raise RegistrationError("EnrollmentPort acknowledgment did not match staged registration")

        saved = self._store.save_template(
            registration_id=session.registration_id,
            user_code=session.user_code,
            vector=session._candidate_vector,
            exemplars=session._candidate_exemplars,
            spec=spec,
            sample_count=len(session._consistent_sample_ids),
            consent_ref=session.consent_ref,
            created_at=now,
            user_id=user_id,
            face_template_id=face_template_id,
            status=status,
            model_sha256=self._model_sha256,
            source_kind="synthetic" if self._mode == "synthetic" else "consented_participant",
            source_image_ids=session._consistent_sample_ids,
        )
        session.clear_biometrics()
        session.state = "active"
        return Receipt(
            registration_id=session.registration_id,
            user_code=session.user_code,
            template_version=int(saved["template_version"]),
            status=saved["status"],
            occurred_at_utc=saved["created_at"],
        )

    # ------------------------------------------------------------------ cancel
    def retake_pose(self, session: RegistrationSession, pose_bin: str) -> int:
        """Drop all accepted samples for `pose_bin` so the registrant can retake that angle."""
        if session.state != "capturing":
            raise RegistrationError(f"Cannot retake pose in session state {session.state!r}")
        if pose_bin not in VALID_POSE_BINS:
            raise RegistrationError(f"Unknown pose bin: {pose_bin!r}")
        before = len(session._samples)
        session._samples = [s for s in session._samples if s.pose_bin != pose_bin]
        return before - len(session._samples)

    def cancel(self, session: RegistrationSession) -> None:
        """Abort an in-progress session, discarding all in-memory biometric data."""
        session.clear_biometrics()
        session.state = "cancelled"

    # ---------------------------------------------------------------- withdraw
    def withdraw(self, user_code: str, approval_ref: str = "withdrawal-request") -> Receipt:
        """Immediately revoke matching, delete encrypted templates, and return non-biometric receipt."""
        if not isinstance(user_code, str) or not _USER_CODE_RE.match(user_code):
            raise RegistrationError("Invalid user_code")
        if not approval_ref or not approval_ref.strip():
            raise RegistrationError("approval_ref is required for withdrawal")

        now = self._clock().astimezone(timezone.utc)
        withdrawal_id = str(uuid4())
        self._store.revoke_user(user_code, revoked_at=now)
        operation_id = hashlib.sha256(
            _canonical({"withdraw": user_code, "approval_ref": approval_ref}).encode("utf-8")
        ).hexdigest()
        metadata = {
            "user_code": user_code,
            "status": "withdrawn",
            "approval_ref": approval_ref,
            "revoked_at": _utc_z(now),
        }
        try:
            self._port.stage_withdrawal(operation_id, metadata)
            status = "withdrawn"
        except (ConnectionError, TimeoutError):
            status = "withdrawn_ack_pending"

        return Receipt(
            registration_id=withdrawal_id,
            user_code=user_code,
            template_version=None,
            status=status,
            occurred_at_utc=_utc_z(now),
        )
