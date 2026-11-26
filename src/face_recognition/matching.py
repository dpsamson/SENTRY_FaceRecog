"""Face identification and matching (Phase 6).

Compares query embeddings against compatible active templates from `TemplatePort`,
ranks DISTINCT users (so multiple templates or exemplars of one user never compete
against each other), and returns candidate evidence using the exact FACE status
vocabulary:

    matched | unknown | uncertain | no_face | multiple_faces

Cosine similarity scores are finite values in [-1, 1], never probabilities and
never access authorizations. Non-matched outcomes always carry null identity IDs.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .embeddings import Embedding, EmbeddingError, EmbeddingSpec
from .events import SIMILARITY_METRIC, STATUSES
from .templates import TemplatePort, TemplateRecord

STATUS_MATCHED = "matched"
STATUS_UNKNOWN = "unknown"
STATUS_UNCERTAIN = "uncertain"
STATUS_NO_FACE = "no_face"
STATUS_MULTIPLE_FACES = "multiple_faces"


class MatchingError(ValueError):
    """Raised when matching policy or configuration is invalid."""


@dataclass(frozen=True)
class RecognitionPolicy:
    """Configurable recognition thresholds and multi-frame consistency rules."""

    threshold_config_version: str
    accept_threshold: float
    reject_threshold: float
    runner_up_margin: float
    min_face_quality: float = 0.5
    frame_budget: int = 5
    min_consistent_frames: int = 2
    aggregation: str = "max"
    thresholds_calibrated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.threshold_config_version, str) or not self.threshold_config_version.strip():
            raise MatchingError("threshold_config_version is required")
        for name in ("accept_threshold", "reject_threshold"):
            val = getattr(self, name)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                raise MatchingError(f"{name} must be a finite number")
            if not (-1.0 <= val <= 1.0):
                raise MatchingError(f"{name} must be in [-1, 1]")
        if self.reject_threshold > self.accept_threshold:
            raise MatchingError("reject_threshold must be <= accept_threshold")
        if (
            not isinstance(self.runner_up_margin, (int, float))
            or isinstance(self.runner_up_margin, bool)
            or not math.isfinite(self.runner_up_margin)
            or self.runner_up_margin < 0.0
        ):
            raise MatchingError("runner_up_margin must be a finite number >= 0")
        if (
            not isinstance(self.min_face_quality, (int, float))
            or isinstance(self.min_face_quality, bool)
            or not math.isfinite(self.min_face_quality)
            or not (0.0 <= self.min_face_quality <= 1.0)
        ):
            raise MatchingError("min_face_quality must be in [0, 1]")
        if not isinstance(self.frame_budget, int) or isinstance(self.frame_budget, bool) or self.frame_budget < 1:
            raise MatchingError("frame_budget must be an integer >= 1")
        if (
            not isinstance(self.min_consistent_frames, int)
            or isinstance(self.min_consistent_frames, bool)
            or not (1 <= self.min_consistent_frames <= self.frame_budget)
        ):
            raise MatchingError("min_consistent_frames must be in [1, frame_budget]")
        if self.aggregation not in ("max", "mean"):
            raise MatchingError("aggregation must be 'max' or 'mean'")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "RecognitionPolicy":
        section = config.get("policy")
        if not isinstance(section, Mapping):
            raise MatchingError("'policy' section is missing from config")
        required = (
            "threshold_config_version",
            "accept_threshold",
            "reject_threshold",
            "runner_up_margin",
            "min_face_quality",
            "frame_budget",
        )
        for key in required:
            if section.get(key) is None:
                raise MatchingError(f"policy.{key} is not set")
        try:
            return cls(
                threshold_config_version=str(section["threshold_config_version"]),
                accept_threshold=float(section["accept_threshold"]),
                reject_threshold=float(section["reject_threshold"]),
                runner_up_margin=float(section["runner_up_margin"]),
                min_face_quality=float(section["min_face_quality"]),
                frame_budget=int(section["frame_budget"]),
                min_consistent_frames=int(section.get("min_consistent_frames", 2)),
                aggregation=str(section.get("aggregation", "max")),
                thresholds_calibrated=bool(section.get("thresholds_calibrated", False)),
            )
        except (TypeError, ValueError) as exc:
            raise MatchingError(f"Invalid policy configuration: {exc}") from exc


@dataclass(frozen=True)
class UserCandidate:
    """Aggregated similarity score for one distinct user in the gallery."""

    user_code: str
    user_id: str | None
    face_template_id: str | None
    similarity: float
    template_version: int


@dataclass(frozen=True)
class MatchResult:
    """Candidate evidence output using the exact FACE status vocabulary."""

    recognition_status: str
    user_id: str | None
    face_template_id: str | None
    user_code: str | None
    face_count: int
    similarity_metric: str = SIMILARITY_METRIC
    similarity_score: float | None = None
    runner_up_score: float | None = None
    margin: float | None = None
    model_version: str | None = None
    threshold_config_version: str = ""
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.recognition_status not in STATUSES:
            raise MatchingError(f"Invalid recognition_status: {self.recognition_status!r}")
        if self.similarity_metric != SIMILARITY_METRIC:
            raise MatchingError(f"Unsupported similarity_metric: {self.similarity_metric!r}")
        if self.similarity_score is not None:
            if not math.isfinite(self.similarity_score) or not (-1.0 <= self.similarity_score <= 1.0):
                raise MatchingError("similarity_score must be finite in [-1, 1]")
        if self.recognition_status == STATUS_MATCHED:
            if self.face_count != 1:
                raise MatchingError("matched requires face_count == 1")
            if self.similarity_score is None:
                raise MatchingError("matched requires non-null similarity_score")
            if not self.user_code and not self.user_id:
                raise MatchingError("matched requires a candidate identity")
        else:
            if self.user_id is not None or self.face_template_id is not None or self.user_code is not None:
                raise MatchingError("Non-matched results must carry null candidate IDs")
            if self.recognition_status == STATUS_NO_FACE and (self.face_count != 0 or self.similarity_score is not None):
                raise MatchingError("no_face requires face_count == 0 and similarity_score == None")
            if self.recognition_status == STATUS_MULTIPLE_FACES and (
                self.face_count < 2 or self.similarity_score is not None
            ):
                raise MatchingError("multiple_faces requires face_count >= 2 and similarity_score == None")


@dataclass(frozen=True)
class FrameEvidence:
    """Per-frame evidence passed to multi-frame matching."""

    face_count: int
    embedding: Embedding | None = None
    quality_passed: bool = True
    quality_score: float | None = None
    reason: str | None = None


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Finite cosine similarity in [-1, 1] for two unit vectors."""
    val = float(np.dot(a.astype(np.float64), b.astype(np.float64)))
    if not math.isfinite(val):
        raise MatchingError("Non-finite cosine similarity")
    return max(-1.0, min(1.0, val))


def _record_scores(query_vec: np.ndarray, record: TemplateRecord) -> list[float]:
    scores = [cosine_similarity(query_vec, record.vector)]
    for ex in record.exemplars:
        scores.append(cosine_similarity(query_vec, ex))
    return scores


class FaceMatcher:
    """One-to-many candidate matcher over a versioned `TemplatePort`."""

    def __init__(
        self,
        template_port: TemplatePort,
        policy: RecognitionPolicy,
        *,
        spec: EmbeddingSpec | None = None,
    ):
        self._port = template_port
        self._policy = policy
        self._spec = spec
        self._cached_version: int | None = None
        self._cached_templates: list[TemplateRecord] = []

    @property
    def policy(self) -> RecognitionPolicy:
        return self._policy

    def _load_gallery(self) -> list[TemplateRecord] | None:
        """Refresh active templates whenever `cache_version` changes. Returns None on outage."""
        try:
            current_ver = self._port.cache_version
            if self._cached_version != current_ver:
                self._cached_templates = list(self._port.active_templates())
                self._cached_version = current_ver
            return list(self._cached_templates)
        except Exception:
            self._cached_version = None
            self._cached_templates = []
            return None

    def rank_users(self, query: Embedding) -> list[UserCandidate] | None:
        """Rank distinct compatible users by aggregated cosine similarity.

        Returns None if the template gallery is unavailable.
        """
        if self._spec is not None:
            query.spec.require_compatible(self._spec)

        gallery = self._load_gallery()
        if gallery is None:
            return None

        by_user: dict[str, list[tuple[TemplateRecord, list[float]]]] = defaultdict(list)
        for rec in gallery:
            try:
                rec.spec.require_compatible(query.spec)
            except EmbeddingError:
                continue
            key = rec.user_code or rec.user_id or rec.template_id or ""
            by_user[key].append((rec, _record_scores(query.vector, rec)))

        candidates: list[UserCandidate] = []
        for user_key, entries in by_user.items():
            all_scores = [s for _, scores in entries for s in scores]
            if self._policy.aggregation == "mean":
                agg_score = float(sum(all_scores) / len(all_scores))
            else:
                agg_score = max(all_scores)
            agg_score = max(-1.0, min(1.0, agg_score))
            # Pick the best-scoring template record for this user as the candidate reference.
            best_rec = max(entries, key=lambda item: (max(item[1]), item[0].version))[0]
            candidates.append(
                UserCandidate(
                    user_code=best_rec.user_code,
                    user_id=best_rec.user_id,
                    face_template_id=best_rec.template_id,
                    similarity=agg_score,
                    template_version=best_rec.version,
                )
            )

        candidates.sort(key=lambda c: (-c.similarity, c.user_code))
        return candidates

    def match_embedding(
        self,
        query: Embedding,
        *,
        quality_passed: bool = True,
        quality_score: float | None = None,
    ) -> MatchResult:
        """Match a single-face query embedding against the active gallery."""
        pol = self._policy
        model_ver = query.spec.model_version

        if not quality_passed or (quality_score is not None and quality_score < pol.min_face_quality):
            return MatchResult(
                recognition_status=STATUS_UNCERTAIN,
                user_id=None,
                face_template_id=None,
                user_code=None,
                face_count=1,
                similarity_score=None,
                model_version=model_ver,
                threshold_config_version=pol.threshold_config_version,
                reason="poor_quality",
            )

        try:
            ranked = self.rank_users(query)
        except EmbeddingError:
            return MatchResult(
                recognition_status=STATUS_UNCERTAIN,
                user_id=None,
                face_template_id=None,
                user_code=None,
                face_count=1,
                similarity_score=None,
                model_version=model_ver,
                threshold_config_version=pol.threshold_config_version,
                reason="incompatible_embedding_spec",
            )

        if ranked is None:
            return MatchResult(
                recognition_status=STATUS_UNCERTAIN,
                user_id=None,
                face_template_id=None,
                user_code=None,
                face_count=1,
                similarity_score=None,
                model_version=model_ver,
                threshold_config_version=pol.threshold_config_version,
                reason="gallery_unavailable",
            )

        if not ranked:
            return MatchResult(
                recognition_status=STATUS_UNCERTAIN,
                user_id=None,
                face_template_id=None,
                user_code=None,
                face_count=1,
                similarity_score=None,
                model_version=model_ver,
                threshold_config_version=pol.threshold_config_version,
                reason="empty_gallery",
            )

        top1 = ranked[0]
        top2 = ranked[1] if len(ranked) > 1 else None
        runner_up_score = top2.similarity if top2 is not None else None
        margin = (top1.similarity - runner_up_score) if runner_up_score is not None else None

        if top1.similarity < pol.reject_threshold:
            return MatchResult(
                recognition_status=STATUS_UNKNOWN,
                user_id=None,
                face_template_id=None,
                user_code=None,
                face_count=1,
                similarity_score=top1.similarity,
                runner_up_score=runner_up_score,
                margin=margin,
                model_version=model_ver,
                threshold_config_version=pol.threshold_config_version,
                reason="below_reject_threshold",
            )

        if top1.similarity < pol.accept_threshold:
            return MatchResult(
                recognition_status=STATUS_UNCERTAIN,
                user_id=None,
                face_template_id=None,
                user_code=None,
                face_count=1,
                similarity_score=top1.similarity,
                runner_up_score=runner_up_score,
                margin=margin,
                model_version=model_ver,
                threshold_config_version=pol.threshold_config_version,
                reason="between_reject_and_accept",
            )

        if margin is not None and margin < pol.runner_up_margin:
            return MatchResult(
                recognition_status=STATUS_UNCERTAIN,
                user_id=None,
                face_template_id=None,
                user_code=None,
                face_count=1,
                similarity_score=top1.similarity,
                runner_up_score=runner_up_score,
                margin=margin,
                model_version=model_ver,
                threshold_config_version=pol.threshold_config_version,
                reason="ambiguous_margin",
            )

        return MatchResult(
            recognition_status=STATUS_MATCHED,
            user_id=top1.user_id,
            face_template_id=top1.face_template_id,
            user_code=top1.user_code,
            face_count=1,
            similarity_score=top1.similarity,
            runner_up_score=runner_up_score,
            margin=margin,
            model_version=model_ver,
            threshold_config_version=pol.threshold_config_version,
            reason=None,
        )

    def match_frames(self, frames: Sequence[FrameEvidence]) -> MatchResult:
        """Aggregate evidence across up to `policy.frame_budget` frames."""
        pol = self._policy
        budgeted = list(frames[: pol.frame_budget])
        if not budgeted:
            return MatchResult(
                recognition_status=STATUS_NO_FACE,
                user_id=None,
                face_template_id=None,
                user_code=None,
                face_count=0,
                similarity_score=None,
                threshold_config_version=pol.threshold_config_version,
                reason="no_frames",
            )

        max_faces = max(f.face_count for f in budgeted)
        if max_faces == 0:
            return MatchResult(
                recognition_status=STATUS_NO_FACE,
                user_id=None,
                face_template_id=None,
                user_code=None,
                face_count=0,
                similarity_score=None,
                threshold_config_version=pol.threshold_config_version,
                reason="no_face",
            )

        if max_faces >= 2:
            return MatchResult(
                recognition_status=STATUS_MULTIPLE_FACES,
                user_id=None,
                face_template_id=None,
                user_code=None,
                face_count=max_faces,
                similarity_score=None,
                threshold_config_version=pol.threshold_config_version,
                reason="multiple_faces",
            )

        per_frame: list[MatchResult] = []
        for f in budgeted:
            if f.face_count != 1:
                continue
            if f.embedding is None or not f.quality_passed:
                per_frame.append(
                    MatchResult(
                        recognition_status=STATUS_UNCERTAIN,
                        user_id=None,
                        face_template_id=None,
                        user_code=None,
                        face_count=1,
                        similarity_score=None,
                        threshold_config_version=pol.threshold_config_version,
                        reason=f.reason or "poor_quality",
                    )
                )
            else:
                per_frame.append(
                    self.match_embedding(
                        f.embedding,
                        quality_passed=f.quality_passed,
                        quality_score=f.quality_score,
                    )
                )

        if not per_frame:
            return MatchResult(
                recognition_status=STATUS_NO_FACE,
                user_id=None,
                face_template_id=None,
                user_code=None,
                face_count=0,
                similarity_score=None,
                threshold_config_version=pol.threshold_config_version,
                reason="no_face",
            )

        matched_frames = [r for r in per_frame if r.recognition_status == STATUS_MATCHED]
        matched_users = {r.user_code for r in matched_frames}

        # Conflicting identities across frames -> fail closed to uncertain.
        if len(matched_users) > 1:
            return MatchResult(
                recognition_status=STATUS_UNCERTAIN,
                user_id=None,
                face_template_id=None,
                user_code=None,
                face_count=1,
                similarity_score=None,
                model_version=matched_frames[0].model_version,
                threshold_config_version=pol.threshold_config_version,
                reason="conflicting_frames",
            )

        required_consistent = min(pol.min_consistent_frames, len(per_frame))
        if len(matched_users) == 1 and len(matched_frames) >= required_consistent:
            ref = matched_frames[0]
            mean_sim = float(sum(r.similarity_score for r in matched_frames if r.similarity_score is not None) / len(matched_frames))
            runner_ups = [r.runner_up_score for r in matched_frames if r.runner_up_score is not None]
            mean_ru = float(sum(runner_ups) / len(runner_ups)) if runner_ups else None
            margin = (mean_sim - mean_ru) if mean_ru is not None else None
            return MatchResult(
                recognition_status=STATUS_MATCHED,
                user_id=ref.user_id,
                face_template_id=ref.face_template_id,
                user_code=ref.user_code,
                face_count=1,
                similarity_score=max(-1.0, min(1.0, mean_sim)),
                runner_up_score=mean_ru,
                margin=margin,
                model_version=ref.model_version,
                threshold_config_version=pol.threshold_config_version,
                reason=None,
            )

        unknown_frames = [r for r in per_frame if r.recognition_status == STATUS_UNKNOWN]
        if len(unknown_frames) == len(per_frame):
            scores = [r.similarity_score for r in unknown_frames if r.similarity_score is not None]
            mean_sim = float(sum(scores) / len(scores)) if scores else None
            return MatchResult(
                recognition_status=STATUS_UNKNOWN,
                user_id=None,
                face_template_id=None,
                user_code=None,
                face_count=1,
                similarity_score=mean_sim,
                model_version=unknown_frames[0].model_version,
                threshold_config_version=pol.threshold_config_version,
                reason="below_reject_threshold",
            )

        scores = [r.similarity_score for r in per_frame if r.similarity_score is not None]
        mean_sim = float(sum(scores) / len(scores)) if scores else None
        model_ver = next((r.model_version for r in per_frame if r.model_version), None)
        return MatchResult(
            recognition_status=STATUS_UNCERTAIN,
            user_id=None,
            face_template_id=None,
            user_code=None,
            face_count=1,
            similarity_score=mean_sim,
            model_version=model_ver,
            threshold_config_version=pol.threshold_config_version,
            reason="inconsistent_or_uncertain_frames",
        )
