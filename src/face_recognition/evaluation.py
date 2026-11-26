"""Pairwise verification and open-set identification evaluation (Phase 6 & 10).

Keeps pairwise verification (FAR/FRR) strictly separate from open-set one-to-many
identification metrics, preserves explicit denominators (never dropping uncertain
or quality-rejected probes), and marks synthetic-vector reports as protocol-only.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import platform
import time
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from .alignment import align_face
from .backend_client import MockFacePort
from .detection import FaceDetection, FaceDetector, assess_quality, detect_faces
from .embeddings import Embedder, Embedding
from .events import build_face_event
from .matching import (
    STATUS_MATCHED,
    STATUS_MULTIPLE_FACES,
    STATUS_NO_FACE,
    STATUS_UNCERTAIN,
    STATUS_UNKNOWN,
    FaceMatcher,
    FrameEvidence,
    RecognitionPolicy,
    cosine_similarity,
)
from .preprocessing import PreprocessingConfig
from .synthetic import correlation_uuid, event_uuid
from .templates import TemplateRecord

VALID_SPLITS = ("calibration", "evaluation")


@dataclass(frozen=True)
class PairwiseTrial:
    """One pairwise comparison between two embeddings (genuine or impostor)."""

    similarity: float
    is_genuine: bool


@dataclass(frozen=True)
class PairwiseMetrics:
    threshold: float
    genuine_trials: int
    impostor_trials: int
    false_accepts: int
    false_rejects: int
    far: float | None
    frr: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "genuine_trials": self.genuine_trials,
            "impostor_trials": self.impostor_trials,
            "false_accepts": self.false_accepts,
            "false_rejects": self.false_rejects,
            "far": self.far,
            "frr": self.frr,
        }


@dataclass(frozen=True)
class ProbeSample:
    """One open-set identification probe. `expected_user_code=None` means unknown person."""

    probe_id: str
    expected_user_code: str | None
    embedding: Embedding | None
    quality_passed: bool = True
    quality_score: float | None = None
    face_count: int = 1
    condition: str = "normal"


@dataclass(frozen=True)
class IdentificationReport:
    split: str
    model_version: str
    threshold_config_version: str
    thresholds_calibrated: bool
    protocol_only: bool
    total_probes: int
    known_probes: int
    unknown_probes: int
    correct_known_matches: int
    wrong_user_accepts: int
    unknown_false_accepts: int
    unknown_correct_rejects: int
    uncertain_count: int
    quality_rejected_count: int
    no_face_count: int
    multiple_faces_count: int
    identification_accuracy: float | None
    wrong_user_accept_rate: float | None
    unknown_false_accept_rate: float | None
    unknown_detection_rate: float | None
    ambiguity_rate: float | None
    quality_rejection_rate: float | None
    by_condition: dict[str, dict[str, Any]]
    note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "model_version": self.model_version,
            "threshold_config_version": self.threshold_config_version,
            "thresholds_calibrated": self.thresholds_calibrated,
            "protocol_only": self.protocol_only,
            "denominators": {
                "total_probes": self.total_probes,
                "known_probes": self.known_probes,
                "unknown_probes": self.unknown_probes,
            },
            "counts": {
                "correct_known_matches": self.correct_known_matches,
                "wrong_user_accepts": self.wrong_user_accepts,
                "unknown_false_accepts": self.unknown_false_accepts,
                "unknown_correct_rejects": self.unknown_correct_rejects,
                "uncertain": self.uncertain_count,
                "quality_rejected": self.quality_rejected_count,
                "no_face": self.no_face_count,
                "multiple_faces": self.multiple_faces_count,
            },
            "rates": {
                "identification_accuracy": self.identification_accuracy,
                "wrong_user_accept_rate": self.wrong_user_accept_rate,
                "unknown_false_accept_rate": self.unknown_false_accept_rate,
                "unknown_detection_rate": self.unknown_detection_rate,
                "ambiguity_rate": self.ambiguity_rate,
                "quality_rejection_rate": self.quality_rejection_rate,
            },
            "by_condition": self.by_condition,
            "note": self.note,
        }


def _rate(num: int, den: int) -> float | None:
    return (num / den) if den > 0 else None


def build_pairwise_trials(
    probes: Sequence[ProbeSample],
    gallery: Sequence[TemplateRecord],
) -> list[PairwiseTrial]:
    """Create genuine/impostor pairwise comparison trials from usable probes and gallery templates."""
    trials: list[PairwiseTrial] = []
    for p in probes:
        if p.face_count != 1 or not p.quality_passed or p.embedding is None:
            continue
        for rec in gallery:
            sim = cosine_similarity(p.embedding.vector, rec.vector)
            is_genuine = (p.expected_user_code is not None and p.expected_user_code == rec.user_code)
            trials.append(PairwiseTrial(similarity=sim, is_genuine=is_genuine))
    return trials


def evaluate_pairwise(trials: Sequence[PairwiseTrial], threshold: float) -> PairwiseMetrics:
    """Compute pairwise FAR and FRR at `threshold`."""
    genuine = [t for t in trials if t.is_genuine]
    impostor = [t for t in trials if not t.is_genuine]
    false_accepts = sum(1 for t in impostor if t.similarity >= threshold)
    false_rejects = sum(1 for t in genuine if t.similarity < threshold)
    return PairwiseMetrics(
        threshold=float(threshold),
        genuine_trials=len(genuine),
        impostor_trials=len(impostor),
        false_accepts=false_accepts,
        false_rejects=false_rejects,
        far=_rate(false_accepts, len(impostor)),
        frr=_rate(false_rejects, len(genuine)),
    )


def evaluate_identification(
    matcher: FaceMatcher,
    probes: Sequence[ProbeSample],
    *,
    split: str,
    model_version: str,
    protocol_only: bool = True,
) -> IdentificationReport:
    """Evaluate open-set 1:N identification, keeping uncertain and quality-rejected probes in denominators."""
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")

    known_probes = 0
    unknown_probes = 0
    correct_known = 0
    wrong_user = 0
    unknown_fa = 0
    unknown_reject = 0
    uncertain = 0
    quality_rejected = 0
    no_face = 0
    multiple_faces = 0

    cond_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "known": 0, "unknown": 0, "correct_known": 0, "unknown_reject": 0, "uncertain": 0}
    )

    for probe in probes:
        is_known = probe.expected_user_code is not None
        c = cond_counts[probe.condition]
        c["total"] += 1
        if is_known:
            known_probes += 1
            c["known"] += 1
        else:
            unknown_probes += 1
            c["unknown"] += 1

        if probe.face_count != 1:
            result = matcher.match_frames([FrameEvidence(face_count=probe.face_count)])
        elif not probe.quality_passed or probe.embedding is None:
            quality_rejected += 1
            result = matcher.match_frames([
                FrameEvidence(
                    face_count=1,
                    embedding=probe.embedding,
                    quality_passed=False,
                    quality_score=probe.quality_score,
                    reason="poor_quality",
                )
            ])
        else:
            result = matcher.match_embedding(
                probe.embedding,
                quality_passed=probe.quality_passed,
                quality_score=probe.quality_score,
            )
            if result.reason == "poor_quality":
                quality_rejected += 1

        status = result.recognition_status
        if status == STATUS_NO_FACE:
            no_face += 1
        elif status == STATUS_MULTIPLE_FACES:
            multiple_faces += 1
        elif status == STATUS_UNCERTAIN:
            uncertain += 1
            c["uncertain"] += 1
        elif status == STATUS_UNKNOWN:
            if not is_known:
                unknown_reject += 1
                c["unknown_reject"] += 1
        elif status == STATUS_MATCHED:
            if is_known:
                if result.user_code == probe.expected_user_code:
                    correct_known += 1
                    c["correct_known"] += 1
                else:
                    wrong_user += 1
            else:
                unknown_fa += 1

    total = known_probes + unknown_probes
    by_condition = {
        cond: {
            **stats,
            "identification_accuracy": _rate(stats["correct_known"], stats["known"]),
            "unknown_detection_rate": _rate(stats["unknown_reject"], stats["unknown"]),
        }
        for cond, stats in sorted(cond_counts.items())
    }

    note = (
        "protocol-only synthetic vector report; does not establish real-world biometric accuracy"
        if protocol_only
        else "frozen-policy evaluation; liveness/anti-spoofing is untested"
    )
    pol: RecognitionPolicy = matcher.policy
    return IdentificationReport(
        split=split,
        model_version=model_version,
        threshold_config_version=pol.threshold_config_version,
        thresholds_calibrated=pol.thresholds_calibrated,
        protocol_only=protocol_only,
        total_probes=total,
        known_probes=known_probes,
        unknown_probes=unknown_probes,
        correct_known_matches=correct_known,
        wrong_user_accepts=wrong_user,
        unknown_false_accepts=unknown_fa,
        unknown_correct_rejects=unknown_reject,
        uncertain_count=uncertain,
        quality_rejected_count=quality_rejected,
        no_face_count=no_face,
        multiple_faces_count=multiple_faces,
        identification_accuracy=_rate(correct_known, known_probes),
        wrong_user_accept_rate=_rate(wrong_user, known_probes),
        unknown_false_accept_rate=_rate(unknown_fa, unknown_probes),
        unknown_detection_rate=_rate(unknown_reject, unknown_probes),
        ambiguity_rate=_rate(uncertain, total),
        quality_rejection_rate=_rate(quality_rejected, total),
        by_condition=by_condition,
        note=note,
    )


def sweep_calibration_thresholds(
    trials: Sequence[PairwiseTrial],
    thresholds: Sequence[float],
    *,
    split: str,
) -> list[PairwiseMetrics]:
    """Sweep thresholds on the CALIBRATION split only. Refuses `evaluation` split."""
    if split != "calibration":
        raise ValueError("Threshold tuning/sweeps are permitted on the 'calibration' split only")
    return [evaluate_pairwise(trials, t) for t in thresholds]


# ------------------------------------------------------- Phase 10 profiling
@dataclass(frozen=True)
class LatencySummary:
    """Sanitized percentile latency summary in milliseconds."""

    count: int
    p50_ms: float | None
    p95_ms: float | None
    max_ms: float | None
    mean_ms: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "p50_ms": round(self.p50_ms, 3) if self.p50_ms is not None else None,
            "p95_ms": round(self.p95_ms, 3) if self.p95_ms is not None else None,
            "max_ms": round(self.max_ms, 3) if self.max_ms is not None else None,
            "mean_ms": round(self.mean_ms, 3) if self.mean_ms is not None else None,
        }


def summarize_latencies(samples_ms: Sequence[float]) -> LatencySummary:
    """Compute p50, p95, max, and mean latency in milliseconds."""
    if not samples_ms:
        return LatencySummary(0, None, None, None, None)
    arr = np.asarray(samples_ms, dtype=np.float64)
    return LatencySummary(
        count=int(arr.size),
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        max_ms=float(np.max(arr)),
        mean_ms=float(np.mean(arr)),
    )


def hardware_metadata(runtime: str = "cpu") -> dict[str, str]:
    """Record sanitized hardware/runtime environment for reproducible evaluation reports."""
    return {
        "runtime": runtime,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "python_version": platform.python_version(),
    }


def _profile_frame(seed: int = 0, size: int = 240) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((size, size, 3), 128, dtype=np.uint8)
    noise = rng.integers(-45, 46, size=(size, size, 3), dtype=np.int16)
    img = np.clip(base.astype(np.int16) + noise, 25, 230).astype(np.uint8)
    for k in range(30, size - 30, 14):
        cv2.line(img, (k, 30), (k, size - 30), (60, 180, 120), 1)
        cv2.line(img, (30, k), (size - 30, k), (180, 80, 160), 1)
    return img


def profile_pipeline_latency(
    *,
    detector: FaceDetector,
    embedder: Embedder,
    preprocessing: PreprocessingConfig,
    matcher: FaceMatcher,
    runs: int = 20,
    monotonic: Callable[[], float] = time.perf_counter,
    runtime: str = "cpu",
) -> dict[str, Any]:
    """Measure per-stage and end-to-end p50/p95 latencies across `runs` synthetic tasks."""
    if runs < 1:
        raise ValueError("runs must be >= 1")

    det_ms: list[float] = []
    align_ms: list[float] = []
    emb_ms: list[float] = []
    match_ms: list[float] = []
    delivery_ms: list[float] = []
    e2e_ms: list[float] = []
    tasks_accepted = 0

    now = datetime(2026, 11, 24, 2, 15, 0, tzinfo=timezone.utc)
    clock = lambda: now

    for idx in range(1, runs + 1):
        frame = _profile_frame(seed=idx)
        task = {
            "correlation_id": correlation_uuid(idx),
            "trigger_event_id": event_uuid(idx),
            "gate_id": "gate-north",
            "lane_id": "lane-car-in",
            "direction": "entry",
            "expires_at": (now + timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        backend = MockFacePort("face-entry-01", [task], clock)

        t_start = monotonic()
        t0 = monotonic()
        det = detect_faces(frame, detector, max_pixels=preprocessing.limits.max_pixels)
        if det.faces:
            assess_quality(frame, det.faces[0], preprocessing.quality)
        det_ms.append((monotonic() - t0) * 1000.0)

        t0 = monotonic()
        aligned = align_face(frame, det.faces[0].landmarks, preprocessing.template, crop_size=preprocessing.crop_size)
        align_ms.append((monotonic() - t0) * 1000.0)

        t0 = monotonic()
        embedding = embedder.embed(aligned.image)
        emb_ms.append((monotonic() - t0) * 1000.0)

        t0 = monotonic()
        res = matcher.match_embedding(embedding)
        match_ms.append((monotonic() - t0) * 1000.0)

        t0 = monotonic()
        ev = build_face_event(
            task=task,
            producer_id="face-entry-01",
            recognition_status=res.recognition_status,
            face_count=res.face_count,
            model_version=embedding.spec.model_version,
            threshold_config_version=matcher.policy.threshold_config_version,
            occurred_at=now,
            similarity_score=res.similarity_score,
            user_id=res.user_id,
            face_template_id=res.face_template_id,
        )
        status, _ = backend.submit_face(ev)
        delivery_ms.append((monotonic() - t0) * 1000.0)
        e2e_ms.append((monotonic() - t_start) * 1000.0)
        if status == 202:
            tasks_accepted += 1

    return {
        "hardware": hardware_metadata(runtime=runtime),
        "runs": runs,
        "end_to_end_tasks_accepted": tasks_accepted,
        "end_to_end_task_correctness": tasks_accepted / runs,
        "stages": {
            "detection": summarize_latencies(det_ms).to_dict(),
            "alignment": summarize_latencies(align_ms).to_dict(),
            "embedding": summarize_latencies(emb_ms).to_dict(),
            "matching": summarize_latencies(match_ms).to_dict(),
            "delivery": summarize_latencies(delivery_ms).to_dict(),
            "end_to_end": summarize_latencies(e2e_ms).to_dict(),
        },
    }
