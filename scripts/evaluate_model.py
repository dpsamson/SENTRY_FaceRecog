"""Model calibration, frozen-policy evaluation, and latency profiling CLI (Phase 6 & 10).

Usage:
    python scripts/evaluate_model.py --mode synthetic --split calibration --policy configs/recognition_policy.yaml
    python scripts/evaluate_model.py --mode synthetic --split evaluation --policy configs/recognition_policy.yaml

Uses disjoint synthetic sessions for enrollment, calibration, and evaluation,
and disjoint unknown subjects between calibration and evaluation. Reports
pairwise verification (FAR/FRR) separately from open-set 1:N identification,
measures per-stage and end-to-end p50/p95 latency on named hardware, and marks
synthetic runs as protocol-only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
import yaml

from face_recognition.charts import compute_roc_auc, compute_threshold_curve, write_evaluation_charts
from face_recognition.detection import FaceDetection
from face_recognition.embeddings import FakeEmbedder
from face_recognition.enrollment import EnrollmentSample, EnrollmentService, MockEnrollmentPort
from face_recognition.evaluation import (
    ProbeSample,
    build_pairwise_trials,
    evaluate_identification,
    evaluate_pairwise,
    profile_pipeline_latency,
)
from face_recognition.matching import FaceMatcher, MatchingError, RecognitionPolicy
from face_recognition.preprocessing import PreprocessingConfig
from face_recognition.synthetic import user_uuid
from face_recognition.templates import InMemoryTemplateStore
from face_recognition.utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY = REPO_ROOT / "configs" / "recognition_policy.yaml"
DEFAULT_ENTRY = REPO_ROOT / "configs" / "entry.example.yaml"
COHORT = [f"U{n:03d}" for n in range(1, 8)]  # U001..U007 (U007 is one identity)


class _ProfileDetector:
    def detect(self, image_bgr: np.ndarray):
        lm = np.array(
            [[92.0, 96.0], [148.0, 96.0], [120.0, 124.0], [98.0, 152.0], [142.0, 152.0]],
            dtype=np.float32,
        )
        return (FaceDetection(box=(60.0, 56.0, 120.0, 132.0), landmarks=lm, score=0.98),)


class _ProfileEmbedder:
    def __init__(self, base: FakeEmbedder):
        self._base = base
        self._n = 0

    @property
    def spec(self):
        return self._base.spec

    def embed(self, aligned_bgr: np.ndarray):
        self._n += 1
        return self._base.synthetic_embedding("U007", sample=300 + self._n, noise=0.2)

    def embed_batch(self, aligned_bgrs):
        return [self.embed(x) for x in aligned_bgrs]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate face matching policy and profile latency (Phase 6 & 10).")
    p.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    p.add_argument("--split", choices=["calibration", "evaluation"], required=True)
    p.add_argument("--policy", type=Path, default=DEFAULT_POLICY, help="Path to recognition_policy.yaml")
    p.add_argument("--probes-per-user", type=int, default=4)
    p.add_argument("--unknown-subjects", type=int, default=5)
    p.add_argument("--noise", type=float, default=0.30, help="Synthetic within-identity variation")
    p.add_argument("--profile-runs", type=int, default=20, help="End-to-end synthetic latency profiling runs")
    p.add_argument(
        "--plot-dir",
        type=Path,
        default=None,
        help="Optional directory to write sanitized SVG charts (e.g. outputs/charts)",
    )
    return p


def _load_policy_file(path: Path) -> RecognitionPolicy:
    if not path.is_file():
        raise MatchingError(f"Policy file not found: {path.name}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise MatchingError("Policy YAML must be a mapping")
    return RecognitionPolicy.from_config(data)


def _build_synthetic_gallery(embedder: FakeEmbedder) -> InMemoryTemplateStore:
    store = InMemoryTemplateStore(embedder.spec)
    port = MockEnrollmentPort()
    user_map = {c: user_uuid(int(c[1:])) for c in COHORT}
    svc = EnrollmentService(
        store=store,
        port=port,
        user_map=user_map,
        clock=lambda: datetime(2026, 11, 24, 2, 0, tzinfo=timezone.utc),
        mode="synthetic",
    )
    for code in COHORT:
        # Enrollment uses samples 0..4 (disjoint from calibration 100.. and evaluation 200..)
        samples = [
            EnrollmentSample(
                image_id=f"{code}-enroll-{i:03d}",
                user_code=code,
                quality=0.9,
                embedding=embedder.synthetic_embedding(code, sample=i, noise=0.25),
                approval_ref="synthetic-fixture",
            )
            for i in range(5)
        ]
        svc.enroll(code, samples)
    return store


def _build_synthetic_probes(
    embedder: FakeEmbedder,
    *,
    split: str,
    probes_per_user: int,
    unknown_subjects: int,
    noise: float,
) -> list[ProbeSample]:
    sample_offset = 100 if split == "calibration" else 200
    unk_prefix = "UNK_CAL" if split == "calibration" else "UNK_EVAL"
    conditions = ("normal", "low_light", "angled")

    probes: list[ProbeSample] = []
    for code in COHORT:
        for i in range(probes_per_user):
            cond = conditions[i % len(conditions)]
            probes.append(
                ProbeSample(
                    probe_id=f"{split}-{code}-{i:03d}",
                    expected_user_code=code,
                    embedding=embedder.synthetic_embedding(code, sample=sample_offset + i, noise=noise),
                    quality_passed=True,
                    quality_score=0.9,
                    condition=cond,
                )
            )
    for u in range(1, unknown_subjects + 1):
        unk_id = f"{unk_prefix}_{u:02d}"
        probes.append(
            ProbeSample(
                probe_id=f"{split}-{unk_id}",
                expected_user_code=None,
                embedding=embedder.synthetic_embedding(unk_id, sample=sample_offset + u, noise=noise),
                quality_passed=True,
                quality_score=0.9,
                condition="normal",
            )
        )
    return probes


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode != "synthetic":
        print(
            "Refused: real dataset evaluation requires approved private evaluation data and weights.",
            file=sys.stderr,
        )
        return 2

    try:
        policy = _load_policy_file(args.policy)
        entry_cfg = load_config(DEFAULT_ENTRY)
        preproc = PreprocessingConfig.from_config(entry_cfg)
    except (MatchingError, OSError, yaml.YAMLError, ValueError) as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 2

    embedder = FakeEmbedder(preprocessing_version=preproc.version)
    store = _build_synthetic_gallery(embedder)
    matcher = FaceMatcher(store, policy, spec=embedder.spec)
    probes = _build_synthetic_probes(
        embedder,
        split=args.split,
        probes_per_user=args.probes_per_user,
        unknown_subjects=args.unknown_subjects,
        noise=args.noise,
    )

    trials = build_pairwise_trials(probes, store.active_templates())
    pairwise = evaluate_pairwise(trials, policy.accept_threshold)
    roc_auc = compute_roc_auc(compute_threshold_curve(trials))
    identification = evaluate_identification(
        matcher,
        probes,
        split=args.split,
        model_version=embedder.spec.model_version,
        protocol_only=True,
    )
    latency = profile_pipeline_latency(
        detector=_ProfileDetector(),
        embedder=_ProfileEmbedder(embedder),
        preprocessing=preproc,
        matcher=matcher,
        runs=args.profile_runs,
        runtime="cpu",
    )

    charts_written: list[str] = []
    if args.plot_dir is not None:
        charts_written = write_evaluation_charts(
            args.plot_dir,
            trials=trials,
            operating_point=pairwise,
            identification=identification,
            latency_profile=latency,
            accept_threshold=policy.accept_threshold,
            reject_threshold=policy.reject_threshold,
        )

    print(
        json.dumps(
            {
                "mode": args.mode,
                "split": args.split,
                "pairwise_verification": {**pairwise.to_dict(), "roc_auc": roc_auc},
                "open_set_identification": identification.to_dict(),
                "latency_profile": latency,
                "charts_written": charts_written,
                "limitations": [
                    "Synthetic vectors validate code paths and protocol only, not real-world biometric accuracy.",
                    "Seven baseline participants cannot support broad population accuracy guarantees.",
                    "Liveness and anti-spoofing are not implemented or tested.",
                    "Thresholds in configs/recognition_policy.yaml remain uncalibrated placeholders until tuned on consented calibration sessions.",
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
