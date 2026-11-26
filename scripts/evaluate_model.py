"""Model calibration and frozen-policy evaluation CLI (Phase 6 & 10).

Usage:
    python scripts/evaluate_model.py --mode synthetic --split calibration --policy configs/recognition_policy.yaml
    python scripts/evaluate_model.py --mode synthetic --split evaluation --policy configs/recognition_policy.yaml

Uses disjoint synthetic sessions for enrollment, calibration, and evaluation,
and disjoint unknown subjects between calibration and evaluation. Reports
pairwise verification (FAR/FRR) separately from open-set 1:N identification
and marks synthetic runs as protocol-only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Sequence

import yaml

from face_recognition.embeddings import FakeEmbedder
from face_recognition.enrollment import EnrollmentSample, EnrollmentService, MockEnrollmentPort
from face_recognition.evaluation import (
    ProbeSample,
    build_pairwise_trials,
    evaluate_identification,
    evaluate_pairwise,
)
from face_recognition.matching import FaceMatcher, MatchingError, RecognitionPolicy
from face_recognition.synthetic import user_uuid
from face_recognition.templates import InMemoryTemplateStore

DEFAULT_POLICY = Path(__file__).resolve().parents[1] / "configs" / "recognition_policy.yaml"
COHORT = [f"U{n:03d}" for n in range(1, 8)]  # U001..U007 (U007 is one identity)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate face matching policy (Phase 6 & 10).")
    p.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    p.add_argument("--split", choices=["calibration", "evaluation"], required=True)
    p.add_argument("--policy", type=Path, default=DEFAULT_POLICY, help="Path to recognition_policy.yaml")
    p.add_argument("--probes-per-user", type=int, default=4)
    p.add_argument("--unknown-subjects", type=int, default=5)
    p.add_argument("--noise", type=float, default=0.30, help="Synthetic within-identity variation")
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
    # Disjoint sample offsets and unknown subject IDs per split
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
    except (MatchingError, OSError, yaml.YAMLError) as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 2

    embedder = FakeEmbedder()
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
    identification = evaluate_identification(
        matcher,
        probes,
        split=args.split,
        model_version=embedder.spec.model_version,
        protocol_only=True,
    )

    print(
        json.dumps(
            {
                "mode": args.mode,
                "split": args.split,
                "pairwise_verification": pairwise.to_dict(),
                "open_set_identification": identification.to_dict(),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
