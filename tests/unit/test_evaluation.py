"""Unit tests for Phase 6 evaluation (`evaluation.py`) and `scripts/evaluate_model.py`."""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path

import pytest

from face_recognition.embeddings import FakeEmbedder
from face_recognition.evaluation import (
    PairwiseTrial,
    ProbeSample,
    evaluate_identification,
    evaluate_pairwise,
    profile_pipeline_latency,
    summarize_latencies,
    sweep_calibration_thresholds,
)
from face_recognition.matching import FaceMatcher, RecognitionPolicy
from face_recognition.preprocessing import PreprocessingConfig
from face_recognition.synthetic import template_uuid, user_uuid
from face_recognition.templates import InMemoryTemplateStore, TemplateRecord
from face_recognition.utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_YAML = REPO_ROOT / "configs" / "recognition_policy.yaml"
ENTRY_YAML = REPO_ROOT / "configs" / "entry.example.yaml"
NOW = datetime(2026, 11, 24, 2, 0, tzinfo=timezone.utc)


def test_pairwise_far_and_frr_exact():
    trials = [
        PairwiseTrial(similarity=0.90, is_genuine=True),
        PairwiseTrial(similarity=0.50, is_genuine=True),   # false reject at 0.65
        PairwiseTrial(similarity=0.80, is_genuine=False),  # false accept at 0.65
        PairwiseTrial(similarity=0.20, is_genuine=False),
        PairwiseTrial(similarity=0.10, is_genuine=False),
        PairwiseTrial(similarity=0.30, is_genuine=False),
    ]
    m = evaluate_pairwise(trials, threshold=0.65)
    assert m.genuine_trials == 2 and m.false_rejects == 1 and m.frr == pytest.approx(0.5)
    assert m.impostor_trials == 4 and m.false_accepts == 1 and m.far == pytest.approx(0.25)

    # Empty denominator returns None safely
    empty = evaluate_pairwise([], threshold=0.65)
    assert empty.far is None and empty.frr is None


def test_calibration_sweep_refuses_evaluation_split():
    trials = [PairwiseTrial(0.8, True), PairwiseTrial(0.2, False)]
    res = sweep_calibration_thresholds(trials, [0.4, 0.6], split="calibration")
    assert len(res) == 2 and res[0].far == 0.0 and res[0].frr == 0.0
    with pytest.raises(ValueError, match="calibration"):
        sweep_calibration_thresholds(trials, [0.4, 0.6], split="evaluation")


def test_open_set_identification_preserves_denominators_and_slices():
    emb = FakeEmbedder()
    store = InMemoryTemplateStore(emb.spec)
    for n in (1, 2):
        code = f"U{n:03d}"
        store.activate(
            TemplateRecord(
                template_id=template_uuid(n),
                user_id=user_uuid(n),
                user_code=code,
                version=1,
                spec=emb.spec,
                vector=emb.synthetic_embedding(code, sample=0).vector,
                source_image_ids=(f"{code}-0",),
                approval_ref="synthetic-fixture",
                source_kind="synthetic",
                operation_id=f"op-{code}",
                created_at=NOW,
            )
        )
    pol = RecognitionPolicy(
        threshold_config_version="face-policy-1",
        accept_threshold=0.65,
        reject_threshold=0.45,
        runner_up_margin=0.08,
    )
    matcher = FaceMatcher(store, pol, spec=emb.spec)

    probes = [
        ProbeSample("p1", "U001", emb.synthetic_embedding("U001", sample=10, noise=0.2), condition="normal"),
        # Quality-rejected known probe MUST remain in known_probes denominator!
        ProbeSample("p2", "U001", emb.synthetic_embedding("U001", sample=11, noise=0.2), quality_passed=False, condition="low_light"),
        # Unknown probe cleanly rejected
        ProbeSample("p3", None, emb.synthetic_embedding("UNK_99", sample=10, noise=0.2), condition="normal"),
        # Multiple-faces probe
        ProbeSample("p4", "U002", None, face_count=2, condition="angled"),
    ]
    report = evaluate_identification(
        matcher, probes, split="evaluation", model_version=emb.spec.model_version, protocol_only=True
    )
    assert report.known_probes == 3
    assert report.unknown_probes == 1
    assert report.total_probes == 4
    assert report.correct_known_matches == 1
    assert report.identification_accuracy == pytest.approx(1 / 3)
    assert report.unknown_correct_rejects == 1
    assert report.unknown_detection_rate == pytest.approx(1.0)
    assert report.quality_rejected_count == 1
    assert report.multiple_faces_count == 1
    assert report.protocol_only is True
    assert set(report.by_condition) == {"angled", "low_light", "normal"}


def _load_eval_cli():
    script = REPO_ROOT / "scripts" / "evaluate_model.py"
    spec = importlib.util.spec_from_file_location("evaluate_model_cli", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("split", ["calibration", "evaluation"])
def test_evaluate_model_cli_synthetic_splits(split, capsys):
    cli = _load_eval_cli()
    rc = cli.main(["--mode", "synthetic", "--split", split, "--policy", str(POLICY_YAML)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["split"] == split
    assert out["open_set_identification"]["protocol_only"] is True
    assert out["open_set_identification"]["rates"]["identification_accuracy"] == pytest.approx(1.0)
    assert out["open_set_identification"]["rates"]["unknown_detection_rate"] == pytest.approx(1.0)
    assert out["pairwise_verification"]["far"] == pytest.approx(0.0)
    assert out["pairwise_verification"]["frr"] == pytest.approx(0.0)


def test_evaluate_model_cli_refuses_real_mode(capsys):
    cli = _load_eval_cli()
    assert cli.main(["--mode", "real", "--split", "evaluation", "--policy", str(POLICY_YAML)]) == 2
    assert "Refused:" in capsys.readouterr().err


def test_latency_summary_and_pipeline_profiling():
    empty = summarize_latencies([])
    assert empty.count == 0 and empty.p50_ms is None and empty.p95_ms is None

    summary = summarize_latencies([1.0, 2.0, 3.0, 4.0, 5.0])
    assert summary.count == 5 and summary.p50_ms == pytest.approx(3.0) and summary.max_ms == pytest.approx(5.0)

    cli = _load_eval_cli()
    preproc = PreprocessingConfig.from_config(load_config(ENTRY_YAML))
    emb = FakeEmbedder(preprocessing_version=preproc.version)
    store = cli._build_synthetic_gallery(emb)
    pol = cli._load_policy_file(POLICY_YAML)
    matcher = FaceMatcher(store, pol, spec=emb.spec)

    prof = profile_pipeline_latency(
        detector=cli._ProfileDetector(),
        embedder=cli._ProfileEmbedder(emb),
        preprocessing=preproc,
        matcher=matcher,
        runs=5,
        runtime="cpu",
    )
    assert prof["runs"] == 5 and prof["end_to_end_tasks_accepted"] == 5
    assert prof["hardware"]["runtime"] == "cpu"
    for stage in ("detection", "alignment", "embedding", "matching", "delivery", "end_to_end"):
        assert prof["stages"][stage]["count"] == 5
        assert prof["stages"][stage]["p50_ms"] >= 0.0
        assert prof["stages"][stage]["p95_ms"] >= prof["stages"][stage]["p50_ms"]
