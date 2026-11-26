"""Unit tests for zero-dependency sanitized SVG evaluation charts (`charts.py`)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from face_recognition.charts import compute_roc_auc, compute_roc_curve, compute_threshold_curve
from face_recognition.evaluation import PairwiseTrial

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_YAML = REPO_ROOT / "configs" / "recognition_policy.yaml"


def _load_eval_cli():
    script = REPO_ROOT / "scripts" / "evaluate_model.py"
    spec = importlib.util.spec_from_file_location("evaluate_model_cli_charts", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_roc_auc_perfect_with_negative_impostors_and_empty():
    trials = [
        PairwiseTrial(0.95, True),
        PairwiseTrial(0.85, True),
        PairwiseTrial(-0.40, False),
        PairwiseTrial(-0.15, False),
        PairwiseTrial(0.10, False),
    ]
    curve = compute_roc_curve(trials)
    assert compute_roc_auc(curve) == pytest.approx(1.0)
    assert compute_roc_auc(compute_threshold_curve([], num_points=5)) is None


def test_evaluate_model_writes_four_valid_sanitized_svg_charts(tmp_path, capsys):
    cli = _load_eval_cli()
    plot_dir = tmp_path / "charts"
    rc = cli.main([
        "--mode", "synthetic",
        "--split", "evaluation",
        "--policy", str(POLICY_YAML),
        "--profile-runs", "5",
        "--plot-dir", str(plot_dir),
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    expected = [
        "far_frr_vs_threshold.svg",
        "open_set_breakdown.svg",
        "roc_curve.svg",
        "stage_latency.svg",
    ]
    assert out["charts_written"] == expected
    assert out["pairwise_verification"]["roc_auc"] == pytest.approx(1.0)
    assert str(tmp_path) not in json.dumps(out)  # no private path leakage
    assert "AUC = 1.0000" in (plot_dir / "roc_curve.svg").read_text(encoding="utf-8")

    for name in expected:
        svg_path = plot_dir / name
        assert svg_path.is_file()
        text = svg_path.read_text(encoding="utf-8")
        # Must parse as valid XML/SVG and contain no biometric vectors
        root = ET.fromstring(text)
        assert root.tag.endswith("svg")
        assert "embedding" not in text.lower() or "embedding" in name or "stage_latency" in name
