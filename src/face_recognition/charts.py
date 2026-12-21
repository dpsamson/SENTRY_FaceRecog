"""Zero-dependency sanitized SVG chart generators for Phase 10 evaluation reports.

Generates four clean vector charts with zero biometric data (no images, no
embeddings, no personal names) and explicit protocol-only labeling when running
on synthetic vectors:
  1. roc_curve.svg              — ROC curve (TPR vs FPR) with AUC & operating point
  2. far_frr_vs_threshold.svg   — FAR & FRR across cosine similarity thresholds
  3. stage_latency.svg          — Per-stage & end-to-end p50/p95 latency (ms)
  4. open_set_breakdown.svg     — Open-set identification & condition breakdown
"""
from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any, Mapping, Sequence

from .evaluation import IdentificationReport, PairwiseMetrics, PairwiseTrial, evaluate_pairwise

_BG = "#ffffff"
_GRID = "#e5e7eb"
_AXIS = "#374151"
_TEXT = "#111827"
_MUTED = "#6b7280"
_BLUE = "#2563eb"
_RED = "#dc2626"
_GREEN = "#16a34a"
_AMBER = "#d97706"
_PURPLE = "#7c3aed"


def compute_threshold_curve(
    trials: Sequence[PairwiseTrial],
    num_points: int = 41,
    *,
    low: float = 0.0,
    high: float = 1.0,
) -> list[PairwiseMetrics]:
    """Evaluate pairwise FAR/FRR across evenly spaced cosine thresholds in [low, high]."""
    if num_points < 2:
        raise ValueError("num_points must be >= 2")
    step = (high - low) / (num_points - 1)
    thresholds = [low + i * step for i in range(num_points)]
    return [evaluate_pairwise(trials, t) for t in thresholds]


def compute_roc_curve(trials: Sequence[PairwiseTrial], num_points: int = 81) -> list[PairwiseMetrics]:
    """Evaluate full ROC curve across cosine range [-1.0, 1.0] plus strict upper endpoint."""
    curve = compute_threshold_curve(trials, num_points=num_points, low=-1.0, high=1.0)
    curve.append(evaluate_pairwise(trials, 1.0 + 1e-6))
    return curve


def compute_roc_auc(curve: Sequence[PairwiseMetrics]) -> float | None:
    """Compute ROC AUC via trapezoidal rule from a threshold sweep."""
    pts: list[tuple[float, float]] = []
    for m in curve:
        if m.far is not None and m.frr is not None:
            pts.append((float(m.far), 1.0 - float(m.frr)))
    if len(pts) < 2:
        return None
    pts.extend([(0.0, 0.0), (1.0, 1.0)])
    pts.sort(key=lambda p: (p[0], p[1]))
    area = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        area += (x1 - x0) * (y0 + y1) * 0.5
    return max(0.0, min(1.0, area))


def _svg_header(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="{_BG}"/>',
        '<style>'
        'text { font-family: "Segoe UI", Arial, sans-serif; }'
        f'.title {{ font-size: 16px; font-weight: 700; fill: {_TEXT}; }}'
        f'.sub {{ font-size: 11px; fill: {_MUTED}; }}'
        f'.axis {{ font-size: 11px; fill: {_AXIS}; }}'
        f'.lbl {{ font-size: 10px; fill: {_AXIS}; }}'
        '</style>',
        f'<text x="24" y="30" class="title">{escape(title)}</text>',
        f'<text x="24" y="48" class="sub">{escape(subtitle)}</text>',
    ]


def render_roc_svg(
    curve: Sequence[PairwiseMetrics],
    *,
    operating_point: PairwiseMetrics,
    split: str,
    model_version: str,
    protocol_only: bool = True,
) -> str:
    w, h = 680, 440
    left, right, top, bottom = 72, 36, 70, 64
    pw, ph = w - left - right, h - top - bottom

    auc = compute_roc_auc(curve)
    auc_text = f"AUC = {auc:.4f}" if auc is not None else "AUC = n/a"
    tag = "PROTOCOL-ONLY (SYNTHETIC)" if protocol_only else "FROZEN EVALUATION"
    lines = _svg_header(
        w, h,
        f"ROC Curve — Pairwise Verification ({split})",
        f"{tag} | model={model_version} | {auc_text} | genuine={operating_point.genuine_trials}, impostor={operating_point.impostor_trials}",
    )

    # Grid & axes
    for i in range(6):
        val = i / 5.0
        gx = left + val * pw
        gy = top + (1.0 - val) * ph
        lines.append(f'<line x1="{gx:.1f}" y1="{top}" x2="{gx:.1f}" y2="{top + ph}" stroke="{_GRID}" stroke-width="1"/>')
        lines.append(f'<line x1="{left}" y1="{gy:.1f}" x2="{left + pw}" y2="{gy:.1f}" stroke="{_GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{gx:.1f}" y="{top + ph + 18}" text-anchor="middle" class="lbl">{val:.1f}</text>')
        lines.append(f'<text x="{left - 10}" y="{gy + 4:.1f}" text-anchor="end" class="lbl">{val:.1f}</text>')

    lines.append(f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="{_AXIS}" stroke-width="1.2"/>')
    # Random diagonal
    lines.append(f'<line x1="{left}" y1="{top + ph}" x2="{left + pw}" y2="{top}" stroke="#9ca3af" stroke-dasharray="5,5" stroke-width="1.2"/>')

    pts = [(float(m.far), 1.0 - float(m.frr)) for m in curve if m.far is not None and m.frr is not None]
    if pts:
        pts.extend([(0.0, 0.0), (1.0, 1.0)])
        pts.sort(key=lambda p: (p[0], p[1]))
        poly = " ".join(f"{left + x * pw:.1f},{top + (1.0 - y) * ph:.1f}" for x, y in pts)
        area_pts = f"{left:.1f},{top + ph:.1f} {poly} {left + pw:.1f},{top + ph:.1f}"
        lines.append(f'<polygon points="{area_pts}" fill="{_BLUE}" fill-opacity="0.12"/>')
        lines.append(f'<polyline points="{poly}" fill="none" stroke="{_BLUE}" stroke-width="2.4"/>')

    if operating_point.far is not None and operating_point.frr is not None:
        ox = left + float(operating_point.far) * pw
        oy = top + float(operating_point.frr) * ph
        lines.append(f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="5.5" fill="{_RED}" stroke="#ffffff" stroke-width="1.5"/>')
        lines.append(
            f'<text x="{min(ox + 10, left + pw - 160):.1f}" y="{max(oy - 8, top + 16):.1f}" class="lbl" fill="{_RED}">'
            f'Policy @ {operating_point.threshold:.2f} (FAR={operating_point.far:.3f}, TPR={1.0 - operating_point.frr:.3f})</text>'
        )

    lines.append(f'<text x="{left + pw / 2:.1f}" y="{h - 16}" text-anchor="middle" class="axis">False Accept Rate (FPR / FAR)</text>')
    lines.append(
        f'<text x="20" y="{top + ph / 2:.1f}" text-anchor="middle" class="axis" '
        f'transform="rotate(-90 20 {top + ph / 2:.1f})">True Positive Rate (1 - FRR)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def render_far_frr_svg(
    curve: Sequence[PairwiseMetrics],
    *,
    accept_threshold: float,
    reject_threshold: float,
    split: str,
    model_version: str,
    protocol_only: bool = True,
) -> str:
    w, h = 680, 440
    left, right, top, bottom = 72, 36, 70, 64
    pw, ph = w - left - right, h - top - bottom

    tag = "PROTOCOL-ONLY (SYNTHETIC)" if protocol_only else "FROZEN EVALUATION"
    lines = _svg_header(
        w, h,
        f"FAR & FRR vs. Cosine Threshold ({split})",
        f"{tag} | model={model_version} | reject={reject_threshold:.2f}, accept={accept_threshold:.2f}",
    )

    for i in range(6):
        val = i / 5.0
        gx = left + val * pw
        gy = top + (1.0 - val) * ph
        lines.append(f'<line x1="{gx:.1f}" y1="{top}" x2="{gx:.1f}" y2="{top + ph}" stroke="{_GRID}" stroke-width="1"/>')
        lines.append(f'<line x1="{left}" y1="{gy:.1f}" x2="{left + pw}" y2="{gy:.1f}" stroke="{_GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{gx:.1f}" y="{top + ph + 18}" text-anchor="middle" class="lbl">{val:.1f}</text>')
        lines.append(f'<text x="{left - 10}" y="{gy + 4:.1f}" text-anchor="end" class="lbl">{val:.1f}</text>')

    lines.append(f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="{_AXIS}" stroke-width="1.2"/>')

    # Threshold reference lines
    for t_val, color, label in (
        (reject_threshold, _AMBER, f"reject ({reject_threshold:.2f})"),
        (accept_threshold, _GREEN, f"accept ({accept_threshold:.2f})"),
    ):
        if 0.0 <= t_val <= 1.0:
            tx = left + t_val * pw
            lines.append(f'<line x1="{tx:.1f}" y1="{top}" x2="{tx:.1f}" y2="{top + ph}" stroke="{color}" stroke-dasharray="4,4" stroke-width="1.6"/>')
            lines.append(f'<text x="{tx + 4:.1f}" y="{top + 14}" class="lbl" fill="{color}">{escape(label)}</text>')

    far_pts = [(m.threshold, float(m.far)) for m in curve if m.far is not None]
    frr_pts = [(m.threshold, float(m.frr)) for m in curve if m.frr is not None]
    if far_pts:
        poly = " ".join(f"{left + t * pw:.1f},{top + (1.0 - y) * ph:.1f}" for t, y in far_pts)
        lines.append(f'<polyline points="{poly}" fill="none" stroke="{_RED}" stroke-width="2.4"/>')
    if frr_pts:
        poly = " ".join(f"{left + t * pw:.1f},{top + (1.0 - y) * ph:.1f}" for t, y in frr_pts)
        lines.append(f'<polyline points="{poly}" fill="none" stroke="{_BLUE}" stroke-width="2.4"/>')

    # Legend
    lx, ly = left + pw - 165, top + ph - 44
    lines.append(f'<rect x="{lx}" y="{ly}" width="155" height="36" rx="4" fill="#ffffff" stroke="{_GRID}"/>')
    lines.append(f'<line x1="{lx + 10}" y1="{ly + 12}" x2="{lx + 30}" y2="{ly + 12}" stroke="{_RED}" stroke-width="2.4"/>')
    lines.append(f'<text x="{lx + 36}" y="{ly + 16}" class="lbl">FAR (False Accept)</text>')
    lines.append(f'<line x1="{lx + 10}" y1="{ly + 26}" x2="{lx + 30}" y2="{ly + 26}" stroke="{_BLUE}" stroke-width="2.4"/>')
    lines.append(f'<text x="{lx + 36}" y="{ly + 30}" class="lbl">FRR (False Reject)</text>')

    lines.append(f'<text x="{left + pw / 2:.1f}" y="{h - 16}" text-anchor="middle" class="axis">Cosine Similarity Threshold</text>')
    lines.append(
        f'<text x="20" y="{top + ph / 2:.1f}" text-anchor="middle" class="axis" '
        f'transform="rotate(-90 20 {top + ph / 2:.1f})">Error Rate</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def render_latency_svg(latency_profile: Mapping[str, Any]) -> str:
    w, h = 720, 440
    left, right, top, bottom = 72, 36, 70, 74
    pw, ph = w - left - right, h - top - bottom

    hw = latency_profile.get("hardware", {})
    stages = latency_profile.get("stages", {})
    order = ["detection", "alignment", "embedding", "matching", "delivery", "end_to_end"]
    present = [(name, stages[name]) for name in order if name in stages]

    max_val = max(
        [float(s.get("p95_ms") or 0.0) for _, s in present] + [float(s.get("p50_ms") or 0.0) for _, s in present] + [1.0]
    )
    y_max = max_val * 1.2

    bench_label = (
        "synthetic pipeline benchmark"
        if latency_profile.get("protocol_only", True)
        else "real YOLOv11-face + ArcFace benchmark"
    )
    lines = _svg_header(
        w, h,
        "Pipeline Latency Profile (p50 & p95 ms)",
        f"runtime={hw.get('runtime', 'cpu')} | runs={latency_profile.get('runs', 0)} | "
        f"python={hw.get('python_version', '')} | {bench_label}",
    )

    for i in range(5):
        frac = i / 4.0
        val = frac * y_max
        gy = top + (1.0 - frac) * ph
        lines.append(f'<line x1="{left}" y1="{gy:.1f}" x2="{left + pw}" y2="{gy:.1f}" stroke="{_GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{left - 10}" y="{gy + 4:.1f}" text-anchor="end" class="lbl">{val:.2f}</text>')

    lines.append(f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="{_AXIS}" stroke-width="1.2"/>')

    if present:
        group_w = pw / len(present)
        bar_w = min(28.0, group_w * 0.32)
        for idx, (name, st) in enumerate(present):
            cx = left + (idx + 0.5) * group_w
            p50 = float(st.get("p50_ms") or 0.0)
            p95 = float(st.get("p95_ms") or 0.0)

            h50 = (p50 / y_max) * ph
            h95 = (p95 / y_max) * ph
            x50 = cx - bar_w - 2
            x95 = cx + 2
            lines.append(f'<rect x="{x50:.1f}" y="{top + ph - h50:.1f}" width="{bar_w:.1f}" height="{h50:.1f}" fill="{_BLUE}" rx="2"/>')
            lines.append(f'<rect x="{x95:.1f}" y="{top + ph - h95:.1f}" width="{bar_w:.1f}" height="{h95:.1f}" fill="{_AMBER}" rx="2"/>')
            lines.append(f'<text x="{x50 + bar_w / 2:.1f}" y="{top + ph - h50 - 4:.1f}" text-anchor="middle" class="lbl">{p50:.2f}</text>')
            lines.append(f'<text x="{x95 + bar_w / 2:.1f}" y="{top + ph - h95 - 4:.1f}" text-anchor="middle" class="lbl">{p95:.2f}</text>')
            lines.append(f'<text x="{cx:.1f}" y="{top + ph + 18}" text-anchor="middle" class="lbl">{escape(name)}</text>')

    # Legend (top-left, clear of the tall right-most end_to_end bar)
    lx, ly = left + 12, top + 10
    lines.append(f'<rect x="{lx}" y="{ly}" width="125" height="36" rx="4" fill="#ffffff" stroke="{_GRID}"/>')
    lines.append(f'<rect x="{lx + 10}" y="{ly + 7}" width="12" height="10" fill="{_BLUE}"/>')
    lines.append(f'<text x="{lx + 28}" y="{ly + 16}" class="lbl">p50 (median)</text>')
    lines.append(f'<rect x="{lx + 10}" y="{ly + 21}" width="12" height="10" fill="{_AMBER}"/>')
    lines.append(f'<text x="{lx + 28}" y="{ly + 30}" class="lbl">p95</text>')

    lines.append(
        f'<text x="20" y="{top + ph / 2:.1f}" text-anchor="middle" class="axis" '
        f'transform="rotate(-90 20 {top + ph / 2:.1f})">Latency (ms)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def render_open_set_svg(report: IdentificationReport) -> str:
    w, h = 720, 440
    left, right, top, bottom = 195, 50, 70, 54
    pw, ph = w - left - right, h - top - bottom

    tag = "PROTOCOL-ONLY (SYNTHETIC)" if report.protocol_only else "FROZEN EVALUATION"
    lines = _svg_header(
        w, h,
        f"Open-Set 1:N Identification & Condition Breakdown ({report.split})",
        f"{tag} | known={report.known_probes}, unknown={report.unknown_probes}, total={report.total_probes}",
    )

    rows: list[tuple[str, float, str]] = [
        ("Identification Accuracy", float(report.identification_accuracy or 0.0), _GREEN),
        ("Unknown Detection Rate", float(report.unknown_detection_rate or 0.0), _BLUE),
        ("Wrong-User Accept Rate", float(report.wrong_user_accept_rate or 0.0), _RED),
        ("Unknown False-Accept Rate", float(report.unknown_false_accept_rate or 0.0), _RED),
        ("Ambiguity Rate (Uncertain)", float(report.ambiguity_rate or 0.0), _AMBER),
    ]
    for cond, stats in sorted(report.by_condition.items()):
        acc = stats.get("identification_accuracy")
        if acc is not None:
            rows.append((f"Condition: {cond} (n={stats['known']})", float(acc), _PURPLE))

    for i in range(6):
        val = i / 5.0
        gx = left + val * pw
        lines.append(f'<line x1="{gx:.1f}" y1="{top}" x2="{gx:.1f}" y2="{top + ph}" stroke="{_GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{gx:.1f}" y="{top + ph + 18}" text-anchor="middle" class="lbl">{int(val * 100)}%</text>')

    lines.append(f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="{_AXIS}" stroke-width="1.2"/>')

    row_h = ph / max(1, len(rows))
    bar_h = min(22.0, row_h * 0.6)
    for idx, (label, val, color) in enumerate(rows):
        cy = top + (idx + 0.5) * row_h
        bw = max(0.0, min(1.0, val)) * pw
        lines.append(f'<text x="{left - 10}" y="{cy + 4:.1f}" text-anchor="end" class="lbl">{escape(label)}</text>')
        lines.append(f'<rect x="{left}" y="{cy - bar_h / 2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" fill="{color}" rx="2"/>')
        lines.append(f'<text x="{left + bw + 6:.1f}" y="{cy + 4:.1f}" class="lbl">{val * 100:.1f}%</text>')

    lines.append(f'<text x="{left + pw / 2:.1f}" y="{h - 14}" text-anchor="middle" class="axis">Rate (%)</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def write_evaluation_charts(
    output_dir: str | Path,
    *,
    trials: Sequence[PairwiseTrial],
    operating_point: PairwiseMetrics,
    identification: IdentificationReport,
    latency_profile: Mapping[str, Any],
    accept_threshold: float,
    reject_threshold: float,
) -> list[str]:
    """Write all 4 sanitized SVG charts to `output_dir` and return their filenames."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    roc_curve = compute_roc_curve(trials)
    threshold_curve = compute_threshold_curve(trials)

    files = {
        "roc_curve.svg": render_roc_svg(
            roc_curve,
            operating_point=operating_point,
            split=identification.split,
            model_version=identification.model_version,
            protocol_only=identification.protocol_only,
        ),
        "far_frr_vs_threshold.svg": render_far_frr_svg(
            threshold_curve,
            accept_threshold=accept_threshold,
            reject_threshold=reject_threshold,
            split=identification.split,
            model_version=identification.model_version,
            protocol_only=identification.protocol_only,
        ),
        "stage_latency.svg": render_latency_svg(latency_profile),
        "open_set_breakdown.svg": render_open_set_svg(identification),
    }
    for name, content in files.items():
        (out / name).write_text(content, encoding="utf-8")
    return sorted(files.keys())
