"""Dependency-free SVG chart of champion vs retrained candidate (logged to DagsHub MLflow).

The serving image has no matplotlib, so the retrain job renders this small dumbbell chart
itself and logs it as ``comparison/champion_vs_candidate.svg`` on the candidate's MLflow
run, where the DagsHub / MLflow artifact viewer displays it inline.
"""

from __future__ import annotations

from html import escape
from typing import Any, Optional

CHAMPION_COLOR = "#257de0"  # validated categorical slot 1
CANDIDATE_COLOR = "#f47230"  # validated categorical slot 2
GOOD_TEXT = "#006c10"
BAD_TEXT = "#b91c1c"
INK = "#09090b"
MUTED = "#52525b"
GRID = "#e7e7e7"

ROWS = [
    ("class0_recall", "Struggling-student recall", True),
    ("f1_score", "F1 score", True),
    ("roc_auc", "ROC-AUC", True),
    ("pr_auc", "PR-AUC", True),
    ("mcc", "MCC", True),
    ("brier_score", "Brier score (lower = better)", False),
]


def _fmt(key: str, v: float) -> str:
    return f"{v:.3f}" if key == "brier_score" else f"{v * 100:.1f}%"


def _panel(block: dict[str, Any], title: str, y0: int, width: int) -> tuple[list[str], int]:
    champ, cand = block.get("champion") or {}, block.get("candidate") or {}
    n = cand.get("n") or champ.get("n")
    parts = [
        f'<text x="0" y="{y0}" font-size="14" font-weight="700" fill="{INK}">'
        f"{escape(title)}{f' ({n} rows)' if n else ''}</text>"
    ]
    label_w, right = 210, 110
    x0, x1 = label_w, width - right
    y = y0 + 30
    for key, label, hib in ROWS:
        a, b = champ.get(key), cand.get(key)
        parts.append(f'<text x="0" y="{y + 4}" font-size="12" fill="{INK}">{escape(label)}</text>')
        if a is None or b is None:
            parts.append(f'<text x="{x0}" y="{y + 4}" font-size="11" fill="{MUTED}">n/a</text>')
            y += 34
            continue
        lo, hi = min(a, b), max(a, b)
        span = max(hi - lo, 0.01)
        lo, hi = max(0.0, lo - span * 1.2), min(1.0, hi + span * 1.2)
        if hi <= lo:
            hi = lo + 0.01

        def sx(v: float, lo: float = lo, hi: float = hi) -> float:
            return x0 + (v - lo) / (hi - lo) * (x1 - x0)

        parts += [
            f'<line x1="{x0}" x2="{x1}" y1="{y}" y2="{y}" stroke="{GRID}"/>',
            f'<text x="{x0}" y="{y + 16}" font-size="10" fill="{MUTED}">{_fmt(key, lo)}</text>',
            f'<text x="{x1}" y="{y + 16}" font-size="10" fill="{MUTED}" '
            f'text-anchor="end">{_fmt(key, hi)}</text>',
            f'<line x1="{sx(a):.1f}" x2="{sx(b):.1f}" y1="{y}" y2="{y}" stroke="#c2c2c2" '
            'stroke-width="3" stroke-linecap="round"/>',
            f'<circle cx="{sx(a):.1f}" cy="{y}" r="6" fill="{CHAMPION_COLOR}" '
            'stroke="#fff" stroke-width="2"/>',
            f'<circle cx="{sx(b):.1f}" cy="{y}" r="6" fill="{CANDIDATE_COLOR}" '
            'stroke="#fff" stroke-width="2"/>',
        ]
        delta = b - a
        better = None if abs(delta) < 1e-9 else ((delta > 0) if hib else (delta < 0))
        color = INK if better is None else (GOOD_TEXT if better else BAD_TEXT)
        arrow = "=" if better is None else ("▲" if better else "▼")
        sign = "+" if delta >= 0 else "−"
        parts.append(
            f'<text x="{width}" y="{y + 4}" font-size="12" font-weight="700" fill="{color}" '
            f'text-anchor="end">{arrow} {sign}{_fmt(key, abs(delta))}</text>'
        )
        y += 34
    return parts, y


def render_comparison_svg(comparison: dict[str, Any], width: int = 760) -> Optional[str]:
    """Return a standalone SVG document, or ``None`` if there is nothing to plot."""
    if not comparison or not (comparison.get("held_out") or comparison.get("live_holdout")):
        return None
    champ_v = str(comparison.get("champion_version", "champion"))
    cand_v = str(comparison.get("candidate_version", "candidate"))
    parts = [
        f'<text x="0" y="22" font-size="16" font-weight="700" fill="{INK}">'
        "Champion vs retrained candidate</text>",
        f'<circle cx="6" cy="44" r="6" fill="{CHAMPION_COLOR}"/>'
        f'<text x="18" y="48" font-size="12" fill="{INK}">Champion: {escape(champ_v)}</text>',
        f'<circle cx="6" cy="64" r="6" fill="{CANDIDATE_COLOR}"/>'
        f'<text x="18" y="68" font-size="12" fill="{INK}">Candidate: {escape(cand_v)}</text>',
    ]
    y = 100
    for key, title in (
        ("live_holdout", "New students: unseen 30% of the live window"),
        ("held_out", "Original held-out test set"),
    ):
        if comparison.get(key):
            panel, y = _panel(comparison[key], title, y, width)
            parts += panel
            y += 24
    if comparison.get("training_data") == "synthetic":
        parts.append(
            f'<text x="0" y="{y}" font-size="12" font-weight="700" fill="{BAD_TEXT}">'
            "Warning: trained and tested on synthetic fallback data (real partitions missing)."
            "</text>"
        )
        y += 20
    height = y + 10
    body = "\n  ".join(parts)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width + 20}" height="{height}" '
        f'viewBox="-10 0 {width + 20} {height}" font-family="Inter, Segoe UI, sans-serif">\n'
        f'  <rect x="-10" y="0" width="{width + 20}" height="{height}" fill="#ffffff"/>\n'
        f"  {body}\n</svg>\n"
    )
