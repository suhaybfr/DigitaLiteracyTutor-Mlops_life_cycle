"""Dark, report-style drift charts for MLflow / DagsHub (pure SVG + HTML, no plotting deps).

Everything is rendered from a stored drift summary (``latest_drift_summary.json`` shape), so
the serving image needs no matplotlib/plotly and old snapshots can be re-rendered.

* ``distribution_svg``  reference vs current histogram (grouped bars), counts or percent
* ``trend_svg``         current mean ± std over arrival-ordered bins vs reference mean ± std
* ``render_drift_report_html``  one self-contained page: KPI tiles, the per-feature drift
  table with mini histograms, expandable rows with both charts, and model performance.
  The page uses CSS only (no JavaScript), so it also works in MLflow's sandboxed preview.
"""

from __future__ import annotations

import math
from html import escape
from typing import Any, Optional

BG = "#111113"
PANEL = "#18181b"
GRID = "#2a2a2f"
AXIS = "#3f3f46"
TEXT = "#e4e4e7"
MUTED = "#a1a1aa"
REF = "#71717a"        # reference: neutral grey
CUR = "#ef4444"        # current: red
REF_BAND = "#4ade80"   # reference mean ± std: green
OK = "#22c55e"
WARN = "#f59e0b"
BAD = "#ef4444"
FONT = "Inter, Segoe UI, Helvetica, Arial, sans-serif"

TEST_NAMES = {"ks": "Kolmogorov–Smirnov", "chi2": "Chi-square (0/1 feature)"}


def _nice_max(v: float) -> float:
    """Round an axis maximum up to a readable value (1, 1.2, 1.5, 2, 2.5 … × 10^k)."""
    if v <= 0:
        return 1.0
    mag = 10 ** math.floor(math.log10(v))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * mag >= v:
            return m * mag
    return v


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    """Readable tick values (multiples of 1, 2, 2.5 or 5 × 10^k) covering [lo, hi]."""
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / max(n, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    first = math.ceil(lo / step) * step
    out, t = [], first
    while t <= hi + 1e-12:
        out.append(round(t, 10))
        t += step
    return out


def _fmt_num(v: float, pct: bool = False) -> str:
    if pct:
        return f"{v * 100:.0f}%"
    if abs(v) >= 1000:
        return f"{v / 1000:.1f}k".replace(".0k", "k")
    if abs(v) >= 10 or float(v).is_integer():
        return f"{v:.0f}"
    return f"{v:.2f}"


def _svg_open(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="{FONT}" role="img">',
        f"<title>{escape(title)}</title>",
        f'<rect width="{width}" height="{height}" rx="10" fill="{BG}"/>',
    ]


def _legend(x: float, y: float, items: list[tuple[str, str, str]]) -> list[str]:
    """items: (label, colour, kind) where kind is 'box' or 'line' or 'band'."""
    out = []
    for i, (label, colour, kind) in enumerate(items):
        yy = y + i * 20
        if kind == "line":
            out.append(f'<line x1="{x}" y1="{yy}" x2="{x + 16}" y2="{yy}" stroke="{colour}" '
                       'stroke-width="2.5"/>')
        elif kind == "band":
            out.append(f'<rect x="{x}" y="{yy - 6}" width="16" height="12" fill="{colour}" '
                       'fill-opacity="0.35"/>')
        else:
            out.append(f'<rect x="{x + 2}" y="{yy - 6}" width="12" height="12" rx="2" '
                       f'fill="{colour}"/>')
        out.append(f'<text x="{x + 24}" y="{yy + 4}" font-size="12" fill="{TEXT}">'
                   f"{escape(label)}</text>")
    return out


def distribution_svg(
    feature: str, detail: dict[str, Any], mode: str = "perc", width: int = 760, height: int = 340
) -> Optional[str]:
    """Grouped histogram: reference (grey) vs current (red) on identical bins."""
    hist = detail.get("histogram") or {}
    labels = hist.get("labels") or []
    ref, cur = hist.get("reference") or [], hist.get("live") or []
    if not labels or len(ref) != len(labels) or len(cur) != len(labels):
        return None
    pct = mode != "abs"
    n_ref, n_cur = int(detail.get("n_reference", 0)), int(detail.get("n_live", 0))
    ref_v = ref if pct else [r * n_ref for r in ref]
    cur_v = cur if pct else [c * n_cur for c in cur]
    top = _nice_max(max(max(ref_v), max(cur_v), 1e-9))

    left, right, top_pad, bottom = 62, 150, 44, 46
    pw, ph = width - left - right, height - top_pad - bottom
    out = _svg_open(width, height, f"{feature} distribution")
    name = detail.get("name") or feature
    out.append(f'<text x="{left}" y="26" font-size="14" font-weight="600" fill="{TEXT}">'
               f"{escape(name)} <tspan fill=\"{MUTED}\" font-weight=\"400\">· "
               f"{'share of rows' if pct else 'row count'} per bin</tspan></text>")
    for t in _ticks(0, top, 4):
        y = top_pad + ph - (t / top) * ph
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" '
                   f'stroke="{GRID}"/>')
        out.append(f'<text x="{left - 8}" y="{y + 4:.1f}" font-size="11" fill="{MUTED}" '
                   f'text-anchor="end">{_fmt_num(t, pct)}</text>')
    out.append(f'<text transform="translate(16 {top_pad + ph / 2}) rotate(-90)" font-size="12" '
               f'fill="{MUTED}" text-anchor="middle">{"Share" if pct else "Count"}</text>')
    n = len(labels)
    slot = pw / n
    bar = max(min(slot * 0.36, 26), 2)
    for i in range(n):
        x0 = left + i * slot + slot / 2
        series = ((cur_v, CUR, "current"), (ref_v, REF, "reference"))
        for j, (vals, colour, who) in enumerate(series):
            v = vals[i]
            h = (v / top) * ph
            x = x0 - bar + j * bar
            out.append(
                f'<rect x="{x:.1f}" y="{top_pad + ph - h:.1f}" width="{bar - 1:.1f}" '
                f'height="{max(h, 0):.1f}" fill="{colour}"><title>{who}: '
                f"{_fmt_num(v, pct)} (bin {escape(labels[i])})</title></rect>"
            )
        if n <= 12 or i % max(n // 8, 1) == 0:
            out.append(f'<text x="{x0:.1f}" y="{top_pad + ph + 18}" font-size="11" '
                       f'fill="{MUTED}" text-anchor="middle">{escape(labels[i])}</text>')
    out.append(f'<line x1="{left}" y1="{top_pad + ph}" x2="{left + pw}" y2="{top_pad + ph}" '
               f'stroke="{AXIS}"/>')
    out += _legend(left + pw + 22, top_pad + 10, [
        (f"current (n={n_cur})", CUR, "box"), (f"reference (n={n_ref})", REF, "box")])
    out.append("</svg>")
    return "\n".join(out)


def trend_svg(
    feature: str, detail: dict[str, Any], width: int = 760, height: int = 320
) -> Optional[str]:
    """Current mean ± std over arrival-ordered bins, against the reference mean ± 1 std band."""
    tr = detail.get("trend") or {}
    means, stds = tr.get("cur_mean") or [], tr.get("cur_std") or []
    if len(means) < 2 or len(stds) != len(means):
        return None
    rm, rs = float(tr.get("ref_mean", 0.0)), float(tr.get("ref_std", 0.0))
    lows = [m - s for m, s in zip(means, stds)] + [rm - rs]
    highs = [m + s for m, s in zip(means, stds)] + [rm + rs]
    lo, hi = min(lows), max(highs)
    pad = (hi - lo) * 0.08 or 0.5
    lo, hi = lo - pad, hi + pad

    left, right, top_pad, bottom = 62, 170, 44, 50
    pw, ph = width - left - right, height - top_pad - bottom
    n = len(means)

    def X(i: float) -> float:
        return left + (i / (n - 1)) * pw

    def Y(v: float) -> float:
        return top_pad + ph - (v - lo) / (hi - lo) * ph

    name = detail.get("name") or feature
    out = _svg_open(width, height, f"{feature} mean ± std over time")
    out.append(f'<text x="{left}" y="26" font-size="14" font-weight="600" fill="{TEXT}">'
               f"{escape(name)} <tspan fill=\"{MUTED}\" font-weight=\"400\">· mean ± std, "
               f"live rows in arrival order</tspan></text>")
    for t in _ticks(lo, hi, 6):
        y = Y(t)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" '
                   f'stroke="{GRID}"/>')
        out.append(f'<text x="{left - 8}" y="{y + 4:.1f}" font-size="11" fill="{MUTED}" '
                   f'text-anchor="end">{_fmt_num(t)}</text>')
    # reference band + mean
    out.append(f'<rect x="{left}" y="{Y(rm + rs):.1f}" width="{pw}" '
               f'height="{max(Y(rm - rs) - Y(rm + rs), 0):.1f}" fill="{REF_BAND}" '
               'fill-opacity="0.16"/>')
    out.append(f'<line x1="{left}" y1="{Y(rm):.1f}" x2="{left + pw}" y2="{Y(rm):.1f}" '
               f'stroke="{REF_BAND}" stroke-width="2"/>')
    # current std band
    upper = " ".join(f"{X(i):.1f},{Y(m + s):.1f}" for i, (m, s) in enumerate(zip(means, stds)))
    lower = " ".join(f"{X(i):.1f},{Y(m - s):.1f}"
                     for i, (m, s) in reversed(list(enumerate(zip(means, stds)))))
    out.append(f'<polygon points="{upper} {lower}" fill="{CUR}" fill-opacity="0.18"/>')
    line = " ".join(f"{X(i):.1f},{Y(m):.1f}" for i, m in enumerate(means))
    out.append(f'<polyline points="{line}" fill="none" stroke="{CUR}" stroke-width="2.2" '
               'stroke-linejoin="round"/>')
    for i in range(0, n, max(n // 6, 1)):
        out.append(f'<text x="{X(i):.1f}" y="{top_pad + ph + 18}" font-size="11" fill="{MUTED}" '
                   f'text-anchor="middle">{i}</text>')
    out.append(f'<text x="{left + pw / 2}" y="{height - 10}" font-size="12" fill="{MUTED}" '
               'text-anchor="middle">Bin of live rows (oldest → newest)</text>')
    out += _legend(left + pw + 22, top_pad + 10, [
        ("reference mean", REF_BAND, "line"), ("reference ± 1 std", REF_BAND, "band"),
        ("current mean", CUR, "line"), ("current ± 1 std", CUR, "band")])
    out.append("</svg>")
    return "\n".join(out)


def _spark(values: list[float], colour: str, w: int = 120, h: int = 38) -> str:
    if not values:
        return ""
    top = max(values) or 1.0
    n = len(values)
    bw = w / n
    bars = "".join(
        f'<rect x="{i * bw + 0.5:.1f}" y="{h - (v / top) * (h - 2):.1f}" '
        f'width="{max(bw - 1, 1):.1f}" '
        f'height="{(v / top) * (h - 2):.1f}" fill="{colour}"/>'
        for i, v in enumerate(values)
    )
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<line x1="0" y1="{h - 0.5}" x2="{w}" y2="{h - 0.5}" stroke="{AXIS}"/>{bars}</svg>')


def _pct(v: Optional[float]) -> str:
    return "–" if v is None else f"{float(v) * 100:.0f}%"


_VERDICT_HINT = {
    "Performance drift": "accuracy fell on labelled rows",
    "Input drift": "important inputs shifted",
    "Watch": "predictions shifted",
    "Stable": "everything within limits",
}


def _verdict(summary: dict[str, Any]) -> tuple[str, str, str]:
    md = summary.get("model_drift") or {}
    if md.get("model_drift_detected"):
        return ("Performance drift", BAD,
                "The model is measurably less accurate on labelled live rows.")
    if summary.get("dataset_drifted"):
        return ("Input drift", WARN,
                "Features the model relies on most have shifted beyond the alarm.")
    if (summary.get("prediction_drift") or {}).get("drifted"):
        return "Watch", WARN, "Predictions shifted, but inputs and accuracy are within limits."
    return "Stable", OK, "No feature shift large enough to matter for the model."


CSS = f"""
*{{box-sizing:border-box}}body{{margin:0;background:{BG};color:{TEXT};font-family:{FONT};
font-size:14px;line-height:1.45}}.wrap{{max-width:1180px;margin:0 auto;padding:28px 24px 60px}}
h1{{font-size:22px;margin:0 0 4px}}h2{{font-size:16px;margin:34px 0 12px;letter-spacing:.02em}}
.sub{{color:{MUTED};font-size:13px}}.tiles{{display:grid;grid-template-columns:repeat(5,1fr);
gap:12px;margin-top:20px}}.tile{{background:{PANEL};border:1px solid {GRID};border-radius:10px;
padding:14px 16px}}.tile .k{{color:{MUTED};font-size:12px;text-transform:uppercase;
letter-spacing:.05em}}.tile .v{{font-size:26px;font-weight:650;margin-top:4px}}
.tile .h{{color:{MUTED};font-size:12px;margin-top:2px}}.verdict{{margin-top:16px;padding:12px 16px;
border-radius:10px;background:{PANEL};border:1px solid {GRID};border-left:4px solid var(--c)}}
.verdict b{{color:var(--c)}}.table{{background:{PANEL};border:1px solid {GRID};border-radius:10px;
overflow:hidden}}.row,.head{{display:grid;grid-template-columns:26px 1.6fr .6fr 130px 130px
.95fr 1.25fr .7fr .7fr .6fr;align-items:center;gap:10px;padding:10px 16px}}
.head{{color:{MUTED};font-size:12px;text-transform:uppercase;letter-spacing:.04em;
border-bottom:1px solid {GRID}}}details{{border-bottom:1px solid {GRID}}}details:last-child
{{border-bottom:0}}summary{{list-style:none;cursor:pointer}}summary::-webkit-details-marker
{{display:none}}summary:hover{{background:#1f1f23}}.chev{{color:{MUTED};transition:transform .15s}}
details[open] .chev{{transform:rotate(90deg)}}.feat b{{display:block}}.feat span{{color:{MUTED};
font-size:12px;font-family:ui-monospace,Menlo,monospace}}.pill{{display:inline-block;
padding:2px 9px;border-radius:999px;font-size:12px;font-weight:600}}.pill.bad{{background:#3b1113;
color:#fca5a5}}.pill.ok{{background:#0f2a1a;color:#86efac}}.num{{font-variant-numeric:tabular-nums}}
.expand{{padding:6px 16px 22px 52px}}.expand p{{color:{MUTED};margin:6px 0 14px}}
.tabs input{{display:none}}.tabs label{{display:inline-block;padding:8px 14px;margin-right:4px;
color:{MUTED};font-size:12px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;
cursor:pointer;border-bottom:2px solid transparent}}.pane{{display:none;padding-top:14px}}
.tabs input:nth-of-type(1):checked~.labels label:nth-of-type(1),
.tabs input:nth-of-type(2):checked~.labels label:nth-of-type(2),
.tabs input:nth-of-type(3):checked~.labels label:nth-of-type(3)
{{color:{TEXT};border-color:{CUR}}}.tabs input:nth-of-type(1):checked~.p1,
.tabs input:nth-of-type(2):checked~.p2,.tabs input:nth-of-type(3):checked~.p3{{display:block}}
.pane svg{{width:100%;max-width:980px;height:auto}}
.perf{{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}}.bar{{height:10px;
border-radius:5px;background:{GRID};position:relative;margin:6px 0 2px}}.bar i{{position:absolute;
left:0;top:0;bottom:0;border-radius:5px}}.foot{{color:{MUTED};font-size:12px;margin-top:28px}}
"""


def _feature_block(idx: int, feat: str, d: dict[str, Any]) -> str:
    hist = d.get("histogram") or {}
    drifted = bool(d.get("drifted"))
    test = TEST_NAMES.get(str(d.get("test", "ks")), str(d.get("test", "ks")))
    pval = float(d.get("p_value", 1.0))
    ptxt = "&lt; 0.001" if pval < 0.001 else f"{pval:.3f}"
    pill = ('<span class="pill bad">Detected</span>' if drifted
            else '<span class="pill ok">Not detected</span>')
    head = (
        f'<summary class="row"><span class="chev">›</span>'
        f'<span class="feat"><b>{escape(str(d.get("name") or feat))}</b>'
        f"<span>{escape(feat)}</span></span>"
        f'<span>{"cat" if hist.get("binary") else "num"}</span>'
        f'<span>{_spark(hist.get("reference") or [], REF)}</span>'
        f'<span>{_spark(hist.get("live") or [], CUR)}</span>'
        f"<span>{pill}</span><span>{escape(test)}</span>"
        f'<span class="num">{float(d.get("ks_stat", 0.0)):.3f}</span>'
        f'<span class="num">{ptxt}</span>'
        f'<span class="num">{float(d.get("weight", 0.0)) * 100:.0f}%</span></summary>'
    )
    dist_p = distribution_svg(feat, d, "perc") or ""
    dist_a = distribution_svg(feat, d, "abs") or ""
    trend = trend_svg(feat, d) or '<p>Not enough live rows to draw a trend.</p>'
    explanation = escape(str(d.get("explanation") or ""))
    ref_disp = escape(str(d.get("ref_display", "")))
    cur_disp = escape(str(d.get("cur_display", "")))
    name = f"t{idx}"
    body = (
        f'<div class="expand"><p>{explanation} Reference typical value <b>{ref_disp}</b>, '
        f"live <b>{cur_disp}</b>.</p>"
        f'<div class="tabs"><input type="radio" name="{name}" id="{name}a" checked>'
        f'<input type="radio" name="{name}" id="{name}b">'
        f'<input type="radio" name="{name}" id="{name}c">'
        f'<div class="labels"><label for="{name}a">Data distribution · %</label>'
        f'<label for="{name}b">Data distribution · count</label>'
        f'<label for="{name}c">Data drift over time</label></div>'
        f'<div class="pane p1">{dist_p}</div><div class="pane p2">{dist_a}</div>'
        f'<div class="pane p3">{trend}</div></div></div>'
    )
    return f"<details>{head}{body}</details>"


def _performance_section(md: dict[str, Any]) -> str:
    per = md.get("per_class") or {}
    if not per:
        return ""
    cards = []
    for key, label in (("struggling", "Struggling students caught (recall)"),
                       ("on_track", "On-track students recognised (recall)")):
        c = per.get(key) or {}
        if not c.get("evaluated"):
            cards.append(f'<div class="tile"><div class="k">{label}</div>'
                         '<div class="h">Not enough labelled rows '
                         f'(n={c.get("n_current", 0)})</div></div>')
            continue
        r0, r1 = float(c.get("recall_reference") or 0), float(c.get("recall_current") or 0)
        colour = BAD if c.get("drifted") else OK
        cards.append(
            f'<div class="tile"><div class="k">{label}</div>'
            f'<div class="v" style="color:{colour}">{_pct(r1)}</div>'
            f'<div class="h">reference {_pct(r0)} · n={c.get("n_current", 0)}'
            f'{" · significant drop" if c.get("drifted") else ""}</div>'
            f'<div class="bar"><i style="width:{r0 * 100:.0f}%;background:{REF}"></i></div>'
            f'<div class="bar"><i style="width:{r1 * 100:.0f}%;background:{colour}"></i></div>'
            "</div>"
        )
    bal0, bal1 = md.get("balanced_accuracy_reference"), md.get("balanced_accuracy_current")
    extra = (f'<p class="sub">Balanced accuracy {_pct(bal0)} → {_pct(bal1)}. Recall per class is '
             "used so a change in the mix of strugglers vs on-track students cannot fake a "
             "drop.</p>"
             if bal0 is not None and bal1 is not None else "")
    return ('<h2>Model performance on labelled live rows</h2>'
            f'<div class="perf">{"".join(cards)}</div>{extra}')


def render_drift_report_html(summary: dict[str, Any]) -> Optional[str]:
    """Self-contained dark drift report for one drift check (CSS only, no scripts)."""
    details: dict[str, dict] = summary.get("feature_details") or {}
    if not details:
        return None
    label, colour, why = _verdict(summary)
    ordered = sorted(
        details.items(),
        key=lambda kv: (not kv[1].get("drifted"), -float(kv[1].get("ks_stat", 0.0))),
    )
    n_drift = sum(1 for _, d in details.items() if d.get("drifted"))
    alarm = float(summary.get("alarm_threshold") or 0.3)
    pd_ = summary.get("prediction_drift") or {}
    tiles = [
        ("Verdict", f'<span style="color:{colour};font-size:21px">{label}</span>',
         _VERDICT_HINT.get(label, "")),
        ("Model-weighted drift", _pct(summary.get("weighted_drift_share")),
         f"alarm at {alarm * 100:.0f}% of model importance"),
        ("Drifted features", f"{n_drift}/{len(details)}",
         f"{_pct(summary.get('drift_share'))} of features"),
        ("Rows compared", f"{int(summary.get('n_current', 0))}",
         f"vs {int(summary.get('n_reference', 0))} reference rows"),
        ("Flagged for help", _pct(pd_.get("intervention_rate_current")),
         f"reference {_pct(pd_.get('intervention_rate_reference'))}"
         if pd_ else "no prediction data"),
    ]
    tile_html = "".join(f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div>'
                        f'<div class="h">{h}</div></div>' for k, v, h in tiles)
    rows = "".join(_feature_block(i, f, d) for i, (f, d) in enumerate(ordered))
    low = (' <b style="color:#f59e0b">Small sample (&lt;30 rows): treat as indicative.</b>'
           if summary.get("low_sample") else "")
    population = summary.get("population")
    pop = f" · population: {escape(str(population))}" if population else ""
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Drift report</title>"
        f"<style>{CSS}</style></head><body><div class='wrap'>"
        f"<h1>Drift report · {escape(str(summary.get('tag', 'check')))}</h1>"
        f"<div class='sub'>{escape(str(summary.get('timestamp', '')))} · engine "
        f"{escape(str(summary.get('engine', 'scipy')))}{pop}</div>"
        f"<div class='tiles'>{tile_html}</div>"
        f"<div class='verdict' style='--c:{colour}'><b>{label}.</b> {escape(why)}{low}</div>"
        "<h2>Feature drift · click a row for its charts</h2><div class='table'>"
        "<div class='head'><span></span><span>Feature</span><span>Type</span>"
        "<span>Reference distribution</span><span>Current distribution</span>"
        "<span>Data drift</span><span>Stat test</span><span>Effect</span><span>p-value</span>"
        f"<span>Model weight</span></div>{rows}</div>"
        f"{_performance_section(summary.get('model_drift') or {})}"
        "<p class='foot'>A feature drifts only when the change is both statistically significant "
        "(p &lt; 0.05) and large enough to matter (effect ≥ 0.10). The dataset alarm uses model "
        "weight: it fires when drifted features carry ≥ "
        f"{alarm * 100:.0f}% of the model's feature importance, so a shift in a feature the model "
        "barely uses cannot raise a false alarm.</p></div></body></html>"
    )
