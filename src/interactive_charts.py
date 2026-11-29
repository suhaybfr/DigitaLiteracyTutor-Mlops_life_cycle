"""Interactive, Evidently-style dark dashboards (Plotly) for MLflow / DagsHub artifacts.

Figures are plain Plotly JSON dicts and the page embeds the vendored ``plotly.min.js``
(``src/assets``, MIT), so neither the serving image nor CI needs the ``plotly`` Python
package and the HTML is fully self-contained (MLflow previews it in a sandboxed iframe).

Pages
-----
* ``drift_page(summary)``           live drift check: KPI tiles, Evidently-like feature table,
                                     expandable rows with DATA DRIFT (mean ± std over time) and
                                     DATA DISTRIBUTION (abs / perc) charts, model performance.
* ``model_comparison_page(...)``    any set of models scored on the same labelled data(sets):
                                     KPI cards, metric bars, ROC, precision-recall for struggling
                                     students, calibration, confusion matrices, score separation,
                                     optional feature importance. Used for RF vs SVM vs LogReg and
                                     for champion vs retrained candidate.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from html import escape
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

ASSET = Path(__file__).resolve().parent / "assets" / "plotly.min.js"

BG = "#111111"
PANEL = "#1b1b1b"
GRID = "#2b2b2b"
AXIS = "#3a3a3a"
TEXT = "#d9d9d9"
MUTED = "#9a9a9a"
CURRENT = "#ed0400"     # Evidently's "current" red
REFERENCE = "#4d4d4d"   # Evidently's "reference" grey
REF_BAND = "#2e7d32"
OK, WARN = "#4caf50", "#ff9800"
FONT = "Inter, Segoe UI, Helvetica, Arial, sans-serif"
MODEL_COLORS = ["#ed0400", "#3d8bfd", "#2ecc71", "#ffb300", "#b388ff"]


@lru_cache(maxsize=1)
def _plotly_js() -> str:
    return ASSET.read_text(encoding="utf-8")


def plotly_available() -> bool:
    return ASSET.exists()


# --------------------------------------------------------------------------- layout helpers
def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _axis(**kw: Any) -> dict:
    return _merge({"gridcolor": GRID, "zerolinecolor": GRID, "linecolor": AXIS,
                   "tickfont": {"color": MUTED}, "title": {"font": {"color": TEXT}}}, kw)


def _layout(**kw: Any) -> dict:
    base = {
        "paper_bgcolor": BG, "plot_bgcolor": BG,
        "font": {"family": FONT, "color": TEXT, "size": 12},
        "margin": {"l": 64, "r": 24, "t": 30, "b": 56},
        "xaxis": _axis(), "yaxis": _axis(),
        "legend": {"bgcolor": "rgba(0,0,0,0)", "font": {"color": TEXT}},
        "hoverlabel": {"bgcolor": "#262626", "font": {"color": TEXT}, "bordercolor": AXIS},
        "height": 380,
    }
    return _merge(base, kw)


def _fig(data: list, **layout: Any) -> dict:
    return {"data": data, "layout": _layout(**layout)}


def _thin(x: np.ndarray, y: np.ndarray, n: int = 300) -> tuple[list, list]:
    if len(x) <= n:
        return [round(float(v), 5) for v in x], [round(float(v), 5) for v in y]
    idx = np.unique(np.linspace(0, len(x) - 1, n).astype(int))
    return [round(float(v), 5) for v in x[idx]], [round(float(v), 5) for v in y[idx]]


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _pct(v: Optional[float], digits: int = 0) -> str:
    return "–" if v is None else f"{float(v) * 100:.{digits}f}%"


# --------------------------------------------------------------------------- page shell
CSS = f"""
*{{box-sizing:border-box}}body{{margin:0;background:{BG};color:{TEXT};font-family:{FONT};
font-size:14px}}.wrap{{max-width:1240px;margin:0 auto;padding:26px 26px 70px}}
h1{{font-size:22px;margin:0 0 4px;font-weight:650}}h2{{font-size:13px;margin:34px 0 12px;
letter-spacing:.09em;text-transform:uppercase;color:{TEXT};font-weight:700}}
.sub{{color:{MUTED};font-size:13px}}.tiles{{display:grid;grid-template-columns:repeat(auto-fit,
minmax(170px,1fr));gap:12px;margin-top:20px}}.tile{{background:{PANEL};border-radius:6px;
padding:16px 18px;border:1px solid {GRID}}}.tile .k{{color:{MUTED};font-size:11px;
text-transform:uppercase;letter-spacing:.07em}}.tile .v{{font-size:30px;font-weight:600;
margin-top:6px}}.tile .h{{color:{MUTED};font-size:12px;margin-top:4px}}
.card{{background:{PANEL};border:1px solid {GRID};border-radius:6px;padding:14px 16px;
margin-top:12px}}.card p{{color:{MUTED};margin:2px 0 8px;font-size:13px}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
.note{{margin-top:14px;padding:12px 16px;border-radius:6px;background:{PANEL};
border-left:4px solid var(--c)}}.note b{{color:var(--c)}}
.tbl{{background:{PANEL};border:1px solid {GRID};border-radius:6px;overflow:hidden}}
.hd,.rw{{display:grid;grid-template-columns:34px 1.5fr .5fr 140px 140px .95fr 1.2fr .75fr .7fr;
gap:10px;align-items:center;padding:12px 16px}}.hd{{color:{TEXT};font-size:12px;
font-weight:600;border-bottom:1px solid {GRID}}}.row{{border-bottom:1px solid {GRID}}}
.row:last-child{{border-bottom:0}}.rw{{cursor:pointer}}.rw:hover{{background:#222}}
.chev{{color:{MUTED};transition:transform .15s;font-size:18px}}.row.open .chev{{transform:
rotate(90deg)}}.feat b{{display:block;font-weight:600}}.feat span{{color:{MUTED};font-size:12px;
font-family:ui-monospace,Menlo,monospace}}.det{{display:none;padding:4px 18px 20px 60px}}
.row.open .det{{display:block}}.det p{{color:{MUTED};margin:6px 0 12px}}
.tabs{{display:flex;gap:4px;border-bottom:1px solid {GRID};margin-bottom:6px}}
.tab{{padding:10px 16px;font-size:12px;font-weight:700;letter-spacing:.08em;color:{MUTED};
cursor:pointer;border-bottom:2px solid transparent;text-transform:uppercase}}
.tab.on{{color:{TEXT};border-color:{CURRENT}}}.pane{{display:none}}.pane.on{{display:block}}
.ok{{color:#9be59f}}.bad{{color:#ff8a80}}.num{{font-variant-numeric:tabular-nums}}
.foot{{color:{MUTED};font-size:12px;margin-top:30px;line-height:1.5}}
"""

JS = """
const FIGS = JSON.parse(document.getElementById('figs').textContent);
const drawn = {};
function draw(id){ if(drawn[id]||!FIGS[id]) return; const el=document.getElementById(id);
  if(!el||el.offsetParent===null) return;
  Plotly.newPlot(el, FIGS[id].data, FIGS[id].layout, {displaylogo:false,responsive:true});
  drawn[id]=true; }
function drawVisible(root){ (root||document).querySelectorAll('.plot').forEach(e=>draw(e.id)); }
document.querySelectorAll('.rw').forEach(r=>r.addEventListener('click',()=>{
  r.parentElement.classList.toggle('open'); drawVisible(r.parentElement); }));
document.querySelectorAll('.tab').forEach(t=>t.addEventListener('click',()=>{
  const box=t.closest('.tabbox'); box.querySelectorAll('.tab').forEach(x=>x.classList.remove('on'));
  box.querySelectorAll(':scope > .pane').forEach(x=>x.classList.remove('on'));
  t.classList.add('on');
  box.querySelector(':scope > .pane[data-p="'+t.dataset.p+'"]').classList.add('on');
  drawVisible(box); }));
window.addEventListener('load',()=>drawVisible());
"""


def _page(title: str, subtitle: str, body: str, figs: dict[str, dict]) -> str:
    payload = json.dumps(figs, separators=(",", ":")).replace("</", "<\\/")
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>{escape(title)}</title><style>{CSS}</style>"
        f"<script>{_plotly_js()}</script></head><body><div class='wrap'>"
        f"<h1>{escape(title)}</h1><div class='sub'>{subtitle}</div>{body}</div>"
        f"<script type='application/json' id='figs'>{payload}</script><script>{JS}</script>"
        "</body></html>"
    )


def _plot(fid: str, height: int = 380) -> str:
    return f"<div class='plot' id='{fid}' style='height:{height}px'></div>"


def _tabs(prefix: str, panes: list[tuple[str, str]]) -> str:
    heads = "".join(
        f"<div class='tab{' on' if i == 0 else ''}' data-p='{prefix}{i}'>{escape(name)}</div>"
        for i, (name, _) in enumerate(panes)
    )
    bodies = "".join(
        f"<div class='pane{' on' if i == 0 else ''}' data-p='{prefix}{i}'>{html}</div>"
        for i, (_, html) in enumerate(panes)
    )
    return f"<div class='tabbox'><div class='tabs'>{heads}</div>{bodies}</div>"


def _tiles(items: Sequence[tuple[str, str, str]]) -> str:
    return "<div class='tiles'>" + "".join(
        f"<div class='tile'><div class='k'>{k}</div><div class='v'>{v}</div>"
        f"<div class='h'>{h}</div></div>" for k, v, h in items
    ) + "</div>"


def _spark(values: list[float], colour: str, w: int = 130, h: int = 42) -> str:
    if not values:
        return ""
    top = max(values) or 1.0
    bw = w / len(values)
    bars = "".join(
        f"<rect x='{i * bw + 0.6:.1f}' y='{h - (v / top) * (h - 3):.1f}' "
        f"width='{max(bw - 1.4, 1):.1f}' height='{(v / top) * (h - 3):.1f}' fill='{colour}'/>"
        for i, v in enumerate(values)
    )
    ticks = "".join(f"<line x1='0' x2='3' y1='{y}' y2='{y}' stroke='{AXIS}'/>"
                    for y in range(2, h, 4))
    return (f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}'>{ticks}"
            f"<line x1='0' y1='{h - 0.5}' x2='{w}' y2='{h - 0.5}' stroke='{AXIS}'/>{bars}</svg>")


# --------------------------------------------------------------------------- drift figures
def distribution_figure(detail: dict[str, Any]) -> Optional[dict]:
    """Grouped bars, current (red) vs reference (grey), with abs / perc buttons."""
    hist = detail.get("histogram") or {}
    labels, ref, cur = hist.get("labels") or [], hist.get("reference") or [], hist.get("live") or []
    if not labels or len(ref) != len(labels) or len(cur) != len(labels):
        return None
    n_ref, n_cur = int(detail.get("n_reference", 0)), int(detail.get("n_live", 0))
    cur_abs = [round(v * n_cur, 1) for v in cur]
    ref_abs = [round(v * n_ref, 1) for v in ref]
    data = [
        {"type": "bar", "name": "current", "x": labels, "y": cur_abs, "marker": {"color": CURRENT},
         "hovertemplate": "bin %{x}<br>current: %{y}<extra></extra>"},
        {"type": "bar", "name": "reference", "x": labels, "y": ref_abs,
         "marker": {"color": REFERENCE},
         "hovertemplate": "bin %{x}<br>reference: %{y}<extra></extra>"},
    ]
    buttons = [
        {"label": "abs", "method": "update",
         "args": [{"y": [cur_abs, ref_abs]}, {"yaxis.title.text": "Count"}]},
        {"label": "perc", "method": "update",
         "args": [{"y": [[v * 100 for v in cur], [v * 100 for v in ref]]},
                  {"yaxis.title.text": "Percent of rows"}]},
    ]
    return _fig(
        data, barmode="group", bargap=0.25, bargroupgap=0.05,
        yaxis=_axis(title={"text": "Count"}), xaxis=_axis(type="category"),
        legend={"x": 1.02, "y": 1},
        margin={"r": 130},
        updatemenus=[{"type": "buttons", "direction": "right", "x": 1.0, "xanchor": "right",
                      "y": 1.16, "showactive": True, "buttons": buttons,
                      "bgcolor": "#4a5a78", "bordercolor": "#4a5a78",
                      "font": {"color": "#ffffff"}}],
    )


def drift_over_time_figure(feature: str, detail: dict[str, Any]) -> Optional[dict]:
    """Reference mean ± 1 std band (green) vs current binned mean ± std (red)."""
    tr = detail.get("trend") or {}
    means, stds = tr.get("cur_mean") or [], tr.get("cur_std") or []
    if len(means) < 2 or len(stds) != len(means):
        return None
    rm, rs = float(tr.get("ref_mean", 0.0)), float(tr.get("ref_std", 0.0))
    x = list(range(len(means)))
    up = [m + s for m, s in zip(means, stds)]
    lo = [m - s for m, s in zip(means, stds)]
    data = [
        {"x": x + x[::-1], "y": up + lo[::-1], "fill": "toself", "type": "scatter",
         "mode": "lines", "fillcolor": _rgba(CURRENT, 0.22), "line": {"width": 0},
         "hoverinfo": "skip",
         "name": "current (+/- 1std)"},
        {"x": [x[0], x[-1], x[-1], x[0]], "y": [rm + rs, rm + rs, rm - rs, rm - rs],
         "fill": "toself", "type": "scatter", "mode": "lines",
         "fillcolor": _rgba(REF_BAND, 0.35),
         "line": {"width": 0}, "hoverinfo": "skip", "name": "reference (+/- 1std)"},
        {"x": [x[0], x[-1]], "y": [rm, rm], "type": "scatter", "mode": "lines",
         "line": {"color": "#43a047", "width": 2}, "name": "reference (mean)",
         "hovertemplate": "reference mean %{y:.3f}<extra></extra>"},
        {"x": x, "y": means, "type": "scatter", "mode": "lines", "name": "current (mean)",
         "line": {"color": CURRENT, "width": 2.2},
         "hovertemplate": "bin %{x}<br>current mean %{y:.3f}<extra></extra>"},
    ]
    return _fig(data, xaxis=_axis(title={"text": "Index binned (oldest → newest live rows)"}),
                yaxis=_axis(title={"text": f"{feature} (mean +/- std)"}),
                legend={"x": 1.02, "y": 1}, margin={"r": 190})


def _verdict(summary: dict[str, Any]) -> tuple[str, str, str]:
    md = summary.get("model_drift") or {}
    if md.get("model_drift_detected"):
        return "Performance drift", CURRENT, "accuracy fell on labelled live rows"
    if summary.get("dataset_drifted"):
        return "Input drift", WARN, "features the model relies on shifted"
    if (summary.get("prediction_drift") or {}).get("drifted"):
        return "Watch", WARN, "predictions shifted, inputs and accuracy within limits"
    return "Stable", OK, "no shift large enough to matter"


def _performance_figure(md: dict[str, Any]) -> Optional[dict]:
    per = md.get("per_class") or {}
    classes = (("struggling", "Struggling caught"), ("on_track", "On-track recognised"))
    rows = [(lbl, per.get(k) or {}) for k, lbl in classes]
    rows = [(lbl, c) for lbl, c in rows if c.get("evaluated")]
    if not rows:
        return None
    names = [lbl for lbl, _ in rows]
    ref = [float(c.get("recall_reference") or 0) * 100 for _, c in rows]
    cur = [float(c.get("recall_current") or 0) * 100 for _, c in rows]
    return _fig(
        [{"type": "bar", "name": "reference", "x": names, "y": ref,
          "marker": {"color": REFERENCE}, "text": [f"{v:.0f}%" for v in ref],
          "textposition": "outside"},
         {"type": "bar", "name": "current", "x": names, "y": cur, "marker": {"color": CURRENT},
          "text": [f"{v:.0f}%" for v in cur], "textposition": "outside"}],
        barmode="group", yaxis=_axis(range=[0, 110], title={"text": "Recall (%)"}), height=340,
    )


def drift_page(summary: dict[str, Any]) -> Optional[str]:
    """Interactive drift report for one stored drift summary."""
    details: dict[str, dict] = summary.get("feature_details") or {}
    if not details or not plotly_available():
        return None
    figs: dict[str, dict] = {}
    label, colour, why = _verdict(summary)
    ordered = sorted(
        details.items(),
        key=lambda kv: (not kv[1].get("drifted"), -float(kv[1].get("ks_stat", 0.0))),
    )
    n_drift = sum(1 for _, d in ordered if d.get("drifted"))
    alarm = float(summary.get("alarm_threshold") or 0.3)
    pdft = summary.get("prediction_drift") or {}
    tiles = _tiles([
        ("Verdict", f"<span style='color:{colour};font-size:21px'>{label}</span>", why),
        ("Model-weighted drift", _pct(summary.get("weighted_drift_share")),
         f"alarm at {alarm * 100:.0f}% of model importance"),
        ("Drifted columns", f"{n_drift} / {len(details)}",
         f"share {_pct(summary.get('drift_share'))}"),
        ("Current rows", f"{int(summary.get('n_current', 0)):,}",
         f"reference {int(summary.get('n_reference', 0)):,}"),
        ("Flagged for help", _pct(pdft.get("intervention_rate_current")),
         f"reference {_pct(pdft.get('intervention_rate_reference'))}" if pdft else "–"),
    ])
    rows = []
    for i, (feat, d) in enumerate(ordered):
        hist = d.get("histogram") or {}
        pval = float(d.get("p_value", 1.0))
        test = "Kolmogorov–Smirnov" if d.get("test", "ks") == "ks" else "Chi-square (0/1)"
        dist, trend = distribution_figure(d), drift_over_time_figure(feat, d)
        panes = []
        if trend:
            figs[f"t{i}"] = trend
            panes.append(("Data drift", _plot(f"t{i}")))
        if dist:
            figs[f"d{i}"] = dist
            panes.append(("Data distribution", _plot(f"d{i}")))
        detected = ("<span class='bad'>Detected</span>" if d.get("drifted")
                    else "<span class='ok'>Not Detected</span>")
        rows.append(
            "<div class='row'><div class='rw'><span class='chev'>›</span>"
            f"<span class='feat'><b>{escape(str(d.get('name') or feat))}</b>"
            f"<span>{escape(feat)}</span></span>"
            f"<span>{'cat' if hist.get('binary') else 'num'}</span>"
            f"<span>{_spark(hist.get('reference') or [], CURRENT)}</span>"
            f"<span>{_spark(hist.get('live') or [], CURRENT)}</span>"
            f"<span>{detected}</span><span>{test}</span>"
            f"<span class='num'>{float(d.get('ks_stat', 0.0)):.6f}</span>"
            f"<span class='num'>{float(d.get('weight', 0.0)) * 100:.0f}%</span></div>"
            f"<div class='det'><p>{escape(str(d.get('explanation') or ''))} p-value "
            f"{'&lt; 0.001' if pval < 0.001 else f'{pval:.3f}'}.</p>"
            f"{_tabs(f'f{i}_', panes) if panes else ''}</div></div>"
        )
    perf = ""
    md = summary.get("model_drift") or {}
    pf = _performance_figure(md)
    if pf:
        figs["perf"] = pf
        bal0, bal1 = md.get("balanced_accuracy_reference"), md.get("balanced_accuracy_current")
        perf = ("<h2>Model performance on labelled live rows</h2><div class='card'>"
                f"<p>Recall per class, reference vs current. Balanced accuracy {_pct(bal0)} → "
                f"{_pct(bal1)}.</p>{_plot('perf', 340)}</div>")
    low = (" <b style='color:#ff9800'>Fewer than 30 rows: treat as indicative.</b>"
           if summary.get("low_sample") else "")
    pop = summary.get("population")
    body = (
        tiles
        + f"<div class='note' style='--c:{colour}'><b>{label}.</b> {why}.{low}</div>"
        + "<h2>Data drift · click a column</h2><div class='tbl'><div class='hd'><span></span>"
        "<span>Column</span><span>Type</span><span>Reference Distribution</span>"
        "<span>Current Distribution</span><span>Data Drift</span><span>Stat Test</span>"
        "<span>Drift Score</span><span>Model weight</span></div>"
        + "".join(rows) + "</div>" + perf
        + "<p class='foot'>A column drifts only when the change is statistically real (p &lt; 0.05)"
        " and large enough to matter (effect ≥ 0.10). The dataset alarm weights columns by the "
        f"model's feature importance and fires at ≥ {alarm * 100:.0f}%.</p>"
    )
    sub = (f"{escape(str(summary.get('tag', 'check')))} · "
           f"{escape(str(summary.get('timestamp', '')))}"
           + (f" · population: {escape(str(pop))}" if pop else ""))
    return _page("Data Drift Report", sub, body, figs)


# --------------------------------------------------------------------------- model comparison
def _metrics(y: np.ndarray, pred: np.ndarray, score: np.ndarray, proba: bool) -> dict[str, float]:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        matthews_corrcoef,
        recall_score,
        roc_auc_score,
    )

    out = {
        "Accuracy": accuracy_score(y, pred), "F1": f1_score(y, pred),
        "ROC-AUC": roc_auc_score(y, score), "PR-AUC (struggling)":
            average_precision_score(1 - y, -score),
        "MCC": matthews_corrcoef(y, pred),
        "Struggling recall": recall_score(y, pred, pos_label=0),
    }
    if proba:
        out["Brier (lower better)"] = float(np.mean((score - y) ** 2))
    return {k: float(v) for k, v in out.items()}


def _comparison_figures(prefix: str, y: np.ndarray, models: list[dict]) -> tuple[dict, str]:
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve

    figs: dict[str, dict] = {}
    mets = {m["name"]: _metrics(y, m["pred"], m["score"], m["proba"]) for m in models}
    keys = [k for k in next(iter(mets.values())) if all(k in v for v in mets.values())]
    figs[f"{prefix}m"] = _fig(
        [{"type": "bar", "name": m["name"], "x": keys, "y": [mets[m["name"]][k] for k in keys],
          "marker": {"color": m["color"]}, "text": [f"{mets[m['name']][k]:.3f}" for k in keys],
          "textposition": "outside", "textfont": {"size": 10}} for m in models],
        barmode="group", yaxis=_axis(range=[0, 1.12]), height=400,
        legend={"orientation": "h", "y": 1.12},
    )
    roc, pr, cal, sep = [], [], [], []
    for m in models:
        fpr, tpr, _ = roc_curve(y, m["score"])
        xs, ys = _thin(fpr, tpr)
        roc.append({"type": "scatter", "mode": "lines", "x": xs, "y": ys,
                    "name": f"{m['name']} · AUC {auc(fpr, tpr):.3f}",
                    "line": {"color": m["color"], "width": 2.5}})
        prec, rec, _ = precision_recall_curve(1 - y, -m["score"])
        xs, ys = _thin(rec[::-1], prec[::-1])
        pr.append({"type": "scatter", "mode": "lines", "x": xs, "y": ys,
                   "name": f"{m['name']} · AP {mets[m['name']]['PR-AUC (struggling)']:.3f}",
                   "line": {"color": m["color"], "width": 2.5}})
        if m["proba"]:
            frac, mean = calibration_curve(y, m["score"], n_bins=10, strategy="quantile")
            cal.append({"type": "scatter", "mode": "lines+markers", "x": mean.tolist(),
                        "y": frac.tolist(), "name": m["name"],
                        "line": {"color": m["color"], "width": 2.5}, "marker": {"size": 7}})
        for cls, name, op in ((0, "struggling", 0.75), (1, "correct", 0.45)):
            s = m["score"][y == cls]
            sep.append({"type": "histogram", "x": [round(float(v), 4) for v in s[:8000]],
                        "name": f"{m['name']} · {name}", "opacity": op, "nbinsx": 50,
                        "histnorm": "probability", "legendgroup": m["name"],
                        "marker": {"color": m["color"] if cls == 1 else _rgba(m["color"], 0.45),
                                   "line": {"color": m["color"], "width": 1}},
                        "visible": True if m is models[0] else "legendonly"})
    diag = {"type": "scatter", "mode": "lines", "x": [0, 1], "y": [0, 1], "name": "random",
            "line": {"color": MUTED, "dash": "dash", "width": 1}, "hoverinfo": "skip"}
    figs[f"{prefix}roc"] = _fig(roc + [diag], xaxis=_axis(title={"text": "False positive rate"},
                                range=[0, 1]), yaxis=_axis(title={"text": "True positive rate"},
                                range=[0, 1.02]), legend={"x": 0.42, "y": 0.08}, height=420)
    base = float(np.mean(y == 0))
    figs[f"{prefix}pr"] = _fig(
        pr + [{"type": "scatter", "mode": "lines", "x": [0, 1], "y": [base, base],
               "name": f"no skill ({base:.0%})", "line": {"color": MUTED, "dash": "dash"}}],
        xaxis=_axis(title={"text": "Recall: share of struggling attempts caught"}, range=[0, 1]),
        yaxis=_axis(title={"text": "Precision: flagged that really struggled"}, range=[0, 1.03]),
        legend={"x": 0.02, "y": 0.62}, height=420)
    if cal:
        figs[f"{prefix}cal"] = _fig(
            cal + [dict(diag, name="perfectly calibrated")],
            xaxis=_axis(title={"text": "Predicted P(correct)"}, range=[0, 1]),
            yaxis=_axis(title={"text": "Observed share correct"}, range=[0, 1.02]),
            legend={"x": 0.02, "y": 0.98}, height=420)
    figs[f"{prefix}sep"] = _fig(sep, barmode="overlay", xaxis=_axis(title={"text": "Model score"}),
                                yaxis=_axis(title={"text": "Share of class"}), height=420)
    # confusion matrices: one heatmap per model
    labels_x, labels_y = ["pred struggling", "pred correct"], ["struggling", "correct"]
    for i, m in enumerate(models):
        cm = confusion_matrix(y, m["pred"], labels=[0, 1])
        pct = cm / cm.sum(axis=1, keepdims=True)
        text = [[f"<b>{pct[r, c]:.1%}</b><br>{cm[r, c]:,}" for c in range(2)] for r in range(2)]
        figs[f"{prefix}cm{i}"] = _fig(
            [{"type": "heatmap", "z": pct.tolist(), "x": labels_x, "y": labels_y,
              "zmin": 0, "zmax": 1, "showscale": False, "text": text,
              "texttemplate": "%{text}", "textfont": {"color": "#ffffff", "size": 14},
              "colorscale": [[0, "#1f1f1f"], [1, m["color"]]], "xgap": 3, "ygap": 3,
              "hovertemplate": "actual %{y}<br>%{x}<br>%{z:.1%}<extra></extra>"}],
            height=300, margin={"l": 90, "r": 10, "t": 36, "b": 40},
            title={"text": m["name"], "font": {"color": m["color"], "size": 14}, "x": 0.5},
            yaxis=_axis(autorange="reversed"), xaxis=_axis(side="bottom"))
    cards = "".join(
        f"<div class='tile'><div class='k' style='color:{m['color']}'>{escape(m['name'])}</div>"
        f"<div class='v'>{mets[m['name']]['F1']:.3f}</div><div class='h'>F1 · ROC-AUC "
        f"{mets[m['name']]['ROC-AUC']:.3f} · catches {mets[m['name']]['Struggling recall']:.0%}"
        " of strugglers</div></div>" for m in models)
    html = (
        f"<div class='tiles'>{cards}</div>"
        f"<div class='card'><p>Every headline metric, same rows for every model.</p>"
        f"{_plot(prefix + 'm', 400)}</div>"
        "<div class='grid2'>"
        f"<div class='card'><p>ROC: hugging the top-left = better ranking of correct vs "
        f"struggling.</p>{_plot(prefix + 'roc', 420)}</div>"
        f"<div class='card'><p>Precision-recall for struggling students (who gets tutor help)."
        f"</p>{_plot(prefix + 'pr', 420)}</div></div>"
        "<div class='card'><p>Confusion matrices (row % = recall per class).</p>"
        f"<div style='display:grid;grid-template-columns:repeat({len(models)},1fr);gap:10px'>"
        + "".join(_plot(f"{prefix}cm{i}", 300) for i in range(len(models)))
        + "</div></div><div class='grid2'>"
        + (f"<div class='card'><p>Calibration: on the dashed line = honest probabilities.</p>"
           f"{_plot(prefix + 'cal', 420)}</div>" if cal else "")
        + f"<div class='card'><p>Score separation by true class (click the legend to switch "
        f"models).</p>{_plot(prefix + 'sep', 420)}</div></div>"
    )
    return figs, html


def model_comparison_page(
    title: str,
    subtitle: str,
    datasets: list[tuple[str, np.ndarray, list[dict]]],
    importances: Optional[dict[str, float]] = None,
    note: str = "",
) -> Optional[str]:
    """``datasets``: [(tab label, y, [{name, color, score, pred, proba}])]."""
    if not plotly_available() or not datasets:
        return None
    figs: dict[str, dict] = {}
    panes = []
    for i, (label, y, models) in enumerate(datasets):
        f, html = _comparison_figures(f"s{i}", np.asarray(y, dtype=int), models)
        figs.update(f)
        panes.append((f"{label} · {len(y):,} rows", html))
    body = (f"<div class='note' style='--c:#3d8bfd'>{note}</div>" if note else "")
    body += "<h2>Head to head</h2>" + _tabs("ds", panes)
    if importances:
        items = sorted(importances.items(), key=lambda kv: kv[1])
        figs["imp"] = _fig(
            [{"type": "bar", "orientation": "h", "x": [v for _, v in items],
              "y": [k for k, _ in items], "marker": {"color": CURRENT},
              "text": [f"{v:.1%}" for _, v in items], "textposition": "outside"}],
            height=440, margin={"l": 140}, xaxis=_axis(title={"text": "Share of decisions"},
                                                       tickformat=".0%"))
        body += ("<h2>What the model relies on</h2><div class='card'><p>Feature importance. "
                 "Drift in the top features is weighted most by the drift alarm.</p>"
                 f"{_plot('imp', 440)}</div>")
    return _page(title, subtitle, body, figs)


def model_entry(name: str, model: Any, X: Any, color: str) -> dict:
    """Score one fitted model for ``model_comparison_page``."""
    proba = hasattr(model, "predict_proba")
    score = model.predict_proba(X)[:, 1] if proba else model.decision_function(X)
    return {"name": name, "color": color, "score": np.asarray(score, dtype=float),
            "pred": np.asarray(model.predict(X)), "proba": proba}


def rf_importances(model: Any, features: Sequence[str]) -> Optional[dict[str, float]]:
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    imp = getattr(est, "feature_importances_", None)
    if imp is None or len(imp) != len(features) or not math.isfinite(float(np.sum(imp))):
        return None
    return {f: float(v) for f, v in zip(features, imp)}
