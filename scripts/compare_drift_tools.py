"""Benchmark drift-detection tools on this project's data and log the results to DagsHub.

Compares six detectors on identical scenarios:

* ``ours``            production engine: KS / chi-square + effect floor, model-weighted alarm
* ``ours_unweighted`` same per-feature tests, alarm when >= 30% of *features* drift
* ``evidently``       Evidently ``DataDriftPreset()`` with its defaults (dataset_drift flag)
* ``psi``             Population Stability Index >= 0.2 per feature, >= 30% of features
* ``wasserstein``     normed Wasserstein distance >= 0.1 per feature, >= 30% of features
* ``jensen_shannon``  Jensen-Shannon distance >= 0.1 per feature, >= 30% of features

Scenarios (reference = 2,000 real training rows, as in production):

* benign: same-population held-out rows; real quiz students answering normally
* shifted: quiz students struggling on purpose; simulator Struggling and Drifted cohorts
* severity sweep (share of drifted rows 0-100%) and sample-size sweep (false alarms)

Each scenario is labelled, so the live Random Forest's F1 / struggling-student recall drop
gives a ground truth for *harmful* drift. Results, charts and a verdict are logged to the
``student_performance_monitoring`` experiment as ``drift_tool_comparison`` (+ one child run
per tool, so DagsHub's Compare view works).

Evidently needs Python <= 3.12, so run it in a throwaway environment (no project changes)::

    set -a; . ./.env; set +a
    uv run --no-project --python 3.11 \\
        --with evidently --with "pandas<3" --with scikit-learn==1.9.1 --with scipy \\
        --with matplotlib --with mlflow-skinny --with joblib --with pyyaml --with requests \\
        python scripts/compare_drift_tools.py

Without Evidently installed the script still runs and marks that tool as unavailable.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial.distance import jensenshannon  # noqa: E402
from scipy.stats import wasserstein_distance  # noqa: E402

from src.features import ENGINEERED_FEATURES, TARGET_COL  # noqa: E402

FEATURES = list(ENGINEERED_FEATURES)
FEATURE_SHARE_ALARM = 0.30
TOOL_LABELS = {
    "ours": "Ours: KS/χ² + model-weighted",
    "ours_unweighted": "Ours, unweighted (30% of features)",
    "ours_pred": "Ours + prediction drift",
    "ours_pred_harmful": "Ours + prediction drift (more interventions only)",
    "evidently": "Evidently DataDriftPreset (defaults)",
    "psi": "PSI ≥ 0.2",
    "wasserstein": "Wasserstein (normed) ≥ 0.1",
    "jensen_shannon": "Jensen-Shannon ≥ 0.1",
}
# Validated categorical palette order (slots 1-6)
TOOL_COLORS = {
    "ours": "#257de0",
    "ours_unweighted": "#f47230",
    "ours_pred": "#6a4ce2",
    "ours_pred_harmful": "#ec4647",
    "evidently": "#00b894",
    "psi": "#f2a600",
    "wasserstein": "#ee7fac",
    "jensen_shannon": "#008a17",
}


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------


def _bins(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Shared histogram over reference-quantile bins (categories for discrete features)."""
    both = np.concatenate([ref, cur])
    uniq = np.unique(both)
    if len(uniq) <= n_bins:
        r = np.array([np.mean(ref == u) for u in uniq])
        c = np.array([np.mean(cur == u) for u in uniq])
        return r, c
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, bins=edges)[0] / max(len(ref), 1)
    c = np.histogram(cur, bins=edges)[0] / max(len(cur), 1)
    return r, c


def psi(ref: np.ndarray, cur: np.ndarray) -> float:
    r, c = _bins(ref, cur)
    eps = 1e-4
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def wasserstein_normed(ref: np.ndarray, cur: np.ndarray) -> float:
    scale = float(np.std(ref)) or 1.0
    return float(wasserstein_distance(ref, cur) / scale)


def js_distance(ref: np.ndarray, cur: np.ndarray) -> float:
    r, c = _bins(ref, cur)
    return float(jensenshannon(r, c, base=2))


def _share_alarm(ref_df: pd.DataFrame, cur_df: pd.DataFrame, fn: Callable, thr: float) -> bool:
    drifted = sum(
        fn(ref_df[f].to_numpy(float), cur_df[f].to_numpy(float)) >= thr for f in FEATURES
    )
    return drifted / len(FEATURES) >= FEATURE_SHARE_ALARM


def make_detectors(
    weights: dict[str, float], model: Any = None
) -> dict[str, Optional[Callable]]:
    from src.drift_explain import model_scores, prediction_drift_test
    from src.monitoring import _load_evidently_components, _scipy_drift_report

    score_cache: dict[int, np.ndarray] = {}

    def _pred_drift(ref_df, cur_df):
        key = id(ref_df)
        if key not in score_cache:
            score_cache[key] = model_scores(model, ref_df, FEATURES)
        return prediction_drift_test(score_cache[key], model_scores(model, cur_df, FEATURES))

    def ours(ref_df, cur_df):
        rep, _ = _scipy_drift_report(ref_df, cur_df, FEATURES, weights)
        return bool(rep["metrics"][0]["result"]["dataset_drift"])

    def ours_unweighted(ref_df, cur_df):
        rep, _ = _scipy_drift_report(ref_df, cur_df, FEATURES, weights)
        return rep["metrics"][0]["result"]["share_of_drifted_columns"] >= FEATURE_SHARE_ALARM

    def ours_pred(ref_df, cur_df):
        return ours(ref_df, cur_df) or _pred_drift(ref_df, cur_df)["drifted"]

    def ours_pred_harmful(ref_df, cur_df):
        pd_res = _pred_drift(ref_df, cur_df)
        return ours(ref_df, cur_df) or (
            pd_res["drifted"] and pd_res["direction"] == "more_interventions"
        )

    detectors: dict[str, Optional[Callable]] = {
        "ours": ours,
        "ours_unweighted": ours_unweighted,
        "ours_pred": ours_pred if model is not None else None,
        "ours_pred_harmful": ours_pred_harmful if model is not None else None,
        "evidently": None,
        "psi": lambda a, b: _share_alarm(a, b, psi, 0.2),
        "wasserstein": lambda a, b: _share_alarm(a, b, wasserstein_normed, 0.1),
        "jensen_shannon": lambda a, b: _share_alarm(a, b, js_distance, 0.1),
    }
    Report, DataDriftPreset, _, ColumnMapping = _load_evidently_components()
    if Report is not None and DataDriftPreset is not None:

        def evidently(ref_df, cur_df):
            mapping = ColumnMapping(numerical_features=FEATURES) if ColumnMapping else None
            report = Report(metrics=[DataDriftPreset()])
            report.run(
                reference_data=ref_df[FEATURES],
                current_data=cur_df[FEATURES],
                column_mapping=mapping,
            )
            return bool(report.as_dict()["metrics"][0]["result"]["dataset_drift"])

        detectors["evidently"] = evidently
    return detectors


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


def quiz_session(struggle: bool, n: int = 30, seed: int = 1) -> pd.DataFrame:
    """Real quiz attempts, featurised by the same code the live quiz uses."""
    from src.assessment import ASSESSMENT_ITEMS, compute_11_engineered_features

    rng = np.random.default_rng(seed)
    rows, opp, correct, total = [], {}, 0, 0
    for i in range(n):
        it = ASSESSMENT_ITEMS[(i + seed) % len(ASSESSMENT_ITEMS)]
        opp[it["skill_name"]] = opp.get(it["skill_name"], 0) + 1
        ht = len(it.get("hints") or []) + (1 if it.get("bottom_hint_text") else 0)
        if struggle:
            att, hu, bottom = int(rng.integers(2, 4)), ht, True
            rt = rng.uniform(30, 70)
        else:
            att, hu, bottom = int(rng.choice([1, 1, 1, 2])), int(rng.random() < 0.15), False
            rt = rng.uniform(8, 25)
        prev = correct / total if total else 0.7
        f = compute_11_engineered_features(
            opportunity=opp[it["skill_name"]],
            attempt_count=att,
            hints_used=hu,
            hint_total=ht,
            bottom_hint_used=bottom,
            user_prev_acc=prev,
            problem_difficulty=it["problem_difficulty"],
            skill_difficulty=it["skill_difficulty"],
            is_skill_unmapped=it.get("is_skill_unmapped", 0),
            ms_first_response=rt * 1000,
        )
        ok = int(rng.random() < (0.35 if struggle else 0.85))
        # Training label definition: correct on the first attempt without any hint
        label = int(ok and att == 1 and hu == 0)
        f[TARGET_COL] = label
        rows.append(f)
        correct += label
        total += 1
    return pd.DataFrame(rows)


def harm(model: Any, ref_eval: pd.DataFrame, cur: pd.DataFrame) -> bool:
    """Ground truth: does the live model lose >= 5 pts of F1 or struggling-student recall?"""
    from sklearn.metrics import f1_score, recall_score

    def scores(df):
        y = df[TARGET_COL].astype(int).to_numpy()
        p = model.predict(df[FEATURES])
        c0 = recall_score(y, p, pos_label=0, zero_division=0) if (y == 0).any() else np.nan
        return f1_score(y, p, zero_division=0), c0

    f_ref, c_ref = scores(ref_eval)
    f_cur, c_cur = scores(cur)
    c_drop = 0.0 if np.isnan(c_cur) else c_ref - c_cur
    return bool((f_ref - f_cur) >= 0.05 or c_drop >= 0.05)


def build_scenarios(train: pd.DataFrame, test: pd.DataFrame, seeds: int) -> list[dict]:
    from src.telemetry import generate_simulated_batch

    out: list[dict] = []
    for s in range(seeds):
        out.append({"group": "Same population (held-out, n=300)", "expect": False,
                    "df": test.sample(300, random_state=s)})
        out.append({"group": "Quiz: answering normally (n=30)", "expect": False,
                    "df": quiz_session(False, 30, seed=s)})
        out.append({"group": "Quiz: struggling on purpose (n=30)", "expect": True,
                    "df": quiz_session(True, 30, seed=s)})
        out.append({"group": "Simulator: Struggling (n=80)", "expect": True,
                    "df": generate_simulated_batch("struggling", 80, seed=100 + s)})
        out.append({"group": "Simulator: Drifted (n=120)", "expect": True,
                    "df": generate_simulated_batch("drifted", 120, seed=200 + s)})
    for frac in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
        for s in range(max(4, seeds // 2)):
            n_drift = int(round(200 * frac))
            parts = [test.sample(200 - n_drift, random_state=300 + s)]
            if n_drift:
                parts.append(generate_simulated_batch("drifted", n_drift, seed=400 + s))
            out.append({"group": "severity", "severity": frac, "expect": frac >= 0.3,
                        "df": pd.concat(parts, ignore_index=True)})
    for n in (30, 100, 300, 1000, 3000):
        for s in range(max(4, seeds // 2)):
            out.append({"group": "sample_size", "n": n, "expect": False,
                        "df": test.sample(n, random_state=500 + s)})
    return out


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate(detectors, scenarios, ref: pd.DataFrame, model, ref_eval) -> pd.DataFrame:
    rows = []
    for sc in scenarios:
        harmful = harm(model, ref_eval, sc["df"]) if model is not None else None
        for name, fn in detectors.items():
            if fn is None:
                continue
            t0 = time.perf_counter()
            alarm = fn(ref, sc["df"])
            rows.append({
                "tool": name,
                "group": sc["group"],
                "severity": sc.get("severity"),
                "n": sc.get("n", len(sc["df"])),
                "expect": sc["expect"],
                "harmful": harmful,
                "alarm": bool(alarm),
                "ms": (time.perf_counter() - t0) * 1000,
            })
    return pd.DataFrame(rows)


def summarise(res: pd.DataFrame) -> pd.DataFrame:
    named = res[~res["group"].isin(["severity", "sample_size"])]
    out = []
    for tool, g in res.groupby("tool"):
        n = named[named["tool"] == tool]
        benign = n[~n["expect"]]
        shifted = n[n["expect"]]
        h = n.dropna(subset=["harmful"])
        tp = int(((h["alarm"]) & (h["harmful"])).sum())
        fp = int(((h["alarm"]) & (~h["harmful"].astype(bool))).sum())
        fn = int(((~h["alarm"]) & (h["harmful"].astype(bool))).sum())
        ss = res[(res["tool"] == tool) & (res["group"] == "sample_size")]
        out.append({
            "tool": tool,
            "false_alarm_rate": float(benign["alarm"].mean()) if len(benign) else np.nan,
            "detection_rate": float(shifted["alarm"].mean()) if len(shifted) else np.nan,
            "verdict_accuracy": float((n["alarm"] == n["expect"]).mean()),
            "harm_precision": tp / (tp + fp) if tp + fp else np.nan,
            "harm_recall": tp / (tp + fn) if tp + fn else np.nan,
            "false_alarm_large_n": (
                float(ss[ss["n"] >= 1000]["alarm"].mean()) if len(ss) else np.nan
            ),
            "median_ms": float(g["ms"].median()),
        })
    return pd.DataFrame(out).set_index("tool")


# ---------------------------------------------------------------------------
# Charts (logged to DagsHub)
# ---------------------------------------------------------------------------


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#c2c2c2")
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors="#52525b", labelsize=9)
    ax.set_axisbelow(True)


def charts(res: pd.DataFrame, summary: pd.DataFrame) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tools = [t for t in TOOL_LABELS if t in summary.index]
    figs: dict[str, Any] = {}

    # 1. Scenario x tool alarm-rate matrix
    groups = [g for g in res["group"].unique() if g not in ("severity", "sample_size")]
    mat = np.array([[res[(res.tool == t) & (res.group == g)]["alarm"].mean() for t in tools]
                    for g in groups])
    expect = [bool(res[res.group == g]["expect"].iloc[0]) for g in groups]
    fig, ax = plt.subplots(figsize=(11, 0.75 * len(groups) + 2))
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(tools)), [TOOL_LABELS[t] for t in tools], rotation=20, ha="right")
    ax.set_yticks(range(len(groups)),
                  [f"{g}\n(should {'alarm' if e else 'stay quiet'})"
                   for g, e in zip(groups, expect)])
    for i in range(len(groups)):
        for j in range(len(tools)):
            v = mat[i, j]
            ok = (v >= 0.5) == expect[i]
            ax.text(j, i, f"{v:.0%}{'' if ok else ' ✗'}", ha="center", va="center", fontsize=10,
                    fontweight="bold", color="#ffffff" if v > 0.55 else "#09090b")
    ax.set_title("Alarm rate per scenario (✗ = wrong call on most runs)", loc="left",
                 fontsize=12, fontweight="bold")
    ax.tick_params(length=0, labelsize=9)
    fig.tight_layout()
    figs["1_alarm_rate_matrix.png"] = fig

    # 2. Detection vs severity
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sev = res[res.group == "severity"]
    for t in tools:
        curve = sev[sev.tool == t].groupby("severity")["alarm"].mean()
        ax.plot(curve.index * 100, curve.values, marker="o", ms=6, lw=2, color=TOOL_COLORS[t],
                mec="white", mew=1.5, label=TOOL_LABELS[t])
    ax.axvspan(-5, 25, color="#f4f4f5", zorder=0)
    ax.text(10, 1.04, "should stay quiet", ha="center", fontsize=9, color="#52525b")
    ax.text(65, 1.04, "should alarm", ha="center", fontsize=9, color="#52525b")
    ax.set_xlabel("Share of drifted students in the live window (%)", color="#52525b")
    ax.set_ylabel("Alarm rate", color="#52525b")
    ax.set_ylim(-0.03, 1.1)
    ax.set_title("Detection power as drift severity grows", loc="left", fontsize=12,
                 fontweight="bold")
    _style(ax)
    ax.grid(color="#e7e7e7")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=3)
    fig.tight_layout()
    figs["2_detection_vs_severity.png"] = fig

    # 3. False alarms vs sample size (no real drift)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ss = res[res.group == "sample_size"]
    for t in tools:
        curve = ss[ss.tool == t].groupby("n")["alarm"].mean()
        ax.plot(curve.index, curve.values, marker="o", ms=6, lw=2, color=TOOL_COLORS[t],
                mec="white", mew=1.5, label=TOOL_LABELS[t])
    ax.set_xscale("log")
    ax.set_xlabel("Live rows checked (same population, no real drift)", color="#52525b")
    ax.set_ylabel("False-alarm rate", color="#52525b")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("False alarms when nothing changed, by sample size", loc="left", fontsize=12,
                 fontweight="bold")
    _style(ax)
    ax.grid(color="#e7e7e7")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=3)
    fig.tight_layout()
    figs["3_false_alarms_vs_sample_size.png"] = fig

    # 4. Scorecard (one panel per measure, dots per tool)
    measures = [
        ("verdict_accuracy", "Right call on named scenarios", True, "{:.0%}"),
        ("false_alarm_rate", "False-alarm rate (benign)", False, "{:.0%}"),
        ("detection_rate", "Detection rate (real shift)", True, "{:.0%}"),
        ("harm_recall", "Catches harmful drift (recall)", True, "{:.0%}"),
        ("harm_precision", "Alarm means harm (precision)", True, "{:.0%}"),
        ("median_ms", "Median time per check (ms, log)", False, "{:.0f}"),
    ]
    fig, axes = plt.subplots(len(measures), 1, figsize=(9.5, 1.45 * len(measures) + 1.4))
    fig.suptitle("Scorecard (★ = best on each measure)", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    for ax, (col, label, hib, fmt) in zip(axes, measures):
        vals = summary.loc[tools, col]
        valid = vals.dropna()
        best = (valid.max() if hib else valid.min()) if len(valid) else None
        starred = False
        for j, t in enumerate(tools):
            v = vals[t]
            if pd.isna(v):
                continue
            # One row per tool so equal scores never hide each other
            y = (len(tools) - 1) / 2 - j
            ax.scatter(v, y, s=70, color=TOOL_COLORS[t], edgecolor="white", linewidth=1.5,
                       zorder=3, label=TOOL_LABELS[t])
            if best is not None and v == best and not starred:
                ax.annotate("★ " + fmt.format(v), (v, y), xytext=(8, 0),
                            textcoords="offset points", va="center", fontsize=9,
                            fontweight="bold")
                starred = True
        ax.set_ylim(-len(tools) / 2, len(tools) / 2)
        if col == "median_ms":
            ax.set_xscale("log")
        else:
            ax.set_xlim(-0.05, 1.05)
        ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9.5)
        _style(ax)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color="#e7e7e7")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0.2, 0.08, 1, 0.95))
    figs["4_scorecard.png"] = fig
    return figs


def verdict_md(summary: pd.DataFrame, seeds: int, evidently_available: bool) -> str:
    s = summary.copy()
    lines = ["# Drift-detection tool comparison", ""]
    lines.append(
        f"Reference: 2,000 real training rows. {seeds} runs per named scenario. "
        "Harmful drift = the "
        "live Random Forest loses >= 5 pts of F1 or struggling-student recall on that data."
    )
    if not evidently_available:
        lines.append("\n_Evidently was not installed for this run, so it is excluded._")
    lines += ["", "| Tool | Right call | False alarms | Detection | Harm recall | Harm precision "
              "| False alarms n>=1000 | ms/check |", "|---|---|---|---|---|---|---|---|"]
    pct = lambda v: "—" if pd.isna(v) else f"{v:.0%}"  # noqa: E731
    for t in [t for t in TOOL_LABELS if t in s.index]:
        r = s.loc[t]
        lines.append(
            f"| {TOOL_LABELS[t]} | {pct(r.verdict_accuracy)} | {pct(r.false_alarm_rate)} | "
            f"{pct(r.detection_rate)} | {pct(r.harm_recall)} | {pct(r.harm_precision)} | "
            f"{pct(r.false_alarm_large_n)} | {r.median_ms:.0f} |"
        )
    best = s["verdict_accuracy"].idxmax()
    lines += ["", f"**Best overall call rate: {TOOL_LABELS[best]} "
                  f"({s.loc[best, 'verdict_accuracy']:.0%}).**"]
    if "ours" in s.index and "ours_unweighted" in s.index:
        lines.append(
            "- Model-weighting cuts false alarms from "
            f"{pct(s.loc['ours_unweighted', 'false_alarm_rate'])} "
            f"to {pct(s.loc['ours', 'false_alarm_rate'])} on benign traffic (normal quiz students "
            "differ from the training population in features the model barely uses)."
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--no-mlflow", action="store_true", help="Print results only")
    args = parser.parse_args()

    import joblib

    from src.drift_explain import model_importance_weights

    train = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    ref = train.sample(2000, random_state=42)
    model = joblib.load(ROOT / "models" / "baseline_model.pkl")
    weights = model_importance_weights(FEATURES)
    detectors = make_detectors(weights, model)
    ev_ok = detectors["evidently"] is not None
    print(f"Evidently available: {ev_ok}")

    scenarios = build_scenarios(train, test, args.seeds)
    t0 = time.perf_counter()
    res = evaluate(detectors, scenarios, ref, model, test.sample(5000, random_state=7))
    summary = summarise(res)
    print(f"Evaluated {len(scenarios)} scenarios in {time.perf_counter() - t0:.0f}s")
    print(summary.round(3).to_string())
    md = verdict_md(summary, args.seeds, ev_ok)
    print(md)
    if args.no_mlflow:
        return 0

    import mlflow

    from src.monitoring import MONITORING_EXPERIMENT
    from src.utils import setup_mlflow

    setup_mlflow(experiment_name=MONITORING_EXPERIMENT, allow_local_fallback=False)
    figs = charts(res, summary)
    with mlflow.start_run(run_name="drift_tool_comparison") as parent:
        mlflow.set_tags({"kind": "drift_tool_comparison", "evidently_available": str(ev_ok)})
        mlflow.log_params({"seeds": args.seeds, "reference_rows": len(ref),
                           "feature_share_alarm": FEATURE_SHARE_ALARM})
        for name, fig in figs.items():
            mlflow.log_figure(fig, f"charts/{name}")
        mlflow.log_text(md, "verdict.md")
        mlflow.log_text(res.to_csv(index=False), "raw_results.csv")
        for tool, row in summary.iterrows():
            with mlflow.start_run(run_name=f"tool_{tool}", nested=True):
                mlflow.set_tag("tool", TOOL_LABELS[tool])
                mlflow.log_metrics({k: float(v) for k, v in row.items() if pd.notna(v)})
        print(f"Logged drift_tool_comparison: https://dagshub.com/suhaybfr/ML-ops.mlflow/#/"
              f"experiments/{parent.info.experiment_id}/runs/{parent.info.run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
