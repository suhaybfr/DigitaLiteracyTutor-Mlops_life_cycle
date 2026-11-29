"""Log the Random Forest vs SVM vs Logistic Regression comparison charts to DagsHub MLflow.

Creates a run named ``model_selection_comparison`` in the ``student_performance_baseline``
experiment with three figures (held-out metrics, 5-fold CV mean ± std, F1 across test-split
sizes), the per-model metrics, and a ``verdict.md`` explaining why Random Forest was chosen.
Open it in DagsHub -> Experiments -> model_selection_comparison -> Artifacts.

Usage (needs MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD, e.g. from .env)::

    set -a; . ./.env; set +a
    .venv/bin/python scripts/log_model_selection_to_dagshub.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402

from src.model_comparison import (  # noqa: E402
    EXPERIMENT,
    METRICS,
    _from_dagshub,
    _verdict,
    reset_model_comparison_cache,
)
from src.utils import setup_mlflow  # noqa: E402

RUN_NAME = "model_selection_comparison"
# Validated categorical slots 1-3 (all-pairs colour-blind safe)
COLORS = {"random_forest": "#257de0", "svm_rbf": "#f47230", "logistic_regression": "#00b894"}
INK, MUTED, GRID = "#09090b", "#52525b", "#e7e7e7"


def _style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def holdout_figure(models: list[dict]) -> plt.Figure:
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(9, 1.05 * len(METRICS) + 1.2))
    fig.suptitle("Held-out test set: each metric on its own zoomed scale (★ = best)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    for ax, m in zip(axes, METRICS):
        vals = [(mod, mod["holdout"].get(m["key"])) for mod in models]
        vals = [(mod, v) for mod, v in vals if v is not None]
        nums = [v for _, v in vals]
        lo, hi = min(nums), max(nums)
        span = max(hi - lo, 0.01)
        ax.set_xlim(max(0, lo - span * 0.6), min(1, hi + span * 0.6))
        best = max(nums) if m["higher_is_better"] else min(nums)
        for mod, v in vals:
            ax.scatter(v, 0, s=90, color=COLORS[mod["key"]], edgecolor="white", linewidth=2,
                       zorder=3, label=mod["label"])
            if v == best:
                ax.annotate(f"★ {v:.3f}", (v, 0), xytext=(0, 9), textcoords="offset points",
                            ha="center", fontsize=9, fontweight="bold", color=INK)
        ax.set_yticks([])
        ax.set_ylabel(m["label"] + ("" if m["higher_is_better"] else "\n(lower better)"),
                      rotation=0, ha="right", va="center", fontsize=9.5, color=INK)
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0.12, 0.05, 1, 0.95))
    return fig


def cv_figure(models: list[dict]) -> plt.Figure:
    keys = ["f1_score", "roc_auc", "pr_auc", "mcc", "accuracy"]
    label = {m["key"]: m["label"] for m in METRICS}
    fig, axes = plt.subplots(len(keys), 1, figsize=(9, 1.0 * len(keys) + 1.2))
    fig.suptitle("5-fold cross-validation: mean ± 1 std (short whiskers = stable)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    for ax, k in zip(axes, keys):
        pts = []
        for i, mod in enumerate(models):
            cv = (mod.get("cv") or {}).get(k) or {}
            if cv.get("mean") is None:
                continue
            y = (i - 1) * 0.3
            ax.errorbar(cv["mean"], y, xerr=cv.get("std") or 0, fmt="o", ms=7,
                        color=COLORS[mod["key"]], mec="white", mew=1.5, elinewidth=2, capsize=0,
                        label=mod["label"])
            pts += [cv["mean"] - (cv.get("std") or 0), cv["mean"] + (cv.get("std") or 0)]
        if pts:
            span = max(max(pts) - min(pts), 0.01)
            ax.set_xlim(min(pts) - span * 0.3, max(pts) + span * 0.3)
        ax.set_ylim(-0.6, 0.6)
        ax.set_yticks([])
        ax.set_ylabel(label.get(k, k), rotation=0, ha="right", va="center", fontsize=9.5,
                      color=INK)
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0.12, 0.05, 1, 0.95))
    return fig


def splits_figure(models: list[dict]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.set_title("F1 across test-split sizes (a trustworthy winner wins at every split)",
                 loc="left", fontsize=12, fontweight="bold", color=INK)
    for mod in models:
        sp = sorted(mod.get("splits") or [], key=lambda s: s["test_size"])
        xs = [s["test_size"] * 100 for s in sp if s.get("f1_score") is not None]
        ys = [s["f1_score"] for s in sp if s.get("f1_score") is not None]
        if not xs:
            continue
        ax.plot(xs, ys, color=COLORS[mod["key"]], linewidth=2, marker="o", ms=6, mec="white",
                mew=1.5, label=mod["label"])
        ax.annotate(mod["label"], (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_xlabel("Test split (% of data held out)", color=MUTED, fontsize=9.5)
    ax.set_ylabel("F1 score", color=MUTED, fontsize=9.5)
    ax.set_xticks([20, 30, 40])
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.margins(x=0.15)
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    return fig


def main() -> int:
    data = _from_dagshub()
    if data is None:
        print("DagsHub MLflow unreachable or runs missing; set MLFLOW_TRACKING_* creds.")
        return 1
    models = data["models"]
    verdict = _verdict(models)
    setup_mlflow(experiment_name=EXPERIMENT, allow_local_fallback=False)
    with mlflow.start_run(run_name=RUN_NAME) as run:
        mlflow.set_tags({
            "kind": "model_selection_comparison",
            "winner": verdict["winner"],
            "compared_models": ",".join(m["key"] for m in models),
        })
        for mod in models:
            for k, v in mod["holdout"].items():
                if v is not None:
                    mlflow.log_metric(f"{mod['key']}__{k}", v)
        mlflow.log_figure(holdout_figure(models), "charts/1_holdout_metrics.png")
        mlflow.log_figure(cv_figure(models), "charts/2_cross_validation.png")
        mlflow.log_figure(splits_figure(models), "charts/3_split_robustness.png")
        lines = ["# Why Random Forest", ""] + [f"- {r}" for r in verdict["reasons"]]
        lines += ["", "## Source runs", ""]
        for mod in models:
            for name, url in (mod.get("links") or {}).items():
                lines.append(f"- {mod['label']} ({name}): {url}")
        mlflow.log_text("\n".join(lines) + "\n", "verdict.md")
        exp_id = run.info.experiment_id
        print(f"Logged {RUN_NAME}: https://dagshub.com/suhaybfr/ML-ops.mlflow/#/experiments/"
              f"{exp_id}/runs/{run.info.run_id}/artifacts")
    plt.close("all")
    reset_model_comparison_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
