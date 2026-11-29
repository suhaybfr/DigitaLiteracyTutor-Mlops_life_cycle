"""Log the Random Forest vs SVM vs Logistic Regression comparison charts to DagsHub MLflow.

Creates a run named ``model_selection_comparison`` in the ``student_performance_baseline``
experiment with nine dark-themed figures, the per-model metrics, and a ``verdict.md``
explaining why Random Forest was chosen:

1. held-out metrics        2. 5-fold CV mean ± std     3. F1 across test-split sizes
4. ROC curves              5. precision-recall for struggling students
6. confusion matrices      7. calibration (reliability)
8. Random Forest feature importance                    9. score separation by true class

Charts 4-9 score the three saved DVC models (``models/*.pkl``) on ``data/processed/test.csv``.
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
import joblib  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.features import ENGINEERED_FEATURES, TARGET_COL  # noqa: E402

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
BG, INK, MUTED, GRID, AXIS = "#111113", "#e4e4e7", "#a1a1aa", "#2a2a2f", "#3f3f46"
REPO = Path(__file__).resolve().parent.parent
MODEL_FILES = {
    "random_forest": "models/baseline_model.pkl",
    "svm_rbf": "models/svm_model.pkl",
    "logistic_regression": "models/logreg_baseline.pkl",
}
LABELS = {"random_forest": "Random Forest", "svm_rbf": "SVM (RBF)",
          "logistic_regression": "Logistic Regression"}
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": AXIS,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.labelcolor": INK,
    "font.size": 10, "axes.titlecolor": INK,
})


def _style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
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
            ax.scatter(v, 0, s=90, color=COLORS[mod["key"]], edgecolor=BG, linewidth=2,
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
                        color=COLORS[mod["key"]], mec=BG, mew=1.5, elinewidth=2, capsize=0,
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
        ax.plot(xs, ys, color=COLORS[mod["key"]], linewidth=2, marker="o", ms=6, mec=BG,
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


def _scores() -> tuple[np.ndarray, dict[str, dict]]:
    """Score every saved model on the held-out test split (1 = correct first try)."""
    test = pd.read_csv(REPO / "data" / "processed" / "test.csv")
    X, y = test[ENGINEERED_FEATURES], test[TARGET_COL].astype(int).to_numpy()
    out = {}
    for key, rel in MODEL_FILES.items():
        model = joblib.load(REPO / rel)
        has_proba = hasattr(model, "predict_proba")
        score = model.predict_proba(X)[:, 1] if has_proba else model.decision_function(X)
        out[key] = {"model": model, "score": np.asarray(score, dtype=float),
                    "pred": model.predict(X), "proba": has_proba}
    return y, out


def _square(ax) -> None:
    _style(ax)
    ax.grid(color=GRID, linewidth=0.8)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(AXIS)


def roc_figure(y: np.ndarray, sc: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for key, d in sc.items():
        fpr, tpr, _ = roc_curve(y, d["score"])
        ax.plot(fpr, tpr, color=COLORS[key], lw=2.2,
                label=f"{LABELS[key]}  AUC {auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1, label="random guessing")
    ax.set_title("ROC curve: separating correct vs struggling attempts", loc="left",
                 fontweight="bold")
    ax.set_xlabel("False positive rate (struggling attempts wrongly called correct)")
    ax.set_ylabel("True positive rate (correct attempts recognised)")
    _square(ax)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return fig


def pr_figure(y: np.ndarray, sc: dict) -> plt.Figure:
    """Precision-recall for the class we act on: struggling (label 0)."""
    fig, ax = plt.subplots(figsize=(7.5, 6))
    base = float(np.mean(y == 0))
    for key, d in sc.items():
        prec, rec, _ = precision_recall_curve(1 - y, -d["score"])
        ax.plot(rec, prec, color=COLORS[key], lw=2.2,
                label=f"{LABELS[key]}  PR-AUC {auc(rec, prec):.3f}")
    ax.axhline(base, ls="--", color=MUTED, lw=1, label=f"no-skill ({base:.0%} struggle)")
    ax.set_title("Precision-recall for struggling students (who gets tutor help)", loc="left",
                 fontweight="bold")
    ax.set_xlabel("Recall: share of struggling attempts caught")
    ax.set_ylabel("Precision: flagged attempts that really struggled")
    ax.set_ylim(0, 1.02)
    _square(ax)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    return fig


def confusion_figure(y: np.ndarray, sc: dict) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    fig.suptitle("Confusion matrices on the held-out test set (row % = recall per class)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    names = ["struggling (0)", "correct (1)"]
    for ax, (key, d) in zip(axes, sc.items()):
        cm = confusion_matrix(y, d["pred"], labels=[0, 1])
        pct = cm / cm.sum(axis=1, keepdims=True)
        cmap = {"random_forest": "Blues", "svm_rbf": "Oranges"}.get(key, "Greens")
        ax.imshow(pct, cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{pct[i, j]:.1%}\n{cm[i, j]:,}", ha="center", va="center",
                        fontsize=11, fontweight="bold",
                        color="#ffffff" if pct[i, j] > 0.5 else "#09090b")
        ax.set_xticks([0, 1], names)
        ax.set_yticks([0, 1], names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(LABELS[key], color=COLORS[key], fontweight="bold")
        for side in ax.spines.values():
            side.set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def calibration_figure(y: np.ndarray, sc: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1, label="perfectly calibrated")
    for key, d in sc.items():
        if not d["proba"]:
            continue
        frac, mean = calibration_curve(y, d["score"], n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", ms=6, mec=BG, color=COLORS[key], lw=2.2,
                label=LABELS[key])
    ax.set_title("Calibration: when the model says 80%, is it right 80% of the time?",
                 loc="left", fontweight="bold")
    ax.set_xlabel("Predicted probability of a correct first try")
    ax.set_ylabel("Observed share correct")
    ax.text(0.98, 0.04, "SVM has no probability output, so it isn't shown",
            transform=ax.transAxes, ha="right", color=MUTED, fontsize=9)
    _square(ax)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return fig


def importance_figure(sc: dict) -> plt.Figure:
    rf = sc["random_forest"]["model"]
    est = rf.steps[-1][1] if hasattr(rf, "steps") else rf
    imp = pd.Series(est.feature_importances_, index=ENGINEERED_FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5.2))
    bars = ax.barh(imp.index, imp.values, color=COLORS["random_forest"], height=0.65)
    for b, v in zip(bars, imp.values):
        ax.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.1%}", va="center",
                fontsize=9, color=INK)
    ax.set_title("What the Random Forest relies on (drift in the top features matters most)",
                 loc="left", fontweight="bold")
    ax.set_xlabel("Share of the model's decisions (impurity importance)")
    _style(ax)
    ax.tick_params(axis="y", colors=INK)
    fig.tight_layout()
    return fig


def separation_figure(y: np.ndarray, sc: dict) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    fig.suptitle("Score separation: how far apart the model scores the two classes",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    for ax, (key, d) in zip(axes, sc.items()):
        s0, s1 = d["score"][y == 0], d["score"][y == 1]
        bins = np.linspace(min(s0.min(), s1.min()), max(s0.max(), s1.max()), 40)
        ax.hist(s0, bins=bins, color="#ef4444", alpha=0.75, density=True, label="struggling (0)")
        ax.hist(s1, bins=bins, color=COLORS[key], alpha=0.65, density=True, label="correct (1)")
        ax.set_title(LABELS[key], color=COLORS[key], fontweight="bold")
        ax.set_xlabel("P(correct)" if d["proba"] else "SVM decision score")
        ax.set_yticks([])
        _style(ax)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def main() -> int:
    data = _from_dagshub()
    if data is None:
        print("DagsHub MLflow unreachable or runs missing; set MLFLOW_TRACKING_* creds.")
        return 1
    models = data["models"]
    verdict = _verdict(models)
    setup_mlflow(experiment_name=EXPERIMENT, allow_local_fallback=False)
    # Re-running updates the existing comparison run instead of adding a duplicate
    existing = mlflow.search_runs(
        experiment_names=[EXPERIMENT], filter_string=f"tags.mlflow.runName = '{RUN_NAME}'",
        order_by=["start_time DESC"], max_results=1,
    )
    run_id = None if existing.empty else str(existing.iloc[0]["run_id"])
    with mlflow.start_run(run_id=run_id, run_name=None if run_id else RUN_NAME) as run:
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
        y, sc = _scores()
        mlflow.log_figure(roc_figure(y, sc), "charts/4_roc_curves.png")
        mlflow.log_figure(pr_figure(y, sc), "charts/5_precision_recall_struggling.png")
        mlflow.log_figure(confusion_figure(y, sc), "charts/6_confusion_matrices.png")
        mlflow.log_figure(calibration_figure(y, sc), "charts/7_calibration.png")
        mlflow.log_figure(importance_figure(sc), "charts/8_rf_feature_importance.png")
        mlflow.log_figure(separation_figure(y, sc), "charts/9_score_separation.png")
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
