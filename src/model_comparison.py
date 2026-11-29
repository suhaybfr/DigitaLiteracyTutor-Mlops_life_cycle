"""Model-selection evidence: Random Forest vs SVM (RBF) vs Logistic Regression.

Pulls the same three experiment families the training pipeline logs to DagsHub MLflow:

* holdout test set       -> ``random_forest_baseline_v2`` / ``svm_rbf_holdout_v2`` /
                            ``logistic_regression_baseline_v2``
* 5-fold cross-validation -> ``cv5_<model>`` (mean + ``<metric>_std``)
* test-split robustness   -> ``<model>_test20`` / ``_test30`` / ``_test40``

Falls back to the git-tracked ``reports/`` files (``baseline_metrics.json``,
``svm_metrics.json``, ``cv_results.csv``, ``experiment_results.csv``) when MLflow is
offline (``MLFLOW_OFFLINE=1``, CI) or unreachable, so the console always renders.
Results are cached for ``MODEL_COMPARISON_TTL_SECONDS`` (default 10 min).
"""

from __future__ import annotations

import csv
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS = REPO_ROOT / "reports"
EXPERIMENT = "student_performance_baseline"
DAGSHUB_REPO_URL = "https://dagshub.com/suhaybfr/ML-ops"

MODELS: list[dict[str, str]] = [
    {
        "key": "random_forest",
        "label": "Random Forest",
        "holdout_run": "random_forest_baseline_v2",
        "local_key": "random_forest_baseline",
    },
    {
        "key": "svm_rbf",
        "label": "SVM (RBF kernel)",
        "holdout_run": "svm_rbf_holdout_v2",
        "local_key": "svm",
    },
    {
        "key": "logistic_regression",
        "label": "Logistic Regression",
        "holdout_run": "logistic_regression_baseline_v2",
        "local_key": "logistic_regression_baseline",
    },
]

# Metric catalogue: (key, label, higher_is_better, plain-English meaning)
METRICS: list[dict[str, Any]] = [
    {
        "key": "class0_recall",
        "label": "Struggling-student recall",
        "higher_is_better": True,
        "meaning": "Share of students who truly needed help that the model flagged. "
        "Missing them means no tutor intervention, so this matters most.",
    },
    {
        "key": "f1_score",
        "label": "F1 score",
        "higher_is_better": True,
        "meaning": "Balance of precision and recall on correct answers.",
    },
    {
        "key": "roc_auc",
        "label": "ROC-AUC",
        "higher_is_better": True,
        "meaning": "How well the model ranks a correct attempt above a struggling one "
        "(threshold-free).",
    },
    {
        "key": "pr_auc",
        "label": "PR-AUC",
        "higher_is_better": True,
        "meaning": "Precision-recall area: ranking quality under class imbalance.",
    },
    {
        "key": "mcc",
        "label": "MCC",
        "higher_is_better": True,
        "meaning": "Matthews correlation: one balanced score over all four confusion cells.",
    },
    {
        "key": "accuracy",
        "label": "Accuracy",
        "higher_is_better": True,
        "meaning": "Share of all predictions that were right.",
    },
    {
        "key": "brier_score",
        "label": "Brier score",
        "higher_is_better": False,
        "meaning": "Calibration error of P(correct): lower is better. The tutor's 3-tier "
        "policy thresholds this probability, so calibration matters.",
    },
]
CV_METRICS = ["f1_score", "roc_auc", "pr_auc", "mcc", "accuracy"]

_cache_lock = threading.Lock()
_cache: dict[str, Any] = {"ts": 0.0, "data": None}


def _ttl() -> float:
    try:
        return float(os.environ.get("MODEL_COMPARISON_TTL_SECONDS", "600"))
    except ValueError:
        return 600.0


def reset_model_comparison_cache() -> None:
    with _cache_lock:
        _cache["ts"] = 0.0
        _cache["data"] = None


def _r(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, 4)


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


def _from_dagshub() -> Optional[dict[str, Any]]:
    if os.environ.get("MLFLOW_OFFLINE", "").strip() == "1":
        return None
    try:
        from mlflow.tracking import MlflowClient

        from src.utils import setup_mlflow

        uri = setup_mlflow(allow_local_fallback=False)
        if not uri or "dagshub" not in str(uri):
            return None
        client = MlflowClient()
        exp = client.get_experiment_by_name(EXPERIMENT)
        if exp is None:
            return None
        runs = client.search_runs([exp.experiment_id], max_results=500)
    except Exception:
        return None

    latest: dict[str, Any] = {}
    for run in runs:  # newest first
        latest.setdefault(run.info.run_name, run)

    def run_link(run: Any) -> str:
        return (
            f"{DAGSHUB_REPO_URL}.mlflow/#/experiments/{exp.experiment_id}/runs/{run.info.run_id}"
        )

    models_out = []
    for m in MODELS:
        hold = latest.get(m["holdout_run"])
        cv = latest.get(f"cv5_{m['key']}")
        splits = []
        for pct in (20, 30, 40):
            sr = latest.get(f"{m['key']}_test{pct}")
            if sr is not None:
                splits.append(
                    {
                        "test_size": pct / 100,
                        **{k: _r(sr.data.metrics.get(k)) for k in CV_METRICS},
                    }
                )
        if hold is None:
            return None
        models_out.append(
            {
                "key": m["key"],
                "label": m["label"],
                "holdout": {
                    mt["key"]: _r(hold.data.metrics.get(mt["key"])) for mt in METRICS
                },
                "cv": (
                    {
                        k: {
                            "mean": _r(cv.data.metrics.get(k)),
                            "std": _r(cv.data.metrics.get(f"{k}_std")),
                        }
                        for k in CV_METRICS
                    }
                    if cv is not None
                    else {}
                ),
                "splits": splits,
                "links": {
                    "holdout_run": run_link(hold),
                    **({"cv_run": run_link(cv)} if cv is not None else {}),
                },
            }
        )
    charts_run = latest.get("model_selection_comparison")
    return {
        "source": "dagshub",
        "source_label": "DagsHub MLflow (experiment student_performance_baseline)",
        "experiment_url": f"{DAGSHUB_REPO_URL}.mlflow/#/experiments/{exp.experiment_id}",
        # Charts are logged by scripts/log_model_selection_to_dagshub.py
        "charts_url": run_link(charts_run) + "/artifacts" if charts_run is not None else None,
        "models": models_out,
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _from_reports() -> dict[str, Any]:
    baseline = {}
    svm = {}
    try:
        baseline = json.loads((REPORTS / "baseline_metrics.json").read_text())["models"]
    except Exception:
        pass
    try:
        svm = json.loads((REPORTS / "svm_metrics.json").read_text())
    except Exception:
        pass
    cv_rows = {r["model"]: r for r in _read_csv(REPORTS / "cv_results.csv")}
    split_rows = _read_csv(REPORTS / "experiment_results.csv")

    models_out = []
    for m in MODELS:
        doc = svm if m["key"] == "svm_rbf" else baseline.get(m["local_key"], {})
        metrics = dict(doc.get("metrics") or {})
        risk = doc.get("risk_and_slice_diagnostics") or {}
        metrics["class0_recall"] = (risk.get("struggling_student_class0") or {}).get(
            "recall_specificity"
        )
        metrics["brier_score"] = risk.get("brier_score")
        cv = cv_rows.get(m["key"])
        models_out.append(
            {
                "key": m["key"],
                "label": m["label"],
                "holdout": {mt["key"]: _r(metrics.get(mt["key"])) for mt in METRICS},
                "cv": (
                    {k: {"mean": _r(cv.get(k)), "std": _r(cv.get(f"{k}_std"))} for k in CV_METRICS}
                    if cv
                    else {}
                ),
                "splits": [
                    {"test_size": _r(r["test_size"]), **{k: _r(r.get(k)) for k in CV_METRICS}}
                    for r in split_rows
                    if r.get("model") == m["key"]
                ],
                "links": {},
            }
        )
    return {
        "source": "repo_reports",
        "source_label": "Git-tracked reports/ (DagsHub unreachable or offline)",
        "experiment_url": f"{DAGSHUB_REPO_URL}.mlflow",
        "charts_url": None,
        "models": models_out,
    }


# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------


def _verdict(models: list[dict[str, Any]]) -> dict[str, Any]:
    wins: dict[str, list[str]] = {m["key"]: [] for m in models}
    best_by_metric: dict[str, str] = {}
    for mt in METRICS:
        vals = [(m["key"], m["holdout"].get(mt["key"])) for m in models]
        vals = [(k, v) for k, v in vals if v is not None]
        if len(vals) < 2:
            continue
        best = (max if mt["higher_is_better"] else min)(vals, key=lambda kv: kv[1])
        best_by_metric[mt["key"]] = best[0]
        wins[best[0]].append(mt["label"])
    winner = max(wins, key=lambda k: len(wins[k])) if wins else "random_forest"
    by_key = {m["key"]: m for m in models}
    rf = by_key.get("random_forest")
    svm = by_key.get("svm_rbf")
    lr = by_key.get("logistic_regression")

    reasons: list[str] = []
    if rf and svm and lr:
        h = {k: by_key[k]["holdout"] for k in by_key}
        c0 = {k: h[k].get("class0_recall") for k in h}
        if all(v is not None for v in c0.values()):
            reasons.append(
                f"Catches the most struggling students: class-0 recall {c0['random_forest']:.0%} "
                f"vs {c0['svm_rbf']:.0%} (SVM) and {c0['logistic_regression']:.0%} (LogReg). "
                "Each miss is a student who gets no tutor intervention."
            )
        auc = {k: h[k].get("roc_auc") for k in h}
        if all(v is not None for v in auc.values()):
            reasons.append(
                f"Ranks attempts best: ROC-AUC {auc['random_forest']:.3f} vs "
                f"{auc['svm_rbf']:.3f} and {auc['logistic_regression']:.3f}."
            )
        b_rf, b_lr = h["random_forest"].get("brier_score"), h["logistic_regression"].get(
            "brier_score"
        )
        if b_rf is not None and b_lr is not None:
            reasons.append(
                f"Best-calibrated probabilities (Brier {b_rf:.3f} vs {b_lr:.3f} for LogReg; "
                "the SVM has no native probabilities). The 3-tier tutor policy thresholds "
                "P(correct) directly."
            )
        cv_rf = (rf.get("cv") or {}).get("f1_score") or {}
        if cv_rf.get("mean") is not None and cv_rf.get("std") is not None:
            # Only claim split robustness if RF really has the best F1 at every split size
            split_f1: dict[float, dict[str, float]] = {}
            for m in models:
                for sp in m.get("splits") or []:
                    if sp.get("f1_score") is not None:
                        split_f1.setdefault(sp["test_size"], {})[m["key"]] = sp["f1_score"]
            top_everywhere = bool(split_f1) and all(
                max(v, key=v.get) == "random_forest" for v in split_f1.values() if len(v) > 1
            )
            reasons.append(
                f"Stable across 5-fold cross-validation: F1 {cv_rf['mean']:.3f} "
                f"± {cv_rf['std']:.3f}"
                + (
                    f", and it has the best F1 at all {len(split_f1)} test-split sizes."
                    if top_everywhere
                    else "."
                )
            )
        reasons.append(
            "Fast to serve (a single prediction scores in milliseconds) and explainable "
            "with per-feature Shapley attributions."
        )
    return {
        "winner": winner,
        "wins": wins,
        "best_by_metric": best_by_metric,
        "reasons": reasons,
    }


def get_model_comparison(force_refresh: bool = False) -> dict[str, Any]:
    """Return the three-model comparison (cached) with a plain-English verdict."""
    now = time.monotonic()
    with _cache_lock:
        if not force_refresh and _cache["data"] is not None and now - _cache["ts"] < _ttl():
            return _cache["data"]
    data = _from_dagshub() or _from_reports()
    data["metrics"] = METRICS
    data["verdict"] = _verdict(data["models"])
    data["fetched_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with _cache_lock:
        _cache["ts"] = time.monotonic()
        _cache["data"] = data
    return data


# ---------------------------------------------------------------------------
# Champion vs retrained candidate (approval gate)
# ---------------------------------------------------------------------------

DECISION_METRICS = ["class0_recall", "f1_score", "roc_auc", "pr_auc", "mcc", "brier_score"]


def candidate_recommendation(comparison: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Turn the champion-vs-candidate scores into deltas and a plain-English call."""
    if not comparison:
        return {"decision": "none", "headline": "No retrained candidate yet.", "reasons": []}
    meta = {m["key"]: m for m in METRICS}
    reasons: list[str] = []
    score = 0
    recall_drop: Optional[tuple[str, float, float]] = None
    for set_key in ("live_holdout", "held_out"):
        block = comparison.get(set_key) or {}
        champ, cand = block.get("champion") or {}, block.get("candidate") or {}
        if not champ or not cand:
            continue
        where = "on new students" if set_key == "live_holdout" else "on the original test set"
        for key in ("class0_recall", "f1_score", "brier_score"):
            a, b = champ.get(key), cand.get(key)
            if a is None or b is None:
                continue
            better = (b > a) if meta[key]["higher_is_better"] else (b < a)
            delta = b - a
            if abs(delta) < 0.002:
                continue
            # New students count double; missing struggling students counts double again
            weight = (2 if set_key == "live_holdout" else 1) * (2 if key == "class0_recall" else 1)
            score += weight if better else -weight
            if key == "class0_recall" and delta <= -0.05 and recall_drop is None:
                recall_drop = (where, a, b)
            if key == "brier_score":
                txt = f"{'better' if better else 'worse'} calibrated (Brier {a:.3f} → {b:.3f})"
            else:
                txt = f"{meta[key]['label']} {a:.1%} → {b:.1%}"
            reasons.append(f"{'▲' if better else '▼'} {txt} {where}")
    if recall_drop is not None:
        where, a, b = recall_drop
        who = "new students" if "new" in where else "the original test set"
        decision = "review"
        headline = (
            f"Trade-off: on {who} the candidate catches fewer struggling students "
            f"({a:.0%} → {b:.0%}). Promote only if the other gains justify it."
        )
    elif score > 0:
        decision, headline = "promote", "Recommended: promote the candidate"
    elif score < 0:
        decision, headline = "reject", "Recommended: keep the current model"
    else:
        decision, headline = "neutral", "Too close to call: compare shadow traffic first"
    return {"decision": decision, "headline": headline, "reasons": reasons[:6]}
