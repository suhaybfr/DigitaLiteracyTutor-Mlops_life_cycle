"""Plain-English, engine-independent drift explanations for the Drift & Retraining console.

Evidently reports a *p-value* as ``drift_score`` while the SciPy fallback reports the KS
*statistic*, so the raw score means opposite things in the cloud image and locally. This
module always recomputes the same quantities with SciPy (KS statistic, p-value, means,
medians, and shared-bin histograms) and turns them into human-unit sentences:

* what changed ("Students now open 2.1 hints per problem, up from 0.4 in training"),
* how strongly (KS statistic 0–1 against the 0.10 practical-effect floor),
* which way it pushes the model (toward predicting *struggling* or *mastery*),
* and an overall verdict with a recommended next step.

The 11 ``ENGINEERED_FEATURES`` are only read, never altered.
"""

from __future__ import annotations

import math
import os
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

KS_PRACTICAL_MIN = 0.10
BINARY_EFFECT_MIN = 0.10  # absolute change in the share of 1s for 0/1 features
P_VALUE_ALPHA = 0.05
DATASET_DRIFT_SHARE = 0.30
F1_DROP_THRESHOLD = 0.05
MIN_RELIABLE_ROWS = 30
HIST_BINS = 8
_BASELINE_MODEL = Path(__file__).resolve().parent.parent / "models" / "baseline_model.pkl"


def drift_alarm_threshold() -> float:
    """Model-weighted drift share that raises the dataset-level alarm (``DRIFT_ALARM_SHARE``)."""
    try:
        return float(os.environ.get("DRIFT_ALARM_SHARE", DATASET_DRIFT_SHARE))
    except ValueError:
        return DATASET_DRIFT_SHARE


# ---------------------------------------------------------------------------
# Per-feature statistical test (single source of truth for every drift decision)
# ---------------------------------------------------------------------------


def is_binary_feature(ref: np.ndarray, cur: np.ndarray) -> bool:
    values = np.unique(np.concatenate([ref, cur]))
    return len(values) <= 2 and set(values.tolist()) <= {0.0, 1.0}


def feature_drift_test(ref: np.ndarray, cur: np.ndarray) -> dict[str, Any]:
    """Two-sample drift test with a practical effect-size floor.

    * continuous features -> Kolmogorov-Smirnov; effect = KS statistic (0-1)
    * 0/1 features        -> chi-square on the 2x2 table; effect = |change in share of 1s|

    KS assumes a continuous distribution and is badly conservative on 0/1 data, which is
    why binary flags (bottom_hint, is_rapid_guess, is_skill_unmapped) get chi-square.
    A feature drifts only if the change is significant (p < 0.05) AND large enough to
    matter, so huge samples cannot flag trivial differences.
    """
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return {"test": "none", "effect": 0.0, "p_value": 1.0, "drifted": False}
    if is_binary_feature(ref, cur):
        p_ref, p_cur = float(np.mean(ref)), float(np.mean(cur))
        effect = abs(p_cur - p_ref)
        table = np.array(
            [[np.sum(ref == 0), np.sum(ref == 1)], [np.sum(cur == 0), np.sum(cur == 1)]]
        )
        if (table.sum(axis=0) == 0).any():
            p_val = 1.0  # both samples constant and identical
        else:
            p_val = float(chi2_contingency(table)[1])
        return {
            "test": "chi2",
            "effect": round(effect, 4),
            "p_value": round(p_val, 6),
            "drifted": bool(p_val < P_VALUE_ALPHA and effect >= BINARY_EFFECT_MIN),
        }
    res = ks_2samp(ref, cur)
    stat, p_val = float(res.statistic), float(res.pvalue)
    return {
        "test": "ks",
        "effect": round(stat, 4),
        "p_value": round(p_val, 6),
        "drifted": bool(p_val < P_VALUE_ALPHA and stat >= KS_PRACTICAL_MIN),
    }


# ---------------------------------------------------------------------------
# Prediction drift (label-free: is the model scoring students differently?)
# ---------------------------------------------------------------------------


def model_scores(model: Any, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    X = df[features].astype(float)
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X), dtype=float)
        classes = list(getattr(model, "classes_", [0, 1]))
        return proba[:, classes.index(1) if 1 in classes else -1]
    return np.asarray(model.predict(X), dtype=float)


def prediction_drift_test(
    ref_scores: np.ndarray, cur_scores: np.ndarray, threshold: float = 0.5
) -> dict[str, Any]:
    """Compare the model's P(correct) distribution and intervention rate (needs no labels)."""
    ref_scores = np.asarray(ref_scores, dtype=float)
    cur_scores = np.asarray(cur_scores, dtype=float)
    dist = feature_drift_test(ref_scores, cur_scores)
    ref_int = (ref_scores < threshold).astype(float)
    cur_int = (cur_scores < threshold).astype(float)
    rate = feature_drift_test(ref_int, cur_int)
    return {
        "score_effect": dist["effect"],
        "score_p_value": dist["p_value"],
        "score_drifted": bool(dist["drifted"]),
        "mean_p_correct_reference": round(float(ref_scores.mean()), 4),
        "mean_p_correct_current": round(float(cur_scores.mean()), 4),
        "intervention_rate_reference": round(float(ref_int.mean()), 4),
        "intervention_rate_current": round(float(cur_int.mean()), 4),
        "intervention_rate_p_value": rate["p_value"],
        "intervention_rate_drifted": bool(rate["drifted"]),
        "drifted": bool(dist["drifted"] or rate["drifted"]),
        "direction": (
            "more_interventions"
            if cur_int.mean() > ref_int.mean()
            else "fewer_interventions"
        ),
    }


# ---------------------------------------------------------------------------
# Model-importance weights (drift only matters where the model looks)
# ---------------------------------------------------------------------------

_weights_lock = threading.Lock()
_weights_cache: dict[str, dict[str, float]] = {}


def model_importance_weights(
    features: list[str], model: Any = None, model_path: Optional[str | Path] = None
) -> dict[str, float]:
    """Normalised feature importances of the serving model (equal weights as fallback)."""
    path = Path(model_path) if model_path else _BASELINE_MODEL
    key = f"{path}:{id(model) if model is not None else 'file'}"
    with _weights_lock:
        cached = _weights_cache.get(key)
    if cached is None:
        raw: Optional[np.ndarray] = None
        try:
            est = model
            if est is None and path.exists():
                import joblib

                est = joblib.load(path)
            if est is not None and hasattr(est, "steps"):
                est = est.steps[-1][1]
            if est is not None and hasattr(est, "feature_importances_"):
                raw = np.asarray(est.feature_importances_, dtype=float)
            elif est is not None and hasattr(est, "coef_"):
                raw = np.abs(np.asarray(est.coef_, dtype=float)).ravel()
            names = list(getattr(est, "feature_names_in_", [])) if est is not None else []
        except Exception:
            raw, names = None, []
        cached = {}
        if raw is not None and len(raw) and raw.sum() > 0:
            from src.features import ENGINEERED_FEATURES

            names = names or list(ENGINEERED_FEATURES)[: len(raw)]
            cached = {n: float(v) for n, v in zip(names, raw)}
        with _weights_lock:
            _weights_cache[key] = cached
    subset = {f: cached.get(f, 0.0) for f in features}
    total = sum(subset.values())
    if total <= 0:
        return {f: 1.0 / len(features) for f in features} if features else {}
    return {f: v / total for f, v in subset.items()}


def reset_weight_cache() -> None:
    with _weights_lock:
        _weights_cache.clear()


# +1: higher values mean the student is struggling more; -1: higher means more mastery.
_STRUGGLE_DIRECTION: dict[str, int] = {
    "attempt_count": 1,
    "hint_count": 1,
    "bottom_hint": 1,
    "hint_ratio": 1,
    "is_rapid_guess": 1,
    "is_skill_unmapped": 1,
    "user_prev_acc": -1,
    "problem_difficulty": -1,  # item pass rate: higher = easier
    "skill_difficulty": -1,
    "log_opportunity": -1,
    "log_response_time": 0,
}

# Human name, display kind, and sentence template ({cur}/{ref} are formatted values).
_FEATURE_COPY: dict[str, dict[str, str]] = {
    "log_opportunity": {
        "name": "Practice depth",
        "kind": "log_count",
        "sentence": "A typical student has practised this skill {cur} times (training: {ref}).",
    },
    "attempt_count": {
        "name": "Attempts per problem",
        "kind": "number",
        "sentence": "Students need {cur} tries per problem on average (training: {ref}).",
    },
    "hint_count": {
        "name": "Hints opened",
        "kind": "number",
        "sentence": "Students open {cur} hints per problem on average (training: {ref}).",
    },
    "bottom_hint": {
        "name": "Final-hint reveals",
        "kind": "percent",
        "sentence": "{cur} of attempts reveal the final, answer-level hint (training: {ref}).",
    },
    "hint_ratio": {
        "name": "Hint reliance",
        "kind": "percent",
        "sentence": "Students use {cur} of the available hints (training: {ref}).",
    },
    "user_prev_acc": {
        "name": "Prior accuracy",
        "kind": "percent",
        "sentence": "Students' track record averages {cur} correct (training: {ref}).",
    },
    "problem_difficulty": {
        "name": "Question pass rate",
        "kind": "percent",
        "sentence": "Questions attempted have a {cur} typical pass rate (training: {ref}).",
    },
    "skill_difficulty": {
        "name": "Skill pass rate",
        "kind": "percent",
        "sentence": "Skills practised have a {cur} typical pass rate (training: {ref}).",
    },
    "is_skill_unmapped": {
        "name": "Unmapped skills",
        "kind": "percent",
        "sentence": "{cur} of questions are not mapped to a known skill (training: {ref}).",
    },
    "log_response_time": {
        "name": "Time to first answer",
        "kind": "log_ms",
        "sentence": "A typical first answer arrives after {cur} (training: {ref}).",
    },
    "is_rapid_guess": {
        "name": "Rapid guesses",
        "kind": "percent",
        "sentence": "{cur} of answers are rapid guesses under 3 s (training: {ref}).",
    },
}


def _fmt(kind: str, value: Optional[float]) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    if kind == "percent":
        return f"{value * 100:.0f}%"
    if kind == "log_count":
        return f"{max(math.expm1(value), 0.0):.0f}"
    if kind == "log_ms":
        secs = max(math.expm1(value), 0.0) / 1000.0
        return f"{secs:.1f} s" if secs < 120 else f"{secs / 60:.1f} min"
    return f"{value:.1f}"


def _histograms(ref: np.ndarray, cur: np.ndarray) -> dict[str, Any]:
    """Share of rows per bin for reference vs live on identical bin edges."""
    both = np.concatenate([ref, cur])
    uniq = np.unique(both)
    if len(uniq) <= 2 and set(uniq.tolist()) <= {0.0, 1.0}:
        labels = ["0", "1"]
        ref_h = [float(np.mean(ref == 0)), float(np.mean(ref == 1))]
        cur_h = [float(np.mean(cur == 0)), float(np.mean(cur == 1))]
        return {"labels": labels, "reference": ref_h, "live": cur_h, "binary": True}
    lo, hi = np.quantile(both, [0.01, 0.99])
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        lo, hi = float(np.min(both)), float(np.max(both)) + 1e-9
    edges = np.linspace(lo, hi, HIST_BINS + 1)
    ref_c, _ = np.histogram(np.clip(ref, lo, hi), bins=edges)
    cur_c, _ = np.histogram(np.clip(cur, lo, hi), bins=edges)
    return {
        "labels": [f"{edges[i]:.2f}" for i in range(HIST_BINS)],
        "reference": [round(float(c) / max(len(ref), 1), 4) for c in ref_c],
        "live": [round(float(c) / max(len(cur), 1), 4) for c in cur_c],
        "binary": False,
    }


TREND_BINS = 40


def _trend(ref: np.ndarray, cur: np.ndarray) -> dict[str, Any]:
    """Live values in arrival order, binned: mean ± std per bin vs the reference mean ± std."""
    n_bins = int(min(TREND_BINS, len(cur)))
    chunks = np.array_split(cur, n_bins) if n_bins else []
    return {
        "ref_mean": round(float(np.mean(ref)), 4),
        "ref_std": round(float(np.std(ref)), 4),
        "cur_mean": [round(float(np.mean(c)), 4) for c in chunks],
        "cur_std": [round(float(np.std(c)), 4) for c in chunks],
    }


def explain_feature(
    feature: str,
    ref_series: pd.Series,
    cur_series: pd.Series,
    engine_drifted: bool,
) -> dict[str, Any]:
    """Return an engine-independent, human-readable drift breakdown for one feature."""
    copy = _FEATURE_COPY.get(feature, {"name": feature, "kind": "number", "sentence": ""})
    ref = pd.to_numeric(ref_series, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(cur_series, errors="coerce").dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return {
            "name": copy["name"],
            "drifted": bool(engine_drifted),
            "ks_stat": 0.0,
            "p_value": 1.0,
            "ref_mean": 0.0,
            "cur_mean": 0.0,
            "delta": 0.0,
            "drift_score": 0.0,
            "explanation": "Not enough data to compare yet.",
            "impact": "none",
        }

    test = feature_drift_test(ref, cur)
    ks_stat, p_val = float(test["effect"]), float(test["p_value"])
    ref_mean, cur_mean = float(np.mean(ref)), float(np.mean(cur))
    log_kind = copy["kind"] in ("log_count", "log_ms")
    # Log features read better as a "typical" (median) value than a mean of logs
    ref_typ = float(np.median(ref)) if log_kind else ref_mean
    cur_typ = float(np.median(cur)) if log_kind else cur_mean

    delta = cur_mean - ref_mean
    direction = _STRUGGLE_DIRECTION.get(feature, 0)
    meaningful = engine_drifted or bool(test["drifted"])
    if not meaningful or abs(delta) < 1e-9 or direction == 0:
        impact = "neutral" if meaningful else "none"
    else:
        impact = "toward_struggling" if (delta > 0) == (direction > 0) else "toward_mastery"

    if ks_stat >= 0.30:
        strength = "large"
    elif ks_stat >= KS_PRACTICAL_MIN:
        strength = "moderate"
    else:
        strength = "negligible"

    sentence = copy["sentence"].format(
        cur=_fmt(copy["kind"], cur_typ), ref=_fmt(copy["kind"], ref_typ)
    )
    return {
        "name": copy["name"],
        "drifted": bool(engine_drifted),
        "ks_stat": round(ks_stat, 4),
        "test": test["test"],
        "p_value": round(p_val, 6),
        # Kept for backward compatibility with older UI/clients: always the KS statistic
        "drift_score": round(ks_stat, 4),
        "strength": strength,
        "ref_mean": round(ref_mean, 4),
        "cur_mean": round(cur_mean, 4),
        "delta": round(delta, 4),
        "ref_display": _fmt(copy["kind"], ref_typ),
        "cur_display": _fmt(copy["kind"], cur_typ),
        "explanation": sentence,
        "impact": impact,
        "histogram": _histograms(ref, cur),
        "trend": _trend(ref, cur),
        "ref_std": round(float(np.std(ref)), 4),
        "cur_std": round(float(np.std(cur)), 4),
        "n_reference": int(len(ref)),
        "n_live": int(len(cur)),
    }


def build_feature_details(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: list[str],
    engine_flags: dict[str, bool],
) -> dict[str, dict[str, Any]]:
    return {
        col: explain_feature(
            col, reference_df[col], current_df[col], bool(engine_flags.get(col, False))
        )
        for col in features
    }


def _performance_reason(md: dict[str, Any]) -> str:
    """Describe a performance drop with class-mix-fair numbers (per-class recall)."""
    parts = []
    for key, who in (("struggling", "struggling students caught"),
                     ("on_track", "on-track students recognised")):
        c = (md.get("per_class") or {}).get(key) or {}
        if c.get("evaluated") and c.get("recall_reference") is not None:
            arrow = "fell" if c.get("drifted") else "held"
            parts.append(
                f"{who} {arrow} {c['recall_reference']:.0%} → {c['recall_current']:.0%} "
                f"(n={c['n_current']})"
            )
    bal_ref, bal_cur = md.get("balanced_accuracy_reference"), md.get("balanced_accuracy_current")
    if bal_ref is not None and bal_cur is not None:
        parts.append(f"balanced accuracy {bal_ref:.0%} → {bal_cur:.0%}")
    detail = "; ".join(parts) if parts else "per-class recall dropped significantly"
    return f"On labelled live attempts the model is measurably worse: {detail}."


def build_drift_narrative(drift: dict[str, Any], window_rows: int = 0) -> dict[str, Any]:
    """Summarise a stored drift summary into a verdict, reasons, and a next step."""
    alarm = float(drift.get("alarm_threshold") or drift_alarm_threshold())
    thresholds = {
        "ks_practical_min": KS_PRACTICAL_MIN,
        "binary_effect_min": BINARY_EFFECT_MIN,
        "p_value_alpha": P_VALUE_ALPHA,
        "dataset_drift_share": alarm,
        "weighted_by_model_importance": True,
        "f1_drop": float((drift.get("model_drift") or {}).get("f1_drop_threshold", 0.05)),
    }
    details: dict[str, dict] = drift.get("feature_details") or {}
    if not details:
        return {
            "status": "no_data",
            "headline": "No drift check has run yet",
            "summary": (
                "Generate some traffic (step 1) or log at least 5 quiz attempts, then run a "
                "drift check to compare live students against the training cohort."
            ),
            "reasons": [],
            "recommendation": "Start with step 1: inject a Normal batch, then a Drifted one.",
            "thresholds": thresholds,
        }

    total = int(drift.get("total_features_checked") or len(details))
    drifted = sorted(
        (f for f, d in details.items() if d.get("drifted")),
        key=lambda f: -float(details[f].get("ks_stat", details[f].get("drift_score", 0)) or 0),
    )
    share = float(drift.get("drift_share", len(drifted) / max(total, 1)))
    weighted = float(drift.get("weighted_drift_share", share))
    n_cur = int(drift.get("n_current") or 0)
    md = drift.get("model_drift") or {}
    model_drift = bool(md.get("model_drift_detected"))
    toward_struggle = [f for f in drifted if details[f].get("impact") == "toward_struggling"]
    toward_mastery = [f for f in drifted if details[f].get("impact") == "toward_mastery"]

    reasons = [
        details[f].get("explanation") or f
        for f in drifted[:3]
        if details[f].get("explanation")
    ]
    if model_drift:
        reasons.insert(0, _performance_reason(md))
    elif md and md.get("labels_sufficient") is False:
        reasons.append(
            "Accuracy on live data is not measured yet: fewer than 5 labelled attempts per "
            "outcome in this window."
        )

    if len(toward_struggle) > len(toward_mastery):
        cohort = "Live students look like they are struggling more than the training cohort"
    elif len(toward_mastery) > len(toward_struggle):
        cohort = "Live students look stronger than the training cohort"
    else:
        cohort = "Live students behave differently from the training cohort"

    if model_drift:
        status = "performance_drift"
        headline = "Performance drift: the model's accuracy has dropped"
        summary = (
            f"{cohort}, and predictions on labelled live attempts are measurably worse. "
            "The model is seeing patterns it rarely learned from."
        )
        recommendation = (
            "Retrain now (step 3), check the challenger in Shadow mode, then promote it. "
            "Rollback to v2 stays one click away."
        )
    elif drift.get("dataset_drifted"):
        status = "input_drift"
        headline = (
            f"Input drift: features carrying {weighted:.0%} of the model's decision weight "
            f"shifted ({len(drifted)} of {total} features; alarm at {alarm:.0%})"
        )
        summary = (
            f"{cohort}. Accuracy has not measurably dropped yet, but the model is now "
            "scoring students unlike the ones it was trained on."
        )
        recommendation = (
            "Retrain if this persists, or as soon as labelled attempts confirm an accuracy "
            "drop (step 3)."
        )
    elif drifted:
        status = "watch"
        headline = (
            f"Minor shift: {len(drifted)} of {total} features moved, but they carry only "
            f"{weighted:.0%} of the model's decision weight (alarm at {alarm:.0%})"
        )
        summary = (
            "The features that moved are ones the model barely relies on, so predictions are "
            "unlikely to be affected. This is typical when real students use the quiz: their "
            "practice history and the question bank differ from the training population."
        )
        recommendation = "No action needed. Keep monitoring as more traffic arrives."
    else:
        status = "stable"
        headline = "Stable: live students match the training cohort"
        summary = (
            f"None of the {total} features moved meaningfully"
            + (f" across {window_rows} live rows." if window_rows else ".")
        )
        recommendation = "No action needed. Inject a Drifted cohort to see detection work."

    pdft = drift.get("prediction_drift") or {}
    if pdft.get("drifted"):
        rate_txt = (
            f"it flags {pdft['intervention_rate_current']:.0%} of live students for tutor help "
            f"vs {pdft['intervention_rate_reference']:.0%} in training"
        )
        if status in ("stable", "watch"):
            status = "watch"
            headline = "Watch: the model is scoring live students differently"
            summary = (
                f"Inputs have not shifted enough to raise the alarm, but the model's own outputs "
                f"have: {rate_txt}. That can mean these students really differ, or that the "
                "model fits them less well."
            )
            recommendation = (
                "Collect labelled attempts: the accuracy check will show whether this is real "
                "harm. Retrain if performance drift follows."
            )
        reasons.append(f"Prediction drift: {rate_txt} (score shift KS {pdft['score_effect']:.2f}).")
    if 0 < n_cur < MIN_RELIABLE_ROWS:
        reasons.append(
            f"Only {n_cur} live rows: the tests have little statistical power at this size, "
            "so treat this verdict as indicative and re-check with more traffic."
        )
    return {
        "status": status,
        "weighted_drift_share": round(weighted, 4),
        "headline": headline,
        "summary": summary,
        "reasons": reasons,
        "recommendation": recommendation,
        "drifted_features": drifted,
        "toward_struggling": toward_struggle,
        "toward_mastery": toward_mastery,
        "thresholds": thresholds,
    }
