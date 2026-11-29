"""Phase 3: data drift & model performance drift monitoring for the 11-feature model.

One decision engine everywhere (CI, local, cloud): per-feature SciPy tests
(Kolmogorov-Smirnov for continuous features, chi-square for 0/1 flags) with a
practical effect-size floor, combined into a *model-importance-weighted* drift share
(``src.drift_explain``). Evidently, when installed, only renders a richer HTML report.

``evaluate_model_drift`` compares the active model's Accuracy / F1 / struggling-student
(Class-0) recall on a labelled live window against the reference, and every check can be
logged to DagsHub MLflow (metrics + per-feature distribution chart).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html as html_lib
import json
import os
import threading
from pathlib import Path
import sys
from typing import Any, Optional

if not __package__:
    _REPO_ROOT = Path(__file__).resolve().parent.parent
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluation import (  # noqa: E402
    classification_metrics,
    model_risk_diagnostics,
    positive_scores,
)
from src.features import ENGINEERED_FEATURES, TARGET_COL  # noqa: E402

# Canonical 11 engineered predictor features (kept as FEATURE_COLS for compatibility)
FEATURE_COLS = list(ENGINEERED_FEATURES)
MONITORING_EXPERIMENT = "student_performance_monitoring"


def _load_evidently_components():
    """Lazily resolve Evidently Report / Presets / ColumnMapping across 0.4-0.7+."""
    import pandas.core.dtypes.common as _pcommon

    if not hasattr(_pcommon, "infer_dtype_from_object"):
        try:
            from pandas._libs.lib import infer_dtype as _infer_dtype

            _pcommon.infer_dtype_from_object = lambda val: (_infer_dtype(val), None)  # noqa: E731
        except Exception:
            pass

    column_mapping_cls = None
    for mod_name in (
        "evidently",
        "evidently.pipeline.column_mapping",
        "evidently.legacy.pipeline.column_mapping",
    ):
        try:
            mod = __import__(mod_name, fromlist=["ColumnMapping"])
            column_mapping_cls = getattr(mod, "ColumnMapping", None)
            if column_mapping_cls is not None:
                break
        except Exception:
            continue

    for report_mod, preset_mod in (
        ("evidently.report", "evidently.metric_preset"),
        ("evidently.legacy.report", "evidently.legacy.metric_preset"),
    ):
        try:
            rmod = __import__(report_mod, fromlist=["Report"])
            pmod = __import__(preset_mod, fromlist=["DataDriftPreset", "ClassificationPreset"])
            return (
                getattr(rmod, "Report"),
                getattr(pmod, "DataDriftPreset"),
                getattr(pmod, "ClassificationPreset"),
                column_mapping_cls,
            )
        except Exception:
            continue

    return None, None, None, None


def _scipy_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    shared_features: list[str],
    weights: dict[str, float],
) -> tuple[dict, str]:
    """The production drift decision (identical in CI, locally, and in the cloud).

    Per feature: KS (continuous) or chi-square (0/1 flags), drifted only when p < 0.05 AND
    the effect clears a practical floor. Dataset alarm: the *model-importance-weighted*
    share of drifted features reaches ``DRIFT_ALARM_SHARE`` (default 0.30), so shifts in
    features the model barely uses (e.g. practice count) cannot raise the alarm alone.
    """
    from src.drift_explain import drift_alarm_threshold, feature_drift_test

    drift_by_columns: dict[str, dict] = {}
    for col in shared_features:
        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().to_numpy()
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().to_numpy()
        t = feature_drift_test(ref_vals, cur_vals)
        drift_by_columns[col] = {
            "column_name": col,
            "stattest_name": {"ks": "ks_2samp", "chi2": "chi_square"}.get(t["test"], t["test"]),
            "drift_score": float(t["effect"]),
            "p_value": float(t["p_value"]),
            "weight": round(float(weights.get(col, 0.0)), 6),
            "ref_mean": round(float(np.mean(ref_vals)), 4) if len(ref_vals) else None,
            "cur_mean": round(float(np.mean(cur_vals)), 4) if len(cur_vals) else None,
            "drift_detected": bool(t["drifted"]),
        }

    drifted = [c for c, v in drift_by_columns.items() if v["drift_detected"]]
    drift_share = len(drifted) / len(shared_features) if shared_features else 0.0
    weighted_share = float(sum(weights.get(c, 0.0) for c in drifted))
    alarm = drift_alarm_threshold()
    report_dict = {
        "engine": "scipy",
        "metrics": [
            {
                "metric": "DataDriftTable",
                "result": {
                    "number_of_columns": len(shared_features),
                    "number_of_drifted_columns": len(drifted),
                    "share_of_drifted_columns": round(drift_share, 6),
                    "weighted_drift_share": round(weighted_share, 6),
                    "drift_alarm_threshold": alarm,
                    "dataset_drift": bool(weighted_share >= alarm),
                    "drift_by_columns": drift_by_columns,
                },
            }
        ],
    }

    rows_html = "\n".join(
        f"<tr><td>{html_lib.escape(col)}</td><td>{info['stattest_name']}</td>"
        f"<td>{info['drift_score']:.4f}</td><td>{info['p_value']:.4g}</td>"
        f"<td>{info['weight']:.1%}</td><td>{info['ref_mean']}</td><td>{info['cur_mean']}</td>"
        f"<td>{'DRIFTED' if info['drift_detected'] else 'OK'}</td></tr>"
        for col, info in drift_by_columns.items()
    )
    html_doc = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>Data Drift Report</title></head><body>"
        f"<h1>Data drift: {weighted_share:.1%} of model weight drifted "
        f"({len(drifted)}/{len(shared_features)} features)</h1>"
        "<table border='1' cellpadding='6' cellspacing='0'>"
        "<tr><th>Feature</th><th>Test</th><th>Effect</th><th>p-value</th>"
        "<th>Model weight</th><th>Ref Mean</th><th>Cur Mean</th><th>Status</th></tr>"
        f"{rows_html}</table></body></html>\n"
    )
    return report_dict, html_doc


def _render_evidently_html(
    reference_df: pd.DataFrame, current_df: pd.DataFrame, features: list[str], html_path: str
) -> bool:
    """Optional rich HTML report via Evidently (visual only; never makes the decision)."""
    Report, DataDriftPreset, _, ColumnMapping = _load_evidently_components()
    if Report is None or DataDriftPreset is None:
        return False
    try:
        mapping = ColumnMapping(numerical_features=features) if ColumnMapping else None
        report = Report(metrics=[DataDriftPreset()])
        report.run(
            reference_data=reference_df[features],
            current_data=current_df[features],
            column_mapping=mapping,
        )
        report.save_html(html_path)
        return True
    except Exception as exc:
        print(f"[Monitoring] Notice: Evidently HTML report skipped ({exc})")
        return False


def _extract_drift_summary(report_dict: dict) -> dict:
    """Parse drift report dictionary into a compact summary with per-feature scores."""
    summary: dict = {
        "drift_share": 0.0,
        "dataset_drifted": False,
        "feature_drift": {},
        "feature_drift_scores": {},
    }
    try:
        for metric in report_dict.get("metrics", []):
            result = metric.get("result", {})
            if "share_of_drifted_columns" in result:
                summary["drift_share"] = float(result["share_of_drifted_columns"])
                summary["dataset_drifted"] = bool(result.get("dataset_drift", False))
                summary["weighted_drift_share"] = float(
                    result.get("weighted_drift_share", result["share_of_drifted_columns"])
                )
            drift_by_col = result.get("drift_by_columns", {})
            for col, col_result in drift_by_col.items():
                if col in FEATURE_COLS:
                    summary["feature_drift"][col] = bool(col_result.get("drift_detected", False))
                    raw_score = col_result.get("drift_score")
                    if raw_score is not None:
                        try:
                            summary["feature_drift_scores"][col] = round(float(raw_score), 6)
                        except (TypeError, ValueError):
                            pass
    except Exception as exc:
        print(f"[Monitoring] Warning: could not parse drift summary: {exc}")
    return summary


def _write_latest_summary(output_dir: str, payload: dict, save_to_db: bool = True) -> str:
    """Write standardized ``latest_drift_summary.json`` and mirror to Postgres if configured."""
    latest_path = os.path.join(output_dir, "latest_drift_summary.json")
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    if save_to_db:
        try:
            from src.storage import get_storage, is_postgres_configured

            if is_postgres_configured():
                get_storage().save_drift_snapshot(payload)
        except Exception as exc:
            print(f"[Monitoring] Notice: Postgres drift snapshot save skipped ({exc})")
    return latest_path


def _log_drift_to_mlflow(
    tag: str,
    drift_results: dict,
    model_drift: Optional[dict] = None,
) -> None:
    """Log drift artifacts to dedicated monitoring experiment without polluting baseline runs."""
    try:
        import mlflow
        from src.utils import setup_mlflow

        setup_mlflow(experiment_name=MONITORING_EXPERIMENT)
        with mlflow.start_run(run_name=f"drift_check_{tag}"):
            mlflow.set_tags(
                {
                    "phase": "phase_3_monitoring",
                    "kind": "data_and_model_drift" if model_drift else "data_drift",
                    "feature_set": "engineered_11",
                }
            )
            artifact_keys = (
                "html_path",
                "json_path",
                "classification_html_path",
                "latest_summary_path",
            )
            for key in artifact_keys:
                path = drift_results.get(key)
                if path and os.path.exists(path):
                    mlflow.log_artifact(path, artifact_path="drift_reports")

            metrics_payload = {
                "drift_share": float(drift_results.get("drift_share", 0.0)),
                "dataset_drifted": (
                    1.0 if drift_results.get("dataset_drifted", False) else 0.0
                ),
                "drifted_features_count": float(
                    sum(1 for v in drift_results.get("feature_drift", {}).values() if v)
                ),
            }
            if model_drift:
                metrics_payload.update(
                    {
                        "ref_f1_score": float(model_drift["reference_metrics"]["f1_score"]),
                        "cur_f1_score": float(model_drift["current_metrics"]["f1_score"]),
                        "f1_drop": float(model_drift["f1_drop"]),
                        "model_drift_detected": (
                            1.0 if model_drift.get("model_drift_detected", False) else 0.0
                        ),
                    }
                )
            mlflow.log_metrics(metrics_payload)
            print(
                f"[Monitoring] Drift artifacts logged to MLflow experiment "
                f"{MONITORING_EXPERIMENT!r}."
            )
    except Exception as exc:
        print(f"[Monitoring] Notice: MLflow artifact logging skipped ({exc})")


def compute_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    output_dir: str = os.path.join("reports", "drift"),
    tag: Optional[str] = None,
    log_to_mlflow: bool = False,
    _save_to_db: bool = True,
    feature_weights: Optional[dict[str, float]] = None,
    prediction_drift: Optional[dict] = None,
    summary_metadata: Optional[dict] = None,
) -> dict:
    """Generate a data-drift report across the 11 engineered features.

    ``summary_metadata`` (e.g. which population was analysed) is stored with the snapshot.
    """
    os.makedirs(output_dir, exist_ok=True)
    tag = tag or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    shared_features = [
        c for c in FEATURE_COLS if c in reference_df.columns and c in current_df.columns
    ]
    if not shared_features:
        raise ValueError(
            f"None of the 11 ENGINEERED_FEATURES were found in both DataFrames: {FEATURE_COLS}"
        )

    html_path = os.path.join(output_dir, f"drift_report_{tag}.html")
    json_path = os.path.join(output_dir, f"drift_report_{tag}.json")

    from src.drift_explain import MIN_RELIABLE_ROWS, model_importance_weights

    weights = feature_weights or model_importance_weights(shared_features)
    report_dict, html_doc = _scipy_drift_report(
        reference_df, current_df, shared_features, weights
    )
    engine = "scipy"
    html_engine = "evidently"
    if not _render_evidently_html(reference_df, current_df, shared_features, html_path):
        html_engine = "basic"
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_doc)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2, default=str)

    drift_results = _extract_drift_summary(report_dict)
    drifted_count = sum(1 for v in drift_results["feature_drift"].values() if v)
    drift_results["engine"] = engine
    drift_results["html_engine"] = html_engine
    drift_results["feature_weights"] = {k: round(v, 6) for k, v in weights.items()}
    drift_results["alarm_threshold"] = report_dict["metrics"][0]["result"]["drift_alarm_threshold"]
    drift_results["n_reference"] = int(len(reference_df))
    drift_results["n_current"] = int(len(current_df))
    drift_results["low_sample"] = bool(len(current_df) < MIN_RELIABLE_ROWS)
    drift_results["evaluated_features"] = shared_features
    drift_results["total_features_checked"] = len(shared_features)
    drift_results["drifted_features_count"] = drifted_count
    drift_results["html_path"] = html_path
    drift_results["json_path"] = json_path

    # Engine-independent KS stat / p-value, human-unit deltas, histograms & impact direction
    from src.drift_explain import build_feature_details

    feature_details = build_feature_details(
        reference_df, current_df, shared_features, drift_results["feature_drift"]
    )
    for col, d in feature_details.items():
        d["weight"] = round(float(weights.get(col, 0.0)), 4)
    drift_results["feature_details"] = feature_details
    drift_results["prediction_drift"] = prediction_drift

    summary_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tag": tag,
        "engine": engine,
        "drift_share": drift_results["drift_share"],
        "weighted_drift_share": drift_results.get("weighted_drift_share", 0.0),
        "alarm_threshold": drift_results["alarm_threshold"],
        "dataset_drifted": drift_results["dataset_drifted"],
        "n_reference": drift_results["n_reference"],
        "n_current": drift_results["n_current"],
        "low_sample": drift_results["low_sample"],
        "html_engine": html_engine,
        "prediction_drift": prediction_drift,
        **(summary_metadata or {}),
        "drifted_features_count": drifted_count,
        "total_features_checked": len(shared_features),
        "feature_drift": drift_results["feature_drift"],
        "feature_drift_scores": drift_results.get("feature_drift_scores", {}),
        "feature_details": feature_details,
        "html_path": html_path,
        "json_path": json_path,
        "model_drift": None,
    }
    drift_results["latest_summary_path"] = _write_latest_summary(
        output_dir, summary_payload, save_to_db=_save_to_db
    )

    print(f"[Monitoring] Engine: {engine} | Drift report written to {html_path}")
    print(
        f"[Monitoring] Drift share: {drift_results['drift_share']:.2%} of features, "
        f"{drift_results.get('weighted_drift_share', 0.0):.2%} of model weight "
        f"({len(shared_features)} engineered features checked)"
    )
    for feat, drifted in drift_results["feature_drift"].items():
        status = "DRIFTED" if drifted else "OK"
        print(f"  {feat:<25}: {status}")

    if log_to_mlflow:
        _log_drift_to_mlflow(tag, drift_results)

    return drift_results


def compute_classification_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    output_dir: str = os.path.join("reports", "drift"),
    tag: Optional[str] = None,
    prediction_col: str = "prediction",
) -> Optional[str]:
    """Generate an Evidently classification quality report when Evidently is installed."""
    os.makedirs(output_dir, exist_ok=True)
    tag = tag or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    Report, _, ClassificationPreset, ColumnMapping = _load_evidently_components()
    if Report is None or ClassificationPreset is None:
        print("[Monitoring] Evidently not installed; skipping HTML classification preset.")
        return None

    shared_features = [
        c for c in FEATURE_COLS if c in reference_df.columns and c in current_df.columns
    ]
    mapping = None
    if ColumnMapping is not None:
        try:
            mapping = ColumnMapping(
                target=TARGET_COL,
                prediction=prediction_col if prediction_col in reference_df.columns else None,
                numerical_features=shared_features,
            )
        except Exception:
            mapping = None

    try:
        report = Report(metrics=[ClassificationPreset()])
        report.run(reference_data=reference_df, current_data=current_df, column_mapping=mapping)

        html_path = os.path.join(output_dir, f"classification_report_{tag}.html")
        report.save_html(html_path)
        print(f"[Monitoring] Classification report written to {html_path}")
        return html_path
    except Exception as exc:
        print(f"[Monitoring] Warning: ClassificationPreset skipped ({exc})")
        return None


def _safe_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray
) -> dict:
    """Compute classification metrics safely even on small single-class manual windows."""
    if len(np.unique(y_true)) < 2:
        acc = float(np.mean(y_true == y_pred)) if len(y_true) else 0.0
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": 0.5,
            "pr_auc": float(np.mean(y_true)) if len(y_true) else 0.0,
            "r2_score": 0.0,
            "mcc": 0.0,
        }
    return classification_metrics(y_true, y_pred, y_score)


MIN_LABELS_PER_CLASS = 5


def _per_class_recall_drift(
    y_ref: np.ndarray,
    ref_pred: np.ndarray,
    y_cur: np.ndarray,
    cur_pred: np.ndarray,
    min_drop: float = 0.05,
    alpha: float = 0.05,
) -> dict:
    """Per-class recall comparison that is fair whatever the class mix of the live window."""
    from scipy.stats import binomtest

    per_class: dict[str, dict] = {}
    drifted = False
    for cls, name in ((0, "struggling"), (1, "on_track")):
        ref_mask, cur_mask = y_ref == cls, y_cur == cls
        n_ref, n_cur = int(ref_mask.sum()), int(cur_mask.sum())
        ref_rec = float(np.mean(ref_pred[ref_mask] == cls)) if n_ref else None
        cur_hits = int(np.sum(cur_pred[cur_mask] == cls))
        cur_rec = cur_hits / n_cur if n_cur else None
        entry: dict = {
            "n_reference": n_ref,
            "n_current": n_cur,
            "recall_reference": None if ref_rec is None else round(ref_rec, 4),
            "recall_current": None if cur_rec is None else round(cur_rec, 4),
            "evaluated": bool(n_cur >= MIN_LABELS_PER_CLASS and ref_rec is not None),
        }
        if entry["evaluated"]:
            p_val = float(
                binomtest(cur_hits, n_cur, min(max(ref_rec, 1e-6), 1 - 1e-6), "less").pvalue
            )
            drop = ref_rec - cur_rec
            entry["recall_drop"] = round(drop, 4)
            entry["p_value"] = round(p_val, 6)
            entry["drifted"] = bool(drop >= min_drop and p_val < alpha)
            drifted = drifted or entry["drifted"]
        per_class[name] = entry

    both = all(per_class[c]["evaluated"] for c in per_class)
    bal_ref = (
        round(float(np.mean([per_class[c]["recall_reference"] for c in per_class])), 4)
        if all(per_class[c]["recall_reference"] is not None for c in per_class)
        else None
    )
    bal_cur = (
        round(float(np.mean([per_class[c]["recall_current"] for c in per_class])), 4)
        if both
        else None
    )
    evaluated = [c for c in per_class if per_class[c]["evaluated"]]
    if not evaluated:
        basis = f"insufficient_labels (need >= {MIN_LABELS_PER_CLASS} labelled rows per class)"
    elif both:
        basis = "balanced (both classes evaluated)"
    else:
        basis = f"{evaluated[0]} recall only (other class has < {MIN_LABELS_PER_CLASS} labels)"
    return {
        "drifted": drifted,
        "per_class": per_class,
        "labels_sufficient": bool(evaluated),
        "decision_basis": basis,
        "balanced_accuracy_reference": bal_ref,
        "balanced_accuracy_current": bal_cur,
        "balanced_accuracy_drop": (
            round(bal_ref - bal_cur, 4) if bal_ref is not None and bal_cur is not None else None
        ),
    }


def evaluate_model_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    model_or_path,
    output_dir: str = os.path.join("reports", "drift"),
    tag: Optional[str] = None,
    f1_drop_threshold: float = 0.05,
) -> dict:
    """Compare model quality on reference vs current batches to detect model/concept drift."""
    os.makedirs(output_dir, exist_ok=True)
    tag = tag or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    model = joblib.load(model_or_path) if isinstance(model_or_path, (str, Path)) else model_or_path
    shared_features = [
        c for c in FEATURE_COLS if c in reference_df.columns and c in current_df.columns
    ]
    if TARGET_COL not in reference_df.columns or TARGET_COL not in current_df.columns:
        raise ValueError(f"Both reference and current datasets must contain '{TARGET_COL}'.")

    ref_valid = reference_df.copy()
    cur_valid = current_df.copy()
    ref_valid[TARGET_COL] = pd.to_numeric(ref_valid[TARGET_COL], errors="coerce")
    cur_valid[TARGET_COL] = pd.to_numeric(cur_valid[TARGET_COL], errors="coerce")
    ref_valid = ref_valid[ref_valid[TARGET_COL].isin([0, 1])].reset_index(drop=True)
    cur_valid = cur_valid[cur_valid[TARGET_COL].isin([0, 1])].reset_index(drop=True)
    if len(ref_valid) == 0 or len(cur_valid) == 0:
        raise ValueError(
            "Both reference and current datasets must have at least one labeled binary target row."
        )

    X_ref = ref_valid[shared_features].astype(float)
    y_ref = ref_valid[TARGET_COL].astype(int).to_numpy()
    X_cur = cur_valid[shared_features].astype(float)
    y_cur = cur_valid[TARGET_COL].astype(int).to_numpy()

    ref_pred = model.predict(X_ref)
    ref_score = positive_scores(model, X_ref)
    cur_pred = model.predict(X_cur)
    cur_score = positive_scores(model, X_cur)

    ref_metrics = _safe_classification_metrics(y_ref, ref_pred, ref_score)
    cur_metrics = _safe_classification_metrics(y_cur, cur_pred, cur_score)

    supports_proba = bool(hasattr(model, "predict_proba"))
    ref_risk = model_risk_diagnostics(
        ref_valid, y_ref, ref_pred, ref_score, is_probability=supports_proba
    )
    cur_risk = model_risk_diagnostics(
        cur_valid, y_cur, cur_pred, cur_score, is_probability=supports_proba
    )

    ref_c0_rec = ref_risk["struggling_student_class0"]["recall_specificity"]
    cur_c0_rec = cur_risk["struggling_student_class0"]["recall_specificity"]

    f1_drop = round(float(ref_metrics["f1_score"] - cur_metrics["f1_score"]), 6)
    acc_drop = round(float(ref_metrics["accuracy"] - cur_metrics["accuracy"]), 6)
    c0_recall_drop = round(float(ref_c0_rec - cur_c0_rec), 6)

    # Fair, class-mix-invariant performance check. F1 and accuracy swing with the share of
    # struggling students in a window (an all-struggling batch has F1 ~ 0 even when the
    # model is right), so the decision uses per-class recall: each class is judged only when
    # it has enough labelled rows, and a drop must be both practically large (>= threshold)
    # and statistically significant (one-sided binomial test vs the reference recall).
    perf = _per_class_recall_drift(y_ref, ref_pred, y_cur, cur_pred, f1_drop_threshold)
    model_drift_detected = bool(perf["drifted"])

    ref_with_pred = ref_valid.copy()
    cur_with_pred = cur_valid.copy()
    ref_with_pred["prediction"] = ref_pred
    cur_with_pred["prediction"] = cur_pred
    cls_html = compute_classification_report(
        ref_with_pred, cur_with_pred, output_dir=output_dir, tag=tag
    )

    result = {
        "model_drift_detected": model_drift_detected,
        "f1_drop_threshold": float(f1_drop_threshold),
        "f1_drop": f1_drop,
        "accuracy_drop": acc_drop,
        "class0_recall_drop": c0_recall_drop,
        "reference_metrics": {k: round(float(v), 6) for k, v in ref_metrics.items()},
        "current_metrics": {k: round(float(v), 6) for k, v in cur_metrics.items()},
        "reference_class0_recall": round(float(ref_c0_rec), 6),
        "current_class0_recall": round(float(cur_c0_rec), 6),
        "balanced_accuracy_reference": perf["balanced_accuracy_reference"],
        "balanced_accuracy_current": perf["balanced_accuracy_current"],
        "balanced_accuracy_drop": perf["balanced_accuracy_drop"],
        "per_class": perf["per_class"],
        "labels_sufficient": perf["labels_sufficient"],
        "decision_basis": perf["decision_basis"],
        "classification_html_path": cls_html,
    }

    print(
        f"[Monitoring] Model drift: {'DETECTED' if model_drift_detected else 'OK'} | "
        f"balanced acc {perf['balanced_accuracy_reference']} -> "
        f"{perf['balanced_accuracy_current']} | struggling recall {ref_c0_rec:.3f} -> "
        f"{cur_c0_rec:.3f} | basis: {perf['decision_basis']}"
    )
    return result


def run_full_monitoring(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    model_path: Optional[str] = None,
    output_dir: str = os.path.join("reports", "drift"),
    tag: Optional[str] = None,
    f1_drop_threshold: float = 0.05,
    log_to_mlflow: bool = False,
    alert: bool = True,
    summary_metadata: Optional[dict] = None,
) -> dict:
    """Run data drift and (optionally) model performance drift together.

    ``alert=False`` skips paging (e.g. post-retrain verification checks).
    """
    tag = tag or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    will_eval_model = bool(model_path and os.path.exists(model_path))
    from src.drift_explain import model_importance_weights

    prediction_drift = _prediction_drift_or_none(
        reference_df, current_df, model_path if will_eval_model else None
    )

    # Weight drift by what the *serving* model relies on (baseline importances otherwise)
    weights = model_importance_weights(
        [c for c in FEATURE_COLS if c in reference_df.columns and c in current_df.columns],
        model_path=model_path if will_eval_model else None,
    )
    drift_results = compute_drift_report(
        reference_df,
        current_df,
        output_dir=output_dir,
        tag=tag,
        log_to_mlflow=False,
        _save_to_db=not will_eval_model,
        feature_weights=weights,
        prediction_drift=prediction_drift,
        summary_metadata=summary_metadata,
    )

    model_drift = None
    if will_eval_model:
        try:
            model_drift = evaluate_model_drift(
                reference_df,
                current_df,
                model_path,
                output_dir=output_dir,
                tag=tag,
                f1_drop_threshold=f1_drop_threshold,
            )
        except ValueError as exc:
            print(f"[Monitoring] Notice: model drift check skipped ({exc})")
            model_drift = None
    if model_drift is not None:
        drift_results["model_drift"] = model_drift
        drift_results["classification_html_path"] = model_drift.get("classification_html_path")

        latest_path = drift_results["latest_summary_path"]
        with open(latest_path, "r", encoding="utf-8") as f:
            latest_payload = json.load(f)
        latest_payload["model_drift"] = model_drift
        _write_latest_summary(output_dir, latest_payload, save_to_db=True)
    elif will_eval_model:
        latest_path = drift_results["latest_summary_path"]
        with open(latest_path, "r", encoding="utf-8") as f:
            latest_payload = json.load(f)
        _write_latest_summary(output_dir, latest_payload, save_to_db=True)

    if log_to_mlflow:
        _log_drift_to_mlflow(tag, drift_results, model_drift=model_drift)

    if alert:
        _page_on_drift(drift_results, model_drift, tag)

    try:
        with open(drift_results["latest_summary_path"], "r", encoding="utf-8") as f:
            log_drift_check_to_mlflow(json.load(f))
    except Exception as exc:
        print(f"[Monitoring] Notice: drift run logging skipped ({exc})")

    return drift_results


def drift_mlflow_logging_enabled() -> bool:
    """Log each drift check to DagsHub only when credentials exist and not offline/CI."""
    if os.environ.get("MLFLOW_OFFLINE", "").strip() == "1":
        return False
    if os.environ.get("DRIFT_MLFLOW_LOGGING", "1").strip() == "0":
        return False
    return bool(
        os.environ.get("MLFLOW_TRACKING_USERNAME", "").strip()
        and os.environ.get("MLFLOW_TRACKING_PASSWORD", "").strip()
    )


def _log_drift_report_charts(client: Any, run_id: str, summary: dict) -> None:
    """Dark report page + per-feature distribution / trend charts (best effort)."""
    try:
        from src.drift_charts import distribution_svg, render_drift_report_html, trend_svg
        from src.interactive_charts import drift_page

        static = render_drift_report_html(summary)
        try:
            page = drift_page(summary)  # interactive (Plotly), Evidently-style
        except Exception as exc:
            print(f"[Monitoring] Interactive drift page skipped: {exc}")
            page = None
        if page or static:
            client.log_text(run_id, page or static, "drift/drift_report.html")
        if page and static:
            client.log_text(run_id, static, "drift/drift_report_static.html")
        for feat, d in (summary.get("feature_details") or {}).items():
            dist = distribution_svg(feat, d, "perc")
            if dist:
                client.log_text(run_id, dist, f"drift/distributions/{feat}.svg")
            trend = trend_svg(feat, d)
            if trend:
                client.log_text(run_id, trend, f"drift/trends/{feat}.svg")
    except Exception as exc:
        print(f"[Monitoring] Drift report charts skipped: {exc}")


def log_drift_check_to_mlflow(summary: dict, background: bool = True) -> Optional[threading.Thread]:
    """Record a drift check as an MLflow run in ``student_performance_monitoring``.

    Logs per-feature effect / p-value / drifted flags, the weighted and unweighted shares,
    model-drift metrics, the per-feature distribution chart (SVG, shown inline by DagsHub),
    and the JSON/HTML reports. Uses the thread-safe ``MlflowClient`` API off the request
    path; failures never affect the drift check itself.
    """
    if not drift_mlflow_logging_enabled():
        return None

    def _run() -> None:
        try:
            from mlflow.entities import Metric
            from mlflow.tracking import MlflowClient

            from src.comparison_svg import render_drift_svg
            from src.utils import DAGSHUB_MLFLOW_URI

            uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip() or DAGSHUB_MLFLOW_URI
            client = MlflowClient(tracking_uri=uri)
            exp = client.get_experiment_by_name(MONITORING_EXPERIMENT)
            exp_id = exp.experiment_id if exp else client.create_experiment(MONITORING_EXPERIMENT)
            md = summary.get("model_drift") or {}
            run = client.create_run(
                exp_id,
                run_name=f"drift_{summary.get('tag', 'check')}",
                tags={
                    "kind": "drift_check",
                    "check": str(summary.get("tag", "")),
                    "engine": str(summary.get("engine", "scipy")),
                    "dataset_drifted": str(bool(summary.get("dataset_drifted"))).lower(),
                    "model_drift_detected": str(bool(md.get("model_drift_detected"))).lower(),
                    "population": str(summary.get("population", "live_window")),
                },
            )
            rid = run.info.run_id
            now = int(datetime.now(timezone.utc).timestamp() * 1000)
            vals: dict[str, float] = {
                "drift_share": float(summary.get("drift_share", 0.0)),
                "weighted_drift_share": float(summary.get("weighted_drift_share", 0.0)),
                "drifted_features": float(summary.get("drifted_features_count", 0)),
                "dataset_drifted": 1.0 if summary.get("dataset_drifted") else 0.0,
                "n_current": float(summary.get("n_current", 0)),
                "n_reference": float(summary.get("n_reference", 0)),
            }
            if "excluded_non_real_rows" in summary:
                vals["real_attempts"] = float(summary.get("real_attempts", 0))
                vals["excluded_non_real_rows"] = float(summary["excluded_non_real_rows"])
            for feat, d in (summary.get("feature_details") or {}).items():
                vals[f"effect_{feat}"] = float(d.get("ks_stat", 0.0))
                vals[f"pvalue_{feat}"] = float(d.get("p_value", 1.0))
                vals[f"drifted_{feat}"] = 1.0 if d.get("drifted") else 0.0
            pdft = summary.get("prediction_drift") or {}
            if pdft:
                vals["prediction_drifted"] = 1.0 if pdft.get("drifted") else 0.0
                vals["prediction_score_effect"] = float(pdft.get("score_effect", 0.0))
                vals["intervention_rate_current"] = float(
                    pdft.get("intervention_rate_current", 0.0)
                )
                vals["intervention_rate_reference"] = float(
                    pdft.get("intervention_rate_reference", 0.0)
                )
            if md:
                vals["model_drift_detected"] = 1.0 if md.get("model_drift_detected") else 0.0
                vals["f1_drop"] = float(md.get("f1_drop", 0.0) or 0.0)
                cur_f1 = (md.get("current_metrics") or {}).get("f1_score")
                if cur_f1 is not None:
                    vals["live_f1_score"] = float(cur_f1)
            client.log_batch(rid, metrics=[Metric(k, v, now, 0) for k, v in vals.items()])
            svg = render_drift_svg(summary)
            if svg:
                client.log_text(rid, svg, "drift/feature_distributions.svg")
            _log_drift_report_charts(client, rid, summary)
            for key in ("html_path", "json_path"):
                path = summary.get(key)
                if path and os.path.exists(path):
                    client.log_artifact(rid, path, "drift/reports")
            client.set_terminated(rid)
        except Exception as exc:
            print(f"[Monitoring] Notice: DagsHub drift run skipped ({exc})")

    if not background:
        _run()
        return None
    thread = threading.Thread(target=_run, name="drift-mlflow-log", daemon=False)
    thread.start()
    return thread


def _prediction_drift_or_none(
    reference_df: pd.DataFrame, current_df: pd.DataFrame, model_path: Optional[str]
) -> Optional[dict]:
    """Label-free check: does the serving model score live students differently?"""
    from src.drift_explain import _BASELINE_MODEL, model_scores, prediction_drift_test

    path = Path(model_path) if model_path else _BASELINE_MODEL
    feats = [c for c in FEATURE_COLS if c in reference_df.columns and c in current_df.columns]
    if not path.exists() or len(feats) != len(FEATURE_COLS) or len(current_df) == 0:
        return None
    try:
        model = _cached_model(str(path))
        return prediction_drift_test(
            model_scores(model, reference_df, feats), model_scores(model, current_df, feats)
        )
    except Exception as exc:
        print(f"[Monitoring] Notice: prediction drift skipped ({exc})")
        return None


_model_cache: dict[str, tuple[float, object]] = {}


def _cached_model(path: str):
    mtime = os.path.getmtime(path)
    hit = _model_cache.get(path)
    if hit is None or hit[0] != mtime:
        _model_cache[path] = (mtime, joblib.load(path))
    return _model_cache[path][1]


DRIFT_ALERT_KEY = "pipeline_drift"


def _page_on_drift(drift_results: dict, model_drift: Optional[dict], tag: str) -> None:
    """Deduplicated drift paging: fire once per episode, escalate, then send one resolve."""
    try:
        from src.alerts import notify_alert, resolve_alert

        share = float(drift_results.get("drift_share", 0.0))
        n_drifted = int(drift_results.get("drifted_features_count", 0))
        is_data_drift = bool(drift_results.get("dataset_drifted", False))
        md = model_drift or {}
        is_model_drift = bool(md.get("model_drift_detected", False))
        scores = drift_results.get("feature_drift_scores") or {}
        flags = drift_results.get("feature_drift") or {}
        drifted = sorted(
            (f for f, hit in flags.items() if hit),
            key=lambda f: -float(scores.get(f, 0.0) or 0.0),
        )
        fields = {
            "Drift share": f"{share:.1%}",
            "Drifted features": f"{n_drifted}/{len(ENGINEERED_FEATURES)}",
            "Top drifted": ", ".join(drifted[:4]) or "—",
            "Check": tag,
        }
        if md:
            fields["F1 drop"] = f"{float(md.get('f1_drop', 0.0) or 0.0):+.3f}"

        if not (is_data_drift or is_model_drift):
            resolve_alert(
                DRIFT_ALERT_KEY,
                title="Drift on student performance pipeline",
                message=(
                    f"The latest check ({tag}) is back within tolerance: "
                    f"{n_drifted} of {len(ENGINEERED_FEATURES)} features drifted ({share:.0%})."
                ),
                fields={"Drift share": f"{share:.1%}", "Check": tag},
            )
            return

        if is_model_drift:
            title = "Model performance drift detected"
            message = (
                f"Live accuracy has degraded: F1 dropped {float(md.get('f1_drop', 0.0)):.3f} "
                f"versus the reference window, with {n_drifted} of "
                f"{len(ENGINEERED_FEATURES)} input features drifting ({share:.0%})."
            )
            action = (
                "Retrain now from the Drift & Retraining console (or wait for the scheduled "
                "job), then review the Shadow Challenger before promoting it."
            )
        else:
            title = "Input data drift detected"
            message = (
                f"{n_drifted} of {len(ENGINEERED_FEATURES)} engineered features ({share:.0%}) "
                "have shifted away from the training distribution. Model accuracy has not "
                "degraded measurably yet."
            )
            action = (
                "Check the per-feature KS scores in Grafana. If this cohort is the new "
                "normal, run a drift-gated retrain."
            )
        notify_alert(
            title=title,
            message=message,
            severity="critical" if is_model_drift else "warning",
            fields=fields,
            dedup_key=DRIFT_ALERT_KEY,
            action=action,
        )
    except Exception:
        pass


def _synthetic_11_feature_frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "log_opportunity": rng.uniform(0.69, 4.5, n),
            "attempt_count": rng.integers(1, 5, n).astype(float),
            "hint_count": rng.integers(0, 3, n).astype(float),
            "bottom_hint": rng.integers(0, 2, n).astype(float),
            "hint_ratio": rng.uniform(0.0, 1.0, n),
            "user_prev_acc": rng.uniform(0.3, 0.95, n),
            "problem_difficulty": rng.uniform(0.3, 0.9, n),
            "skill_difficulty": rng.uniform(0.4, 0.85, n),
            "is_skill_unmapped": rng.integers(0, 2, n).astype(float),
            "log_response_time": rng.uniform(7.5, 11.5, n),
            "is_rapid_guess": rng.integers(0, 2, n).astype(float),
            TARGET_COL: rng.integers(0, 2, n),
        }
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 11-feature data & model drift detection.")
    parser.add_argument("--ref", required=True, help="Path to reference (training) CSV")
    parser.add_argument("--cur", required=True, help="Path to current (incoming) CSV")
    parser.add_argument("--model", default=None, help="Optional path to trained .pkl model")
    parser.add_argument(
        "--output", default=os.path.join("reports", "drift"), help="Output directory"
    )
    parser.add_argument("--tag", default=None, help="Label appended to output filenames")
    parser.add_argument(
        "--f1-drop-threshold",
        type=float,
        default=0.05,
        help="F1 / Class-0 recall drop threshold to flag model drift (default: 0.05)",
    )
    parser.add_argument(
        "--log-mlflow",
        action="store_true",
        help="Log drift artifacts to the student_performance_monitoring MLflow experiment",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Explicitly disable MLflow drift logging (default)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if os.path.exists(args.ref) and os.path.exists(args.cur):
        ref_df = pd.read_csv(args.ref)
        cur_df = pd.read_csv(args.cur)
    else:
        print("[Monitoring] Reference/current CSVs missing; using synthetic 11-feature frames.")
        ref_df = _synthetic_11_feature_frame(200, seed=42)
        cur_df = _synthetic_11_feature_frame(100, seed=43)

    should_log = bool(args.log_mlflow and not args.no_mlflow)
    run_full_monitoring(
        ref_df,
        cur_df,
        model_path=args.model,
        output_dir=args.output,
        tag=args.tag,
        f1_drop_threshold=args.f1_drop_threshold,
        log_to_mlflow=should_log,
    )
