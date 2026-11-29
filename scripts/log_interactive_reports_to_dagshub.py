"""Add interactive (Plotly) dashboards and real Evidently reports to existing DagsHub runs.

New drift checks and retrains get interactive pages automatically. This script brings the
runs that already exist up to the same standard:

* ``model_selection_comparison``  -> ``interactive/model_comparison.html``
  (RF vs SVM vs LogReg on the held-out test set: metrics, ROC, PR, calibration, confusion
  matrices, score separation, feature importance). The existing PNG charts are kept.
* ``drift_demo_*_cohort`` runs     -> ``drift/drift_report.html`` (interactive) and, when
  Evidently is installed, ``evidently/data_drift_report.html`` and
  ``evidently/classification_report.html``, Evidently's own reports.
* the latest retrain runs          -> ``comparison/interactive_comparison.html``
  (champion = baseline v2 vs that run's candidate, on the test set and on a labelled
  simulated drifted cohort).

Evidently needs Python <= 3.12, so run it in a throwaway environment (no project changes)::

    set -a; . ./.env; set +a
    uv run --no-project --python 3.11 --with evidently --with "pandas<3" \\
        --with scikit-learn==1.9.1 --with scipy --with mlflow-skinny --with joblib \\
        --with pyyaml --with requests --with matplotlib \\
        python scripts/log_interactive_reports_to_dagshub.py
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["DATABASE_URL"] = ""  # never write to Supabase from this script

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from src.features import ENGINEERED_FEATURES, TARGET_COL  # noqa: E402
from src.interactive_charts import (  # noqa: E402
    drift_page,
    model_comparison_page,
    model_entry,
    rf_importances,
)
from src.utils import DAGSHUB_MLFLOW_URI  # noqa: E402

BASELINE, MONITORING = "student_performance_baseline", "student_performance_monitoring"
COHORTS = (("normal", 300), ("struggling", 200), ("drifted", 200))


def _run(client: MlflowClient, exp: str, name: str):
    e = client.get_experiment_by_name(exp)
    runs = client.search_runs([e.experiment_id], f"tags.mlflow.runName = '{name}'",
                              order_by=["start_time DESC"], max_results=1)
    return runs[0] if runs else None


def _url(run) -> str:
    return (f"{DAGSHUB_MLFLOW_URI}/#/experiments/{run.info.experiment_id}/runs/"
            f"{run.info.run_id}/artifacts")


def model_selection(client: MlflowClient) -> None:
    run = _run(client, BASELINE, "model_selection_comparison")
    if run is None:
        print("model_selection_comparison run not found; run log_model_selection_to_dagshub.py")
        return
    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    X, y = test[ENGINEERED_FEATURES], test[TARGET_COL].to_numpy()
    rf = joblib.load(ROOT / "models" / "baseline_model.pkl")
    models = [
        model_entry("Random Forest", rf, X, "#ed0400"),
        model_entry("SVM (RBF)", joblib.load(ROOT / "models" / "svm_model.pkl"), X, "#3d8bfd"),
        model_entry("Logistic Regression", joblib.load(ROOT / "models" / "logreg_baseline.pkl"),
                    X, "#2ecc71"),
    ]
    page = model_comparison_page(
        "Model selection: Random Forest vs SVM vs Logistic Regression",
        "All three DVC models scored on the same 20,000-row held-out test set.",
        [("Held-out test set", y, models)],
        importances=rf_importances(rf, ENGINEERED_FEATURES),
        note="<b>Winner: Random Forest.</b> Best F1, ROC-AUC and PR-AUC, the fewest correct "
             "students wrongly flagged, and honest probabilities for the intervention tiers.",
    )
    client.log_text(run.info.run_id, page, "interactive/model_comparison.html")
    print("model selection ->", _url(run))


def _evidently(
    reference: pd.DataFrame, current: pd.DataFrame, model, clf_reference: pd.DataFrame
) -> dict[str, str]:
    """Evidently's own HTML reports (data drift + classification), if Evidently is present.

    Data drift compares with the training sample (the drift reference); model quality uses
    held-out test rows as its reference so the baseline isn't flattered by training rows.
    """
    try:
        from src.monitoring import _load_evidently_components

        Report, DataDriftPreset, _, ColumnMapping = _load_evidently_components()
        try:
            from evidently.legacy.metric_preset import ClassificationPreset
        except Exception:
            from evidently.metric_preset import ClassificationPreset
    except Exception as exc:
        print(f"  Evidently unavailable ({exc}); skipping its reports")
        return {}
    if Report is None:
        print("  Evidently unavailable; skipping its reports")
        return {}
    cols = list(ENGINEERED_FEATURES)
    ref = clf_reference[cols + [TARGET_COL]].copy()
    cur = current[cols + [TARGET_COL]].copy()
    for df in (ref, cur):
        df["prediction"] = model.predict_proba(df[cols])[:, 1]
    out = {}
    drift = Report(metrics=[DataDriftPreset()])
    drift.run(reference_data=reference[cols], current_data=cur[cols])
    out["evidently/data_drift_report.html"] = drift.get_html()
    mapping = ColumnMapping(target=TARGET_COL, prediction="prediction", pos_label=1,
                            numerical_features=cols)
    clf = Report(metrics=[ClassificationPreset()])
    clf.run(reference_data=ref, current_data=cur, column_mapping=mapping)
    out["evidently/classification_report.html"] = clf.get_html()
    return out


def drift_demos(client: MlflowClient) -> None:
    from src.monitoring import run_full_monitoring
    from src.telemetry import generate_simulated_batch

    os.environ["DRIFT_MLFLOW_LOGGING"] = "0"  # we attach to the existing demo runs instead
    reference = pd.read_csv(ROOT / "data" / "processed" / "train.csv").sample(2000,
                                                                              random_state=42)
    model_path = ROOT / "models" / "baseline_model.pkl"
    model = joblib.load(model_path)
    test_ref = pd.read_csv(ROOT / "data" / "processed" / "test.csv").sample(
        2000, random_state=42
    )
    for i, (profile, count) in enumerate(COHORTS):
        run = _run(client, MONITORING, f"drift_demo_{profile}_cohort")
        if run is None:
            print(f"drift_demo_{profile}_cohort not found; run log_drift_demo_to_dagshub.py")
            continue
        current = generate_simulated_batch(profile, count, seed=100 + i)
        result = run_full_monitoring(
            reference_df=reference, current_df=current, model_path=str(model_path),
            output_dir=tempfile.mkdtemp(prefix="ireport_"), tag=f"demo_{profile}_cohort",
            log_to_mlflow=False, alert=False,
        )
        import json

        with open(result["latest_summary_path"], encoding="utf-8") as f:
            summary = json.load(f)
        client.log_text(run.info.run_id, drift_page(summary), "drift/drift_report.html")
        for path, html in _evidently(reference, current, model, test_ref).items():
            client.log_text(run.info.run_id, html, path)
        print(f"drift demo {profile} ->", _url(run))


def retrains(client: MlflowClient, n: int) -> None:
    import mlflow
    import mlflow.sklearn

    from src.retrain import interactive_comparison_html
    from src.telemetry import generate_simulated_batch

    mlflow.set_tracking_uri(DAGSHUB_MLFLOW_URI)
    exp = client.get_experiment_by_name(BASELINE)
    runs = client.search_runs([exp.experiment_id],
                              "tags.mlflow.runName LIKE 'random_forest_retrain_%'",
                              order_by=["start_time DESC"], max_results=n)
    champion = joblib.load(ROOT / "models" / "baseline_model.pkl")
    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    drifted = generate_simulated_batch("drifted", 600, seed=2024)
    for run in runs:
        try:
            candidate = mlflow.sklearn.load_model(f"runs:/{run.info.run_id}/model")
        except Exception as exc:
            print(f"{run.info.run_name}: no loadable model ({exc})")
            continue
        page = interactive_comparison_html(
            champion_model=champion,
            champion_version="random_forest_baseline_v2",
            candidate_model=candidate,
            candidate_label=run.info.run_name.replace("random_forest_", ""),
            datasets=[("Simulated drifted cohort (labelled, unseen)", drifted),
                      ("Original held-out test set", test)],
            note="Added after the run: the first tab is a labelled <b>simulated</b> drifted "
                 "cohort (the run's own live hold-out wasn't stored). New retrains attach this "
                 "page automatically with their real unseen live rows.",
        )
        if page:
            client.log_text(run.info.run_id, page, "comparison/interactive_comparison.html")
            print(f"retrain {run.info.run_name} ->", _url(run))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrains", type=int, default=3, help="latest N retrain runs to update")
    ap.add_argument("--only", choices=["selection", "drift", "retrains"], default=None)
    args = ap.parse_args()
    if not (os.environ.get("MLFLOW_TRACKING_USERNAME") and os.environ.get(
            "MLFLOW_TRACKING_PASSWORD")):
        print("Set MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD (e.g. from .env).")
        return 1
    client = MlflowClient(tracking_uri=DAGSHUB_MLFLOW_URI)
    if args.only in (None, "selection"):
        model_selection(client)
    if args.only in (None, "drift"):
        drift_demos(client)
    if args.only in (None, "retrains"):
        retrains(client, args.retrains)
    return 0


if __name__ == "__main__":
    sys.exit(main())
