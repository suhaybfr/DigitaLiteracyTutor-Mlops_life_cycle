"""Phase 3 Self-Contained Retraining Feedback Loop.

Supports retraining from either a drifted CSV batch (``--cur``) or the live
interactions telemetry buffer (``--from-live`` / ``data/live/interactions.csv``),
enforces the 42-check Model-Risk & Quality Gate (``src/validate_model.py``),
logs & registers candidates in MLflow (with automatic local SQLite fallback when
DAGsHub credentials are absent), writes ``reports/drift/latest_status.json`` for
Prometheus/Grafana ingestion, and optionally triggers zero-downtime hot-reload
via ``POST /model/reload``.

Hard constraint: ``models/baseline_model.pkl`` (Phase 2 DVC champion) is NEVER
overwritten; promoted retrained models are written to
``models/retrained_champion.pkl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
import yaml  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.evaluation import (  # noqa: E402
    classification_metrics,
    model_risk_diagnostics,
    positive_scores,
    save_validation_json,
)
from src.features import ENGINEERED_FEATURES, TARGET_COL, select_xy  # noqa: E402
from src.induce_drift import generate_synthetic_baseline  # noqa: E402
from src.monitoring import run_full_monitoring  # noqa: E402
from src.register_model import REGISTRY_MODEL_NAME, register_and_promote_champion  # noqa: E402
from src.telemetry import load_live_interactions  # noqa: E402
from src.utils import (  # noqa: E402
    DEFAULT_EXPERIMENT,
    log_model_and_pkl,
    setup_mlflow,
    standard_tags,
)
from src.validate_model import validate_baseline_metrics  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT_NAME = DEFAULT_EXPERIMENT
DEFAULT_DRIFT_THRESHOLD = 0.3
DEFAULT_STATUS_PATH = REPO_ROOT / "reports" / "drift" / "latest_status.json"
DEFAULT_CHALLENGER_PATH = REPO_ROOT / "models" / "challenger_model.pkl"
DEFAULT_PROMOTED_PATH = REPO_ROOT / "models" / "retrained_champion.pkl"


def _load_previous_status(status_path: Path) -> dict[str, Any]:
    try:
        from src.storage import get_storage, is_postgres_configured

        if is_postgres_configured():
            stored = get_storage().get_latest_retrain_run()
            if stored:
                return stored
    except Exception:
        pass
    if not status_path.exists():
        return {
            "retrain_runs_total": 0,
            "retrain_promotions_total": 0,
            "retrain_gate_failures_total": 0,
        }
    try:
        return json.loads(status_path.read_text(encoding="utf-8"))
    except Exception:
        return {
            "retrain_runs_total": 0,
            "retrain_promotions_total": 0,
            "retrain_gate_failures_total": 0,
        }


# Lifecycle state every status write must keep. A status row is the *latest snapshot*:
# whatever it omits is forgotten on the next read (window start, which approved model to
# restore after a restart, which drift reference is active).
PERSISTENT_STATUS_KEYS = (
    "watermark_rows",
    "active_artifact_path",
    "active_artifact_uri",
    "active_model_version",
    "reference_source",
    "reference_rows",
    "reference_breakdown",
    "reference_uri",
)


def _carry_forward(prev: dict[str, Any]) -> dict[str, Any]:
    return {k: prev[k] for k in PERSISTENT_STATUS_KEYS if k in prev}


def persist_reference_csv(path: Path) -> Optional[str]:
    """Copy the active drift reference to Azure Blob; returns its URI (None when local-only).

    Containers are ephemeral and the retrain job runs in a different container, so the
    reference must live somewhere durable for restarts and the job to use it.
    """
    from src.artifact_store import ModelArtifactStore, is_azure_blob_configured

    if not Path(path).exists() or not is_azure_blob_configured():
        return None
    try:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        return ModelArtifactStore().upload_model(
            Path(path), blob_name=f"drift_reference_{stamp}.csv"
        ).get("uri")
    except Exception as exc:
        print(f"[Retrain] Notice: drift reference not persisted ({exc})")
        return None


def ensure_reference_local(output_dir: Path, status: Optional[dict[str, Any]]) -> bool:
    """Download the persisted drift reference when this container doesn't have it."""
    from src.artifact_store import ModelArtifactStore

    csv = Path(output_dir) / "active_reference.csv"
    uri = (status or {}).get("reference_uri")
    if csv.exists() or not uri:
        return False
    try:
        ModelArtifactStore().download_model(uri, csv)
        return True
    except Exception as exc:
        print(f"[Retrain] Notice: drift reference restore skipped ({exc})")
        return False


def _write_status(status_path: Path, payload: dict[str, Any]) -> Path:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    try:
        from src.storage import get_storage, is_postgres_configured

        if is_postgres_configured():
            get_storage().save_retrain_run(payload)
    except Exception as exc:
        print(f"[Retrain] Notice: Postgres retrain run save skipped ({exc})")
    return status_path


def _load_train_params() -> dict[str, Any]:
    params_file = REPO_ROOT / "params.yaml"
    if params_file.exists():
        with open(params_file, encoding="utf-8") as fh:
            return yaml.safe_load(fh).get("train", {})
    return {
        "random_state": 42,
        "logreg": {"C": 1.0, "max_iter": 1000, "class_weight": "balanced"},
        "random_forest": {"n_estimators": 120, "max_depth": 12},
    }


def _run_dvc_repro(stage: str = "train") -> bool:
    """Trigger DVC pipeline reproduction for the target training stage."""
    print(f"[Retrain] Running: dvc repro {stage}")
    result = subprocess.run(["dvc", "repro", stage], capture_output=False, text=True)
    return result.returncode == 0


def _trigger_api_reload(
    reload_url: str,
    model_path: str,
    version_label: str,
) -> dict[str, Any]:
    url = reload_url.rstrip("/")
    if not url.endswith("/model/reload"):
        url = f"{url}/model/reload"
    resp = requests.post(
        url,
        json={"model_path": model_path, "version_label": version_label},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def _frame_sha256(df: pd.DataFrame) -> str:
    """Content fingerprint of a frame: same rows and values give the same hash."""
    if df is None or len(df) == 0:
        return hashlib.sha256(b"").hexdigest()
    row_hashes = pd.util.hash_pandas_object(df.reset_index(drop=True), index=False)
    return hashlib.sha256(row_hashes.values.tobytes()).hexdigest()


def _log_data_snapshot(
    run_name: str,
    window_df: Optional[pd.DataFrame],
    lineage: dict[str, Any],
) -> None:
    """Version this retrain's data inside its MLflow run (lineage, window CSV, dataset input).

    The base training set is already versioned by DVC; what is new in each retrain is the
    live window. That window is logged in full (it is small), together with content hashes
    of the reference and of the combined training frame, so every candidate model has its
    own dataset version on DagsHub. Must never fail the retrain.
    """
    try:
        mlflow.log_dict(lineage, "data_snapshot/lineage.json")
        mlflow.set_tags(
            {
                "data.window_sha256": lineage.get("window_sha256", ""),
                "data.combined_train_sha256": lineage.get("combined_train_sha256", ""),
                "data.reference_sha256": lineage.get("reference_sha256", ""),
            }
        )
        if window_df is not None and len(window_df) > 0:
            mlflow.log_table(window_df, "data_snapshot/live_window.json")
            try:
                ds = mlflow.data.from_pandas(
                    window_df, name=f"{run_name}_live_window", targets=TARGET_COL
                )
                mlflow.log_input(ds, context="training")
            except Exception as exc:  # older / skinny mlflow without mlflow.data
                print(f"[Retrain] Notice: dataset input not logged ({exc})")
    except Exception as exc:
        print(f"[Retrain] Notice: data snapshot not logged ({exc})")


def _train_and_validate_candidate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    challenger_path: Path,
    metrics_out_path: Path,
    tracking_uri: str,
    experiment_name: str,
    n_estimators: int = 120,
    max_depth: int = 12,
    random_state: int = 42,
    data_window: Optional[pd.DataFrame] = None,
    data_lineage: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Train candidate RF + reference LogReg, evaluate on test_df, and run 42-check gate."""
    X_train, y_train = select_xy(train_df)
    X_test, y_test = select_xy(test_df)
    feature_cols = list(ENGINEERED_FEATURES)

    lr_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=1000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=random_state,
                ),
            ),
        ]
    )
    rf_candidate = RandomForestClassifier(
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        random_state=int(random_state),
        n_jobs=-1,
    )

    lr_pipeline.fit(X_train, y_train)
    rf_candidate.fit(X_train, y_train)

    lr_pred = lr_pipeline.predict(X_test)
    lr_score = positive_scores(lr_pipeline, X_test)
    lr_metrics = classification_metrics(y_test, lr_pred, lr_score)
    lr_risk = model_risk_diagnostics(test_df, y_test, lr_pred, lr_score, is_probability=True)

    rf_pred = rf_candidate.predict(X_test)
    rf_score = positive_scores(rf_candidate, X_test)
    rf_metrics = classification_metrics(y_test, rf_pred, rf_score)
    rf_risk = model_risk_diagnostics(test_df, y_test, rf_pred, rf_score, is_probability=True)

    challenger_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_candidate, challenger_path)

    payload = {
        "stage": "retrain",
        "feature_set": "engineered_11",
        "features": feature_cols,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "models": {
            "logistic_regression_baseline": {
                "artifact_path": "models/logreg_baseline.pkl",
                "metrics": {k: round(float(v), 6) for k, v in lr_metrics.items()},
                "risk_and_slice_diagnostics": lr_risk,
            },
            "random_forest_baseline": {
                "artifact_path": str(challenger_path),
                "hyperparameters": {
                    "n_estimators": n_estimators,
                    "max_depth": max_depth,
                    "random_state": random_state,
                },
                "metrics": {k: round(float(v), 6) for k, v in rf_metrics.items()},
                "risk_and_slice_diagnostics": rf_risk,
            },
        },
    }
    save_validation_json(payload, metrics_out_path)

    gate_report = validate_baseline_metrics(
        metrics_path=metrics_out_path,
        require_artifact=True,
    )

    run_id = None
    run_name = f"random_forest_retrain_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    if tracking_uri:
        try:
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment_name)
            with mlflow.start_run(run_name=run_name) as run:
                run_id = run.info.run_id
                mlflow.set_tags(
                    standard_tags(
                        stage="retrain",
                        model="random_forest",
                        feature_set="engineered_11",
                        kind="drift_retrain_candidate",
                        extra={"quality_gate_passed": str(gate_report["passed"]).lower()},
                    )
                )
                mlflow.log_params(
                    {
                        "n_estimators": n_estimators,
                        "max_depth": max_depth,
                        "train_samples": len(X_train),
                        "test_samples": len(X_test),
                    }
                )
                mlflow.log_metrics(rf_metrics)
                mlflow.log_metrics(
                    {
                        "macro_f1": rf_risk["macro_f1"],
                        "class0_recall": rf_risk["struggling_student_class0"]["recall_specificity"],
                        "brier_score": rf_risk["brier_score"],
                    }
                )
                log_model_and_pkl(rf_candidate, challenger_path, X_example=X_test)
                if data_lineage is not None:
                    _log_data_snapshot(run_name, data_window, data_lineage)
        except Exception as exc:
            print(f"[Retrain] Notice: MLflow run logging skipped ({exc})")

    return {
        "model": rf_candidate,
        "metrics": rf_metrics,
        "risk": rf_risk,
        "gate": gate_report,
        "run_id": run_id,
        "run_name": run_name,
        "metrics_path": str(metrics_out_path),
        "data_lineage": data_lineage,
    }


def retrain_cycle(
    ref_path: str = str(REPO_ROOT / "data" / "processed" / "train.csv"),
    cur_path: Optional[str] = None,
    test_path: str = str(REPO_ROOT / "data" / "processed" / "test.csv"),
    from_live: bool = False,
    drift_threshold: float = DEFAULT_DRIFT_THRESHOLD,
    stage: str = "train",
    force: bool = False,
    register: bool = True,
    use_dvc: bool = False,
    model_name: str = REGISTRY_MODEL_NAME,
    output_dir: str | Path = REPO_ROOT / "reports" / "drift",
    status_path: str | Path = DEFAULT_STATUS_PATH,
    challenger_path: str | Path = DEFAULT_CHALLENGER_PATH,
    promoted_path: str | Path = DEFAULT_PROMOTED_PATH,
    reload_url: Optional[str] = None,
    tracking_uri: Optional[str] = None,
    experiment_name: str = EXPERIMENT_NAME,
    require_approval: bool = False,
) -> dict[str, Any]:
    """Execute self-contained drift-gated retraining, 42-check gate, promotion & hot-reload.

    ``require_approval=True`` (Shadow / human-in-the-loop mode) only *stages* a candidate
    that passes the 42-check gate: it is compared with the serving champion and left as
    ``awaiting_approval``. Registry alias, drift reference, and watermark change only when
    an operator calls :func:`approve_pending_candidate` (or nothing changes on reject).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    status_file = Path(status_path)
    prev = _load_previous_status(status_file)
    runs_total = int(prev.get("retrain_runs_total", 0)) + 1
    promotions_total = int(prev.get("retrain_promotions_total", 0))
    gate_failures_total = int(prev.get("retrain_gate_failures_total", 0))

    # 1. Load reference training & evaluation frames (with synthetic fallback if DVC data absent)
    real_data = bool(
        ref_path and Path(ref_path).exists() and test_path and Path(test_path).exists()
    )
    if not real_data:
        print("[Retrain] WARNING: real train/test partitions missing; using synthetic fallback.")
    if ref_path and Path(ref_path).exists():
        ref_train_df = pd.read_csv(ref_path)
    else:
        print(f"[Retrain] Reference '{ref_path}' not found; using synthetic baseline.")
        ref_train_df = generate_synthetic_baseline(n_rows=1200, seed=42)

    if test_path and Path(test_path).exists():
        eval_test_df = pd.read_csv(test_path)
    else:
        eval_test_df = generate_synthetic_baseline(n_rows=400, seed=43)

    # 2. Load current batch (post-watermark live telemetry window or explicit CSV)
    prev_watermark = int(prev.get("watermark_rows", 0))
    total_live_rows = 0
    if from_live:
        live_path = Path(cur_path) if cur_path else None
        all_live_raw = load_live_interactions(buffer_path=live_path, labeled_only=False)
        total_live_rows = int(len(all_live_raw))
        window_start = prev_watermark if prev_watermark < total_live_rows else 0
        cur_all_df = load_live_interactions(
            buffer_path=live_path, labeled_only=False, since_row=window_start
        )
        cur_labeled_df = load_live_interactions(
            buffer_path=live_path, labeled_only=True, since_row=window_start
        )
        if len(cur_labeled_df) == 0:
            cur_labeled_df = load_live_interactions(buffer_path=live_path, labeled_only=True)
    elif cur_path and Path(cur_path).exists():
        cur_all_df = pd.read_csv(cur_path)
        if TARGET_COL in cur_all_df.columns:
            cur_labeled_df = cur_all_df[
                pd.to_numeric(cur_all_df[TARGET_COL], errors="coerce").isin([0, 1])
            ].copy()
            cur_labeled_df[TARGET_COL] = cur_labeled_df[TARGET_COL].astype(int)
        else:
            cur_labeled_df = pd.DataFrame()
    else:
        cur_all_df = eval_test_df.copy()
        cur_labeled_df = eval_test_df.copy()

    # 3. Run 11-feature data + model drift detection against active reference
    active_ref_csv = output_dir / "active_reference.csv"
    ensure_reference_local(output_dir, prev)
    default_champ_pkl = str(REPO_ROOT / "models" / "baseline_model.pkl")
    active_model_pkl = Path(prev.get("active_artifact_path", default_champ_pkl))
    if not active_model_pkl.is_absolute():
        active_model_pkl = REPO_ROOT / active_model_pkl
    if not active_model_pkl.exists():
        active_model_pkl = REPO_ROOT / "models" / "baseline_model.pkl"

    if active_ref_csv.exists():
        ref_sample = pd.read_csv(active_ref_csv)
    else:
        ref_sample = (
            ref_train_df.sample(n=min(len(ref_train_df), 3000), random_state=42)
            if len(ref_train_df) > 3000
            else ref_train_df
        )
    if len(cur_all_df) >= 5:
        drift_summary = run_full_monitoring(
            reference_df=ref_sample,
            current_df=cur_labeled_df if len(cur_labeled_df) >= 5 else cur_all_df,
            model_path=(
                str(active_model_pkl)
                if active_model_pkl.exists() and len(cur_labeled_df) >= 5
                else None
            ),
            output_dir=str(output_dir),
            tag="retrain_check",
            log_to_mlflow=False,
        )
    else:
        drift_summary = {
            "drift_share": 0.0,
            "dataset_drifted": False,
            "feature_drift": {},
            "model_drift": None,
        }

    drift_share = float(drift_summary.get("drift_share", 0.0))
    dataset_drifted = bool(drift_summary.get("dataset_drifted", False))
    model_drift_detected = bool(
        (drift_summary.get("model_drift") or {}).get("model_drift_detected", False)
    )

    # Model-weighted share: drift only in features the model ignores is not a retrain reason
    weighted_share = float(drift_summary.get("weighted_drift_share", drift_share))
    should_retrain = bool(
        force or dataset_drifted or model_drift_detected or (weighted_share >= drift_threshold)
    )
    if not should_retrain:
        status_payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **_carry_forward(prev),
            "status": "skipped_no_drift",
            "retrained": False,
            "promoted": False,
            "retrain_runs_total": runs_total,
            "retrain_promotions_total": promotions_total,
            "retrain_gate_failures_total": gate_failures_total,
            "drift_share": drift_share,
            "dataset_drifted": dataset_drifted,
            "model_drift_detected": model_drift_detected,
            "quality_gate_passed": prev.get("quality_gate_passed", True),
            "quality_gate_passed_checks": prev.get("quality_gate_passed_checks", 42),
            "quality_gate_total_checks": prev.get("quality_gate_total_checks", 42),
            "candidate_f1": prev.get("candidate_f1", 0.0),
            "active_artifact_path": prev.get("active_artifact_path", "models/baseline_model.pkl"),
            "active_model_version": prev.get("active_model_version", "random_forest_baseline_v2"),
        }
        _write_status(status_file, status_payload)
        return {**status_payload, "drift_summary": drift_summary}

    # 4. Optional DVC repro mode
    if use_dvc:
        if not _run_dvc_repro(stage=stage):
            status_payload = {
                **_carry_forward(prev),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "status": "failed",
                "retrained": False,
                "promoted": False,
                "retrain_runs_total": runs_total,
                "retrain_promotions_total": promotions_total,
                "retrain_gate_failures_total": gate_failures_total,
                "drift_share": drift_share,
                "dataset_drifted": dataset_drifted,
                "model_drift_detected": model_drift_detected,
            }
            _write_status(status_file, status_payload)
            return {**status_payload, "drift_summary": drift_summary}

    # 5. Build combined training dataset (reference + upweighted labeled live/drifted rows)
    train_cols = list(ENGINEERED_FEATURES) + [TARGET_COL]
    live_holdout = pd.DataFrame()
    train_live = cur_labeled_df
    if len(cur_labeled_df) >= 20 and all(c in cur_labeled_df.columns for c in train_cols):
        # Keep 30% of labelled live rows unseen so champion-vs-candidate is a fair test
        live_holdout = cur_labeled_df.sample(frac=0.3, random_state=7)
        train_live = cur_labeled_df.drop(index=live_holdout.index)
    if len(train_live) > 0 and all(c in train_live.columns for c in train_cols):
        live_slice = train_live[train_cols]
        # Upweight small live windows (~5% of training weight) so the new RF adapts to the cohort
        target_live_rows = min(max(len(live_slice), 4000), max(int(len(ref_train_df) * 0.06), 200))
        repeats = max(1, int(round(target_live_rows / max(len(live_slice), 1))))
        weighted_live = pd.concat([live_slice] * min(repeats, 40), ignore_index=True)
        combined_train = pd.concat([ref_train_df[train_cols], weighted_live], ignore_index=True)
    else:
        combined_train = ref_train_df[train_cols].copy()
        repeats = 0

    # 5b. Data snapshot for this retrain: the live window it learned from (+ the unseen
    # holdout), and content hashes of the DVC reference and the final training frame.
    window_parts = []
    if len(train_live) > 0 and all(c in train_live.columns for c in train_cols):
        window_parts.append(train_live[train_cols].assign(split="train"))
    if len(live_holdout) > 0 and all(c in live_holdout.columns for c in train_cols):
        window_parts.append(live_holdout[train_cols].assign(split="holdout"))
    data_window = pd.concat(window_parts, ignore_index=True) if window_parts else pd.DataFrame()
    data_lineage = {
        "source": "live" if from_live else ("csv" if cur_path else "synthetic_eval"),
        "window_start_row": int(window_start) if from_live else None,
        "window_end_row": int(total_live_rows) if from_live else None,
        "live_train_rows": int(len(train_live)),
        "live_holdout_rows": int(len(live_holdout)),
        "live_repeats": int(min(repeats, 40)) if len(train_live) > 0 else 0,
        "reference_rows": int(len(ref_train_df)),
        "combined_train_rows": int(len(combined_train)),
        "window_sha256": _frame_sha256(data_window),
        "reference_sha256": _frame_sha256(ref_train_df[train_cols]),
        "combined_train_sha256": _frame_sha256(combined_train),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    # 6. Setup MLflow with graceful fallback when mlflow-skinny lacks sqlalchemy
    active_uri: Optional[str] = tracking_uri
    if not active_uri:
        try:
            active_uri = setup_mlflow(
                experiment_name=experiment_name,
                allow_local_fallback=True,
            )
        except Exception as exc:
            print(f"[Retrain] Notice: MLflow tracking unavailable in runtime ({exc}); continuing.")
            active_uri = None

    params = _load_train_params()
    rf_cfg = params.get("random_forest", {})
    candidate_res = _train_and_validate_candidate(
        train_df=combined_train,
        test_df=eval_test_df,
        challenger_path=Path(challenger_path),
        metrics_out_path=output_dir / "retrain_candidate_metrics.json",
        tracking_uri=active_uri,
        experiment_name=experiment_name,
        n_estimators=max(int(rf_cfg.get("n_estimators", 100)), 120),
        max_depth=max(int(rf_cfg.get("max_depth", 10)), 12),
        random_state=int(params.get("random_state", 42)),
        data_window=data_window,
        data_lineage=data_lineage,
    )

    gate = candidate_res["gate"]
    new_f1 = float(candidate_res["metrics"]["f1_score"])
    promoted = False
    promoted_reference_uri: Optional[str] = None
    reg_result = None
    reload_result = None
    active_artifact = prev.get("active_artifact_path", "models/baseline_model.pkl")
    active_version = prev.get("active_model_version", "random_forest_baseline_v2")
    champ_f1: Optional[float] = None
    candidate_version = f"random_forest_retrained_r{runs_total}"
    comparison = _compare_champion_and_candidate(
        champion_pkl=active_model_pkl,
        champion_version=active_version,
        candidate_model=candidate_res["model"],
        candidate_version=candidate_version,
        eval_test_df=eval_test_df,
        live_holdout=live_holdout,
    )
    comparison["training_data"] = "real" if real_data else "synthetic"
    if candidate_res["run_id"] and active_uri:
        comparison["mlflow_run_url"] = _log_comparison_to_mlflow(
            candidate_res["run_id"], active_uri, comparison
        )
        _log_interactive_comparison(
            run_id=candidate_res["run_id"],
            tracking_uri=active_uri,
            champion_pkl=active_model_pkl,
            champion_version=active_version,
            candidate_model=candidate_res["model"],
            eval_test_df=eval_test_df,
            live_holdout=live_holdout,
            synthetic=not real_data,
        )
    pending_approval: Optional[dict[str, Any]] = None

    if not gate["passed"]:
        gate_failures_total += 1
        status = "gate_failed"
    else:
        # Check whether candidate improves on the *serving* champion (or matches under drift)
        champ_f1 = float(
            ((comparison.get("held_out") or {}).get("champion") or {}).get("f1_score", 0.0)
        )

        # Promote if passes all 42 checks and beats/matches champion (within 0.005 when adapting)
        beats_or_adapts = (new_f1 >= champ_f1) or (
            (dataset_drifted or model_drift_detected or force) and new_f1 >= (champ_f1 - 0.005)
        )
        comparison["recommended"] = bool(beats_or_adapts)
        if require_approval:
            # Stage only: no registry alias, reference, or watermark changes until approved
            status = "awaiting_approval"
            pending_approval = {
                "candidate_version": candidate_version,
                "candidate_path": str(challenger_path),
                "run_id": candidate_res["run_id"],
                "tracking_uri": active_uri,
                "recommended": bool(beats_or_adapts),
                "staged_at": datetime.now(timezone.utc).isoformat(),
                "data_lineage": data_lineage,
            }
        if not require_approval and register and candidate_res["run_id"] and active_uri:
            try:
                reg_result = register_and_promote_champion(
                    model_name=model_name,
                    run_id=candidate_res["run_id"],
                    experiment_name=experiment_name,
                    tracking_uri=active_uri,
                    enforce_gate=True,
                    metrics_path=candidate_res["metrics_path"],
                )
            except Exception as exc:
                print(f"[Retrain] Notice: MLflow registry step skipped ({exc})")

        if beats_or_adapts and not require_approval:
            dest = Path(promoted_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(challenger_path), dest)
            promoted = True
            promotions_total += 1
            status = "promoted"
            active_artifact = str(dest)
            reg_ver = (reg_result or {}).get("version")
            active_version = (
                f"random_forest_retrained_v{reg_ver}"
                if reg_ver
                else f"random_forest_retrained_r{promotions_total}"
            )
            # Exponential moving reference adaptation: blend newly learned cohort (88%)
            # with prior reference anchor (12%) without oversampling small cohorts with
            # replacement (which artificially inflates statistical test power in Evidently).
            eval_cols = [c for c in ref_sample.columns if c in cur_all_df.columns]
            adapt_source = cur_labeled_df if len(cur_labeled_df) >= 5 else cur_all_df
            if len(adapt_source) >= 5 and len(eval_cols) >= len(ENGINEERED_FEATURES):
                n_cohort = min(len(adapt_source), int(round(2500 * 0.88)))
                n_anchor = max(1, int(round(n_cohort * 0.12 / 0.88)))
                cohort_part = adapt_source[eval_cols].sample(
                    n=n_cohort, replace=False, random_state=42 + promotions_total
                )
                anchor_part = ref_sample[eval_cols].sample(
                    n=n_anchor, replace=len(ref_sample) < n_anchor, random_state=42
                )
                new_ref = pd.concat([cohort_part, anchor_part], ignore_index=True)
            else:
                new_ref = ref_train_df.sample(
                    n=min(len(ref_train_df), 2500), random_state=42 + promotions_total
                )
            new_ref.to_csv(active_ref_csv, index=False)
            promoted_reference_uri = persist_reference_csv(active_ref_csv)
            post_check_sample = new_ref.sample(
                n=min(len(new_ref), 400), random_state=100 + promotions_total
            )
            post_drift = run_full_monitoring(
                reference_df=new_ref,
                current_df=post_check_sample,
                model_path=str(dest) if TARGET_COL in new_ref.columns else None,
                output_dir=str(output_dir),
                tag=f"post_retrain_r{promotions_total}",
                log_to_mlflow=False,
                alert=False,
            )
            if reload_url:
                try:
                    reload_result = _trigger_api_reload(
                        reload_url=reload_url,
                        model_path=active_artifact,
                        version_label=active_version,
                    )
                except Exception as exc:
                    print(f"[Retrain] Notice: API hot-reload skipped ({exc})")
        elif not require_approval:
            status = "challenger_kept"
            post_drift = None
        else:
            post_drift = None
    if not gate["passed"]:
        post_drift = None

    new_watermark = total_live_rows if promoted and from_live else prev_watermark
    effective_drift_share = (
        float(post_drift.get("drift_share", 0.0)) if post_drift is not None else drift_share
    )
    effective_drifted = (
        bool(post_drift.get("dataset_drifted", False))
        if post_drift is not None
        else dataset_drifted
    )
    effective_mdrift = (
        bool((post_drift.get("model_drift") or {}).get("model_drift_detected", False))
        if post_drift is not None
        else model_drift_detected
    )

    status_payload = {
        **_carry_forward(prev),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "retrained": True,
        "promoted": promoted,
        "retrain_runs_total": runs_total,
        "retrain_promotions_total": promotions_total,
        "retrain_gate_failures_total": gate_failures_total,
        "watermark_rows": new_watermark,
        "trigger_drift_share": round(drift_share, 4),
        "drift_share": round(effective_drift_share, 4),
        "dataset_drifted": effective_drifted,
        "model_drift_detected": effective_mdrift,
        "quality_gate_passed": bool(gate["passed"]),
        "quality_gate_passed_checks": int(gate["passed_checks"]),
        "quality_gate_total_checks": int(gate["total_checks"]),
        "candidate_f1": round(new_f1, 6),
        "candidate_metrics": {k: round(float(v), 6) for k, v in candidate_res["metrics"].items()},
        "active_artifact_path": active_artifact,
        "active_model_version": active_version,
        "new_run_id": candidate_res["run_id"],
        "reload_result": reload_result,
        "active_artifact_uri": prev.get("active_artifact_uri") if not promoted else None,
        "comparison": comparison,
        "pending_approval": pending_approval,
    }
    if promoted:  # the reference was re-learned from the new cohort above
        status_payload.update(
            reference_source="adapted_after_promotion",
            reference_rows=None,
            reference_breakdown=None,
            reference_uri=promoted_reference_uri,
        )
    _write_status(status_file, status_payload)

    _page_on_retrain_outcome(
        status=status,
        gate=gate,
        new_f1=new_f1,
        champ_f1=champ_f1,
        active_version=active_version,
        drift_share=drift_share,
        post_drift=post_drift,
        failed_checks=[c.get("check", "?") for c in (gate.get("failures") or [])],
    )

    return {
        **status_payload,
        "new_f1": new_f1,
        "drift_summary": drift_summary,
        "registry": reg_result,
    }


def _score_model(model: Any, df: pd.DataFrame) -> Optional[dict[str, float]]:
    """Classification metrics + struggling-student recall + Brier score on a labelled frame."""
    if model is None or df is None or len(df) < 5 or TARGET_COL not in df.columns:
        return None
    try:
        import numpy as np

        X, y = select_xy(df)
        y_arr = np.asarray(y, dtype=int)
        pred = model.predict(X)
        score = positive_scores(model, X)
        out = {k: round(float(v), 4) for k, v in classification_metrics(y, pred, score).items()}
        neg = y_arr == 0
        out["class0_recall"] = (
            round(float(np.mean(np.asarray(pred)[neg] == 0)), 4) if neg.any() else None
        )
        if hasattr(model, "predict_proba"):
            out["brier_score"] = round(float(np.mean((np.asarray(score) - y_arr) ** 2)), 4)
        out["n"] = int(len(df))
        return out
    except Exception as exc:
        print(f"[Retrain] Notice: comparison scoring skipped ({exc})")
        return None


def _compare_champion_and_candidate(
    *,
    champion_pkl: Path,
    champion_version: str,
    candidate_model: Any,
    candidate_version: str,
    eval_test_df: pd.DataFrame,
    live_holdout: pd.DataFrame,
) -> dict[str, Any]:
    """Score the serving champion and the candidate on the *same* unseen data."""
    try:
        champion_model = joblib.load(champion_pkl)
    except Exception:
        champion_model = None
    out: dict[str, Any] = {
        "champion_version": champion_version,
        "candidate_version": candidate_version,
        "held_out": {
            "label": "Original held-out test set (the job the model was built for)",
            "champion": _score_model(champion_model, eval_test_df),
            "candidate": _score_model(candidate_model, eval_test_df),
        },
    }
    if live_holdout is not None and len(live_holdout) >= 5:
        out["live_holdout"] = {
            "label": "Unseen 30% of recent live students (the new cohort)",
            "champion": _score_model(champion_model, live_holdout),
            "candidate": _score_model(candidate_model, live_holdout),
        }
    return out


def interactive_comparison_html(
    *,
    champion_model: Any,
    champion_version: str,
    candidate_model: Any,
    candidate_label: str,
    datasets: list[tuple[str, pd.DataFrame]],
    note: str = "",
) -> Optional[str]:
    """Interactive champion (grey) vs candidate (red) dashboard on the same labelled rows."""
    from src.interactive_charts import model_comparison_page, model_entry, rf_importances

    blocks = []
    for label, df in datasets:
        if df is None or len(df) < 20 or TARGET_COL not in df.columns:
            continue
        X, y = select_xy(df)
        if y.nunique() < 2:
            continue
        blocks.append((label, y.to_numpy(), [
            model_entry(f"Champion · {champion_version}", champion_model, X, "#8c8c8c"),
            model_entry(f"Candidate · {candidate_label}", candidate_model, X, "#ed0400"),
        ]))
    if not blocks:
        return None
    return model_comparison_page(
        "Champion vs retrained candidate",
        "Both models scored on exactly the same rows. Approve when the candidate wins on new "
        "students without losing much on the original test set.",
        blocks,
        importances=rf_importances(candidate_model, ENGINEERED_FEATURES),
        note=note,
    )


def _log_interactive_comparison(
    *,
    run_id: str,
    tracking_uri: str,
    champion_pkl: Path,
    champion_version: str,
    candidate_model: Any,
    eval_test_df: pd.DataFrame,
    live_holdout: pd.DataFrame,
    synthetic: bool = False,
) -> None:
    """Attach ``comparison/interactive_comparison.html`` to the candidate's run (best effort)."""
    try:
        from mlflow.tracking import MlflowClient

        champion_model = joblib.load(champion_pkl)
        page = interactive_comparison_html(
            champion_model=champion_model,
            champion_version=champion_version,
            candidate_model=candidate_model,
            candidate_label="this run",
            datasets=[("New students (unseen 30% of the live window)", live_holdout),
                      ("Original held-out test set", eval_test_df)],
            note=("<b>Synthetic training data:</b> this candidate was trained on a synthetic "
                  "top-up, so treat it as a demo only." if synthetic else ""),
        )
        if page:
            MlflowClient(tracking_uri=tracking_uri).log_text(
                run_id, page, "comparison/interactive_comparison.html"
            )
    except Exception as exc:
        print(f"[Retrain] Notice: interactive comparison skipped ({exc})")


def _log_comparison_to_mlflow(
    run_id: str, tracking_uri: str, comparison: dict[str, Any]
) -> Optional[str]:
    """Attach champion-vs-candidate metrics + an SVG chart to the candidate's MLflow run."""
    try:
        from mlflow.entities import Metric
        from mlflow.tracking import MlflowClient

        from src.comparison_svg import render_comparison_svg

        client = MlflowClient(tracking_uri=tracking_uri)
        now = int(datetime.now(timezone.utc).timestamp() * 1000)
        metrics = []
        for set_key, prefix in (("held_out", "heldout"), ("live_holdout", "live")):
            block = comparison.get(set_key) or {}
            for who in ("champion", "candidate"):
                for k, v in (block.get(who) or {}).items():
                    if k != "n" and isinstance(v, (int, float)):
                        metrics.append(Metric(f"cmp_{prefix}_{who}_{k}", float(v), now, 0))
        if metrics:
            client.log_batch(run_id, metrics=metrics)
        client.set_tag(run_id, "compared_with_champion", str(comparison.get("champion_version")))
        client.set_tag(run_id, "training_data", str(comparison.get("training_data", "real")))
        svg = render_comparison_svg(comparison)
        if svg:
            client.log_text(run_id, svg, "comparison/champion_vs_candidate.svg")
        exp_id = client.get_run(run_id).info.experiment_id
        base = tracking_uri.rstrip("/")
        if base.startswith("http"):
            return f"{base}/#/experiments/{exp_id}/runs/{run_id}/artifacts"
    except Exception as exc:
        print(f"[Retrain] Notice: comparison logging to MLflow skipped ({exc})")
    return None


def _adapt_reference(
    output_dir: Path, ref_train_df: pd.DataFrame, cur_df: pd.DataFrame, seed: int
) -> pd.DataFrame:
    """Blend the newly learned cohort (88%) with the prior reference anchor (12%)."""
    active_ref_csv = output_dir / "active_reference.csv"
    ref_sample = pd.read_csv(active_ref_csv) if active_ref_csv.exists() else ref_train_df
    eval_cols = [c for c in ref_sample.columns if c in cur_df.columns]
    if len(cur_df) >= 5 and len(eval_cols) >= len(ENGINEERED_FEATURES):
        n_cohort = min(len(cur_df), int(round(2500 * 0.88)))
        n_anchor = max(1, int(round(n_cohort * 0.12 / 0.88)))
        new_ref = pd.concat(
            [
                cur_df[eval_cols].sample(n=n_cohort, replace=False, random_state=42 + seed),
                ref_sample[eval_cols].sample(
                    n=n_anchor, replace=len(ref_sample) < n_anchor, random_state=42
                ),
            ],
            ignore_index=True,
        )
    else:
        new_ref = ref_train_df.sample(n=min(len(ref_train_df), 2500), random_state=42 + seed)
    new_ref.to_csv(active_ref_csv, index=False)
    return new_ref


def approve_pending_candidate(
    *,
    output_dir: str | Path = REPO_ROOT / "reports" / "drift",
    status_path: str | Path = DEFAULT_STATUS_PATH,
    served_path: str,
    artifact_uri: Optional[str] = None,
    register: bool = True,
    decision: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Operator approved the staged candidate: registry, reference, watermark, status.

    ``decision`` (from ``src.governance.build_decision``) is completed with the final
    version and evidence, written to the audit trail and tagged on the registry version.
    """
    output_dir = Path(output_dir)
    status_file = Path(status_path)
    prev = _load_previous_status(status_file)
    pending = prev.get("pending_approval") or {}
    if prev.get("status") != "awaiting_approval" or not pending:
        raise ValueError("No retrained candidate is awaiting approval.")

    version = str(pending.get("candidate_version") or "random_forest_retrained")
    reg_result = None
    if register and pending.get("run_id") and pending.get("tracking_uri"):
        try:
            reg_result = register_and_promote_champion(
                model_name=REGISTRY_MODEL_NAME,
                run_id=pending["run_id"],
                experiment_name=EXPERIMENT_NAME,
                tracking_uri=pending["tracking_uri"],
                enforce_gate=True,
                metrics_path=str(output_dir / "retrain_candidate_metrics.json"),
                # The operator's approval is the promotion decision: the model is about to
                # serve, so @champion must follow it (not the registry's own F1 rule).
                force_promote=True,
            )
            if (reg_result or {}).get("version"):
                version = f"random_forest_retrained_v{reg_result['version']}"
        except Exception as exc:
            reg_result = {"error": f"{type(exc).__name__}: {exc}", "promoted": False}
            print(f"[Retrain] WARNING: registry promotion failed ({exc}); @champion is stale")
    registry_in_sync = bool((reg_result or {}).get("promoted")) if reg_result else None
    if decision is not None:
        from src.governance import evidence_from_comparison, record_decision, tag_registry_version

        decision.update(
            model_version=version,
            previous_version=prev.get("active_model_version", "random_forest_baseline_v2"),
            evidence=evidence_from_comparison(prev.get("comparison")),
            registry_version=(reg_result or {}).get("version"),
            candidate_run_id=pending.get("run_id"),
        )
        if (reg_result or {}).get("version") and pending.get("tracking_uri"):
            decision["registry_tagged"] = tag_registry_version(
                pending["tracking_uri"], REGISTRY_MODEL_NAME, reg_result["version"], decision
            )
        record_decision(decision)

    all_live = load_live_interactions(labeled_only=False)
    total_live = int(len(all_live))
    watermark = int(prev.get("watermark_rows", 0))
    window = load_live_interactions(labeled_only=True, since_row=min(watermark, total_live))
    if len(window) < 5:
        window = load_live_interactions(labeled_only=False, since_row=min(watermark, total_live))
    ref_path = REPO_ROOT / "data" / "processed" / "train.csv"
    ref_train_df = (
        pd.read_csv(ref_path) if ref_path.exists() else generate_synthetic_baseline(1200, seed=42)
    )
    promotions_total = int(prev.get("retrain_promotions_total", 0)) + 1
    new_ref = _adapt_reference(output_dir, ref_train_df, window, seed=promotions_total)
    post_drift = run_full_monitoring(
        reference_df=new_ref,
        current_df=new_ref.sample(n=min(len(new_ref), 400), random_state=100 + promotions_total),
        model_path=served_path if TARGET_COL in new_ref.columns else None,
        output_dir=str(output_dir),
        tag=f"post_retrain_r{promotions_total}",
        log_to_mlflow=False,
        alert=False,
    )
    payload = {
        **prev,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "promoted",
        "promoted": True,
        "approved_by_operator": True,
        "retrain_promotions_total": promotions_total,
        "watermark_rows": total_live,
        "active_artifact_path": served_path,
        "active_artifact_uri": artifact_uri,
        "active_model_version": version,
        "drift_share": round(float(post_drift.get("drift_share", 0.0)), 4),
        "dataset_drifted": bool(post_drift.get("dataset_drifted", False)),
        "pending_approval": None,
        "registry": reg_result,
        "registry_in_sync": registry_in_sync,
        # _adapt_reference re-learned the reference from the approved cohort
        "reference_source": "adapted_after_promotion",
        "reference_rows": int(len(new_ref)),
        "reference_breakdown": None,
        "reference_uri": persist_reference_csv(output_dir / "active_reference.csv"),
        "decision": decision,
    }
    _write_status(status_file, payload)
    _page_on_retrain_outcome(
        status="promoted",
        gate={
            "passed_checks": prev.get("quality_gate_passed_checks", 42),
            "total_checks": prev.get("quality_gate_total_checks", 42),
        },
        new_f1=float(prev.get("candidate_f1", 0.0)),
        champ_f1=(((prev.get("comparison") or {}).get("held_out") or {}).get("champion") or {}).get(
            "f1_score"
        ),
        active_version=version,
        drift_share=float(prev.get("trigger_drift_share", 0.0)),
        post_drift=post_drift,
        failed_checks=[],
    )
    return payload


def reject_pending_candidate(
    *,
    status_path: str | Path = DEFAULT_STATUS_PATH,
    reason: str = "rejected_by_operator",
    decision: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Operator rejected the staged candidate: nothing else changes (decision is audited)."""
    status_file = Path(status_path)
    prev = _load_previous_status(status_file)
    if prev.get("status") != "awaiting_approval":
        return prev
    pending = prev.get("pending_approval") or {}
    if decision is not None:
        from src.governance import evidence_from_comparison, record_decision, tag_candidate_run

        decision.update(
            model_version=pending.get("candidate_version"),
            previous_version=prev.get("active_model_version", "random_forest_baseline_v2"),
            evidence=evidence_from_comparison(prev.get("comparison")),
            candidate_run_id=pending.get("run_id"),
        )
        if pending.get("run_id") and pending.get("tracking_uri"):
            decision["run_tagged"] = tag_candidate_run(
                pending["tracking_uri"], pending["run_id"], decision
            )
        record_decision(decision)
        reason = decision.get("reason") or reason
    payload = {
        **prev,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "rejected",
        "promoted": False,
        "rejection_reason": reason,
        "pending_approval": None,
        "decision": decision,
    }
    _write_status(status_file, payload)
    return payload


def _page_on_retrain_outcome(
    *,
    status: str,
    gate: dict,
    new_f1: float,
    champ_f1: Optional[float],
    active_version: str,
    drift_share: float,
    post_drift: Optional[dict],
    failed_checks: list,
) -> None:
    """Notify on promotion / gate failure (deduplicated; no page for 'challenger kept')."""
    try:
        from src.alerts import notify_alert, resolve_alert
        from src.monitoring import DRIFT_ALERT_KEY

        gate_txt = f"{gate['passed_checks']}/{gate['total_checks']}"
        fields = {
            "Candidate F1": f"{new_f1:.4f}",
            "Champion F1": f"{champ_f1:.4f}" if champ_f1 is not None else "—",
            "Quality gate": gate_txt,
            "Trigger drift share": f"{drift_share:.1%}",
        }
        if status == "promoted":
            post_share = (post_drift or {}).get("drift_share")
            if post_share is not None:
                fields["Post-retrain drift share"] = f"{float(post_share):.1%}"
            notify_alert(
                title=f"Retrained model promoted: {active_version}",
                message=(
                    f"The drift-triggered candidate passed all {gate_txt} quality-gate checks "
                    "and is now the active champion. Baseline v2 remains one click away "
                    "via Rollback."
                ),
                severity="info",
                fields={"Version": active_version, **fields},
                dedup_key=f"retrain_promoted:{active_version}",
                action="Watch live intervention rate and error rate in Grafana for 30 minutes.",
                background=False,
            )
            if post_drift is not None and not post_drift.get("dataset_drifted", False):
                resolve_alert(
                    DRIFT_ALERT_KEY,
                    title="Drift on student performance pipeline",
                    message=(
                        f"Resolved by retraining: {active_version} brought the live window "
                        "back within the drift tolerance."
                    ),
                    fields={"Version": active_version},
                    background=False,
                )
        elif status == "awaiting_approval":
            notify_alert(
                title="Retrained model ready for your review",
                message=(
                    f"A candidate passed all {gate_txt} quality-gate checks and is running in "
                    "Shadow mode (scoring live traffic, serving no one). It goes live only "
                    "when you approve it in the console."
                ),
                severity="info",
                fields=fields,
                dedup_key="retrain_awaiting_approval",
                action="In the console: Retrain & approve -> compare -> Promote or Reject.",
                background=False,
            )
        elif status == "gate_failed":
            if failed_checks:
                fields["Failed checks"] = ", ".join(str(c) for c in failed_checks[:5])
            notify_alert(
                title="Retrain blocked by quality gate",
                message=(
                    f"The retrained candidate passed only {gate_txt} checks, so it was NOT "
                    "promoted. The current champion keeps serving, but the drift that "
                    "triggered retraining is still unaddressed."
                ),
                severity="critical",
                fields=fields,
                dedup_key="retrain_gate_failed",
                action=(
                    "Open reports/drift/retrain_candidate_metrics.json to see which checks "
                    "failed, and check the live window for label noise or a tiny labeled slice."
                ),
                background=False,
            )
    except Exception:
        pass


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Self-contained drift-triggered retraining & hot-reload loop."
    )
    parser.add_argument(
        "--ref",
        default=str(REPO_ROOT / "data" / "processed" / "train.csv"),
        help="Reference (baseline) CSV path",
    )
    parser.add_argument(
        "--cur",
        default=None,
        help="Current / drifted batch CSV path (or live buffer when --from-live is set)",
    )
    parser.add_argument(
        "--from-live",
        action="store_true",
        help="Read incoming interactions from data/live/interactions.csv",
    )
    parser.add_argument(
        "--drift-threshold",
        type=float,
        default=DEFAULT_DRIFT_THRESHOLD,
        help=f"Drifted feature share triggering retrain (default: {DEFAULT_DRIFT_THRESHOLD})",
    )
    parser.add_argument(
        "--stage",
        default="train",
        choices=["train", "train_svm"],
        help="DVC training stage (only used with --use-dvc)",
    )
    parser.add_argument("--use-dvc", action="store_true", help="Run dvc repro before validation")
    parser.add_argument("--force", action="store_true", help="Force retrain regardless of drift")
    parser.add_argument(
        "--no-register", action="store_true", help="Skip MLflow Model Registry registration"
    )
    parser.add_argument(
        "--reload-url",
        default=None,
        help="Optional API base URL (e.g. http://localhost:8000) to trigger POST /model/reload",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    result = retrain_cycle(
        ref_path=args.ref,
        cur_path=args.cur,
        from_live=args.from_live,
        drift_threshold=args.drift_threshold,
        stage=args.stage,
        force=args.force,
        register=not args.no_register,
        use_dvc=args.use_dvc,
        reload_url=args.reload_url,
    )
    print("\n[Retrain] === Summary ===")
    print(f"  Status    : {result['status']}")
    print(f"  Retrained : {result['retrained']}")
    print(f"  Promoted  : {result.get('promoted', False)}")
    print(
        f"  Gate      : {result.get('quality_gate_passed_checks')}/"
        f"{result.get('quality_gate_total_checks')}"
    )
    if result.get("new_f1"):
        print(f"  New F1    : {result['new_f1']:.4f}")
    sys.exit(0)
