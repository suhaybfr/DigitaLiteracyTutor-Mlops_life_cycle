"""Log three example drift checks to DagsHub so the drift report can be explored anytime.

Runs the production drift pipeline (``run_full_monitoring``) on three simulated cohorts
against a 2,000-row sample of the training data, scored by the baseline Random Forest:

* ``drift_demo_normal_cohort``      should be Stable
* ``drift_demo_struggling_cohort``  same students, harder questions -> performance drift
* ``drift_demo_drifted_cohort``     a different population -> input + performance drift

Each run lands in ``student_performance_monitoring`` with ``drift/drift_report.html`` (open
it in DagsHub -> Experiments -> run -> Artifacts), per-feature charts and metrics.
Nothing is written to Supabase (``DATABASE_URL`` is ignored) and no alert is sent.

Usage::

    set -a; . ./.env; set +a
    DATABASE_URL= .venv/bin/python scripts/log_drift_demo_to_dagshub.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["DATABASE_URL"] = ""  # demo only: never write drift snapshots to Supabase

import pandas as pd  # noqa: E402

from src.monitoring import drift_mlflow_logging_enabled, run_full_monitoring  # noqa: E402
from src.telemetry import generate_simulated_batch  # noqa: E402

COHORTS = (("normal", 300), ("struggling", 200), ("drifted", 200))


def main() -> int:
    if not drift_mlflow_logging_enabled():
        print("Drift logging is disabled: set MLFLOW_TRACKING_USERNAME/PASSWORD and "
              "unset MLFLOW_OFFLINE.")
        return 1
    reference = pd.read_csv(ROOT / "data" / "processed" / "train.csv").sample(
        2000, random_state=42
    )
    for i, (profile, count) in enumerate(COHORTS):
        current = generate_simulated_batch(profile, count, seed=100 + i)
        result = run_full_monitoring(
            reference_df=reference,
            current_df=current,
            model_path=str(ROOT / "models" / "baseline_model.pkl"),
            output_dir=tempfile.mkdtemp(prefix="drift_demo_"),
            tag=f"demo_{profile}_cohort",
            log_to_mlflow=False,
            alert=False,
        )
        md = result.get("model_drift") or {}
        print(f"{profile:>10}: weighted drift {result.get('weighted_drift_share', 0):.0%}, "
              f"input alarm={result.get('dataset_drifted')}, "
              f"performance drift={md.get('model_drift_detected')}")
    for t in threading.enumerate():  # the MLflow runs upload in background threads
        if t is not threading.current_thread() and not t.daemon:
            t.join(timeout=180)
    print("Logged to DagsHub -> student_performance_monitoring (runs drift_demo_*).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
