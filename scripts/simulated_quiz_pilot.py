"""SIMULATED quiz pilot: exercise the "adapt to our own users" loop end to end.

Everything produced here is tagged ``data_source=simulated_pilot`` and logged to its own
DagsHub experiment (``student_performance_quiz_pilot``). It demonstrates the machinery,
NOT real-user validation. Replace the generator with real quiz attempts when available.

Behaviour model (stated assumptions, not measured):
* each simulated student has an ability in [0.35, 0.95];
* on each question they retry until correct (max 3 tries); every submission is one row,
  exactly as the live quiz logs it (attempt_count = try number). The label follows the
  training definition the live quiz now uses: 1 only for a first-try answer with no hints;
* P(correct at try k) = ability + 0.15*(k-1) + 0.05*hints, capped at 0.97;
* weaker students open more hints and take longer.

Steps: (1) score the pilot with the serving model, (2) drift vs the ASSISTments training
reference vs a quiz-native reference, (3) stage a retrain on pilot labels with the real
``retrain_cycle(require_approval=True)`` and compare it with the champion on held-out pilot
students and the original test set.

    set -a; . ./.env; set +a
    .venv/bin/python scripts/simulated_quiz_pilot.py
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.features import ENGINEERED_FEATURES, TARGET_COL  # noqa: E402

FEATURES = list(ENGINEERED_FEATURES)
EXPERIMENT = "student_performance_quiz_pilot"


def simulate_pilot(n_students: int = 12, questions: int = 18, seed: int = 7) -> pd.DataFrame:
    from src.assessment import ASSESSMENT_ITEMS, compute_11_engineered_features

    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_students):
        ability = float(rng.uniform(0.35, 0.95))
        opp: dict[str, int] = {}
        solved = total = 0
        for i in range(questions):
            it = ASSESSMENT_ITEMS[(i + s) % len(ASSESSMENT_ITEMS)]
            opp[it["skill_name"]] = opp.get(it["skill_name"], 0) + 1
            ht = len(it.get("hints") or []) + (1 if it.get("bottom_hint_text") else 0)
            hints = 0
            first_label = None
            for k in range(1, 4):
                if rng.random() < (1 - ability) * 0.6:
                    hints = min(ht, hints + 1)
                p_ok = min(0.97, ability + 0.15 * (k - 1) + 0.05 * hints)
                ok = int(rng.random() < p_ok)
                rt = rng.uniform(6, 20) + (1 - ability) * rng.uniform(5, 40)
                prev = solved / total if total else 0.7
                f = compute_11_engineered_features(
                    opportunity=opp[it["skill_name"]],
                    attempt_count=k,
                    hints_used=hints,
                    hint_total=ht,
                    bottom_hint_used=hints >= ht,
                    user_prev_acc=prev,
                    problem_difficulty=it["problem_difficulty"],
                    skill_difficulty=it["skill_difficulty"],
                    is_skill_unmapped=it.get("is_skill_unmapped", 0),
                    ms_first_response=rt * 1000,
                )
                # Same label the live quiz now logs: training definition of `correct`
                label = int(ok and k == 1 and hints == 0)
                f[TARGET_COL] = label
                f["answered_correctly"] = ok
                f["student"] = f"pilot_{s:02d}"
                f["ability"] = round(ability, 3)
                rows.append(f)
                if first_label is None:
                    first_label = label
                if ok:
                    break
            solved += first_label or 0
            total += 1
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    from src.monitoring import compute_drift_report, evaluate_model_drift
    from src.retrain import retrain_cycle

    train = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
    ref = train.sample(2000, random_state=42)
    model_path = str(ROOT / "models" / "baseline_model.pkl")
    pilot = simulate_pilot()
    print(f"Simulated pilot: {len(pilot)} submissions from {pilot['student'].nunique()} students, "
          f"{pilot['answered_correctly'].mean():.0%} answered correctly, "
          f"{pilot[TARGET_COL].mean():.0%} first-try-without-hints (model label)")

    work = Path(tempfile.mkdtemp(prefix="quiz_pilot_"))
    out: dict = {"data_source": "simulated_pilot", "rows": int(len(pilot))}

    # 1. How well does the ASSISTments-trained model fit these (simulated) quiz users?
    md = evaluate_model_drift(ref, pilot, model_path, output_dir=str(work), tag="pilot_fit")
    out["model_on_pilot"] = {
        "balanced_accuracy": md["balanced_accuracy_current"],
        "balanced_accuracy_training": md["balanced_accuracy_reference"],
        "struggling_recall": md["per_class"]["struggling"]["recall_current"],
        "on_track_recall": md["per_class"]["on_track"]["recall_current"],
        "performance_drift": md["model_drift_detected"],
    }

    # 2. Drift vs ASSISTments reference vs a quiz-native reference (first 8 students)
    students = sorted(pilot["student"].unique())
    native_ref = pilot[pilot["student"].isin(students[:8])]
    later = pilot[pilot["student"].isin(students[8:])]
    struggling_later = later[later["ability"] < 0.6]
    for name, r, c in (
        ("later_users_vs_training_reference", ref, later),
        ("later_users_vs_quiz_native_reference", native_ref, later),
    ):
        d = compute_drift_report(r, c, output_dir=str(work), tag=name, _save_to_db=False)
        out[name] = {"weighted": round(d["weighted_drift_share"], 3),
                     "features": d["drifted_features_count"], "alarm": d["dataset_drifted"]}
    if len(struggling_later) >= 10:
        d = compute_drift_report(native_ref, struggling_later, output_dir=str(work),
                                 tag="weak_later_users_vs_quiz_native", _save_to_db=False)
        out["weak_later_users_vs_quiz_native_reference"] = {
            "weighted": round(d["weighted_drift_share"], 3),
            "features": d["drifted_features_count"], "alarm": d["dataset_drifted"]}

    # 3. Stage a retrain on pilot labels with the real approval-gated retrain
    pilot_csv = work / "pilot.csv"
    pilot[[*FEATURES, TARGET_COL]].to_csv(pilot_csv, index=False)
    tracking = None
    if not args.no_mlflow:
        from src.utils import setup_mlflow

        tracking = setup_mlflow(experiment_name=EXPERIMENT, allow_local_fallback=False)
    res = retrain_cycle(
        ref_path=str(ROOT / "data" / "processed" / "train.csv"),
        cur_path=str(pilot_csv),
        test_path=str(ROOT / "data" / "processed" / "test.csv"),
        force=True,
        register=False,
        output_dir=work / "retrain",
        status_path=work / "retrain" / "status.json",
        challenger_path=work / "candidate.pkl",
        promoted_path=work / "promoted.pkl",
        tracking_uri=tracking,
        experiment_name=EXPERIMENT,
        require_approval=True,
    )
    cmp = res.get("comparison") or {}
    out["retrain"] = {
        "status": res["status"],
        "quality_gate": f"{res.get('quality_gate_passed_checks')}/"
                        f"{res.get('quality_gate_total_checks')}",
        "held_out_pilot_students": cmp.get("live_holdout"),
        "original_test_set": cmp.get("held_out"),
        "candidate_run": cmp.get("mlflow_run_url"),
    }
    print(json.dumps(out, indent=2, default=str))

    if args.no_mlflow:
        return 0
    import mlflow

    with mlflow.start_run(run_name="simulated_quiz_pilot") as run:
        mlflow.set_tags({"data_source": "simulated_pilot", "kind": "quiz_pilot",
                         "note": "Synthetic quiz users from a stated behaviour model; "
                                 "demonstrates the pipeline, not real-user validation."})
        flat = {f"pilot_{k}": float(v) for k, v in out["model_on_pilot"].items()
                if isinstance(v, (int, float, bool)) and v is not None}
        for key in ("later_users_vs_training_reference", "later_users_vs_quiz_native_reference",
                    "weak_later_users_vs_quiz_native_reference"):
            if key in out:
                flat[f"{key}_weighted"] = float(out[key]["weighted"])
                flat[f"{key}_alarm"] = float(out[key]["alarm"])
        mlflow.log_metrics(flat)
        mlflow.log_text(json.dumps(out, indent=2, default=str), "pilot_summary.json")
        mlflow.log_text(pilot.to_csv(index=False), "simulated_pilot_attempts.csv")
        mlflow.log_text(__doc__, "README_simulated.md")
        print(f"Logged simulated_quiz_pilot: https://dagshub.com/suhaybfr/ML-ops.mlflow/#/"
              f"experiments/{run.info.experiment_id}/runs/{run.info.run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
