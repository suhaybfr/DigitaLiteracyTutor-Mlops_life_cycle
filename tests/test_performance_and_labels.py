"""Live label semantics, fair performance drift, prediction drift, quiz-native reference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.assessment import ASSESSMENT_ITEMS
from src.features import ENGINEERED_FEATURES
from src.storage import reset_storage


@pytest.fixture
def quiz_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import joblib
    from sklearn.ensemble import RandomForestClassifier

    from src.induce_drift import generate_synthetic_baseline

    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("LIVE_INTERACTIONS_PATH", str(tmp_path / "live.csv"))
    monkeypatch.setenv("DRIFT_REPORTS_DIR", str(tmp_path / "drift"))
    reset_storage()
    import app.main as main_mod

    if not Path(main_mod.DEFAULT_MODEL_PATH).exists():
        synth = generate_synthetic_baseline(n_rows=300, seed=7)
        X = synth[list(ENGINEERED_FEATURES)].astype(float)
        y = ((X["attempt_count"] <= 1.5) & (X["hint_count"] < 0.5)).astype(int)
        rf = RandomForestClassifier(n_estimators=20, max_depth=6, random_state=42).fit(X, y)
        pkl = tmp_path / "rf.pkl"
        joblib.dump(rf, pkl)
        monkeypatch.setattr(main_mod, "MODEL_PATH", str(pkl))
        main_mod.reset_model_cache()
    yield TestClient(main_mod.app), main_mod
    reset_storage()


def _submit(client, item, answer, attempt, hints):
    return client.post("/assessment/submit", json={
        "student_id": "stu_labels", "item_id": item["item_id"], "selected_answer": answer,
        "attempt_count": attempt, "hints_used": hints, "bottom_hint_used": False,
        "ms_first_response": 12000.0,
    }).json()


def test_live_quiz_logs_training_label_semantics(quiz_client):
    """A hinted or second-try success is 'correct' for the student but label 0 for the model."""
    from src.telemetry import load_live_interactions

    client, main_mod = quiz_client
    it = ASSESSMENT_ITEMS[0]
    first_try = _submit(client, it, it["correct_answer"], 1, 0)
    hinted = _submit(client, ASSESSMENT_ITEMS[1], ASSESSMENT_ITEMS[1]["correct_answer"], 1, 2)
    retry = _submit(client, ASSESSMENT_ITEMS[2], ASSESSMENT_ITEMS[2]["correct_answer"], 2, 0)
    assert (first_try["correct"], first_try["model_label"]) == (1, 1)
    assert (hinted["correct"], hinted["model_label"]) == (1, 0)
    assert (retry["correct"], retry["model_label"]) == (1, 0)
    main_mod.flush_pending_telemetry()
    logged = load_live_interactions(labeled_only=True)
    assert logged["correct"].tolist()[-3:] == [1, 0, 0]


def test_performance_drift_is_fair_on_one_sided_windows():
    from src.monitoring import _per_class_recall_drift

    rng = np.random.default_rng(0)
    y_ref = rng.integers(0, 2, 2000)
    ref_pred = np.where(rng.random(2000) < 0.9, y_ref, 1 - y_ref)  # 90% recall both classes
    # Window of 60 struggling students, model still 90% right on them: old F1 would be ~0
    y_cur = np.zeros(60, dtype=int)
    cur_pred = np.where(rng.random(60) < 0.9, 0, 1)
    res = _per_class_recall_drift(y_ref, ref_pred, y_cur, cur_pred)
    assert res["drifted"] is False
    assert res["per_class"]["on_track"]["evaluated"] is False
    assert res["decision_basis"].startswith("struggling recall only")

    # Same window, but the model now misses half the struggling students: real drift
    bad = np.where(rng.random(60) < 0.5, 0, 1)
    assert _per_class_recall_drift(y_ref, ref_pred, y_cur, bad)["drifted"] is True

    # Too few labels: never declares drift
    few = _per_class_recall_drift(y_ref, ref_pred, np.array([0, 1, 0]), np.array([1, 0, 1]))
    assert few["labels_sufficient"] is False and few["drifted"] is False


def test_prediction_drift_detects_changed_model_outputs():
    from src.drift_explain import prediction_drift_test

    rng = np.random.default_rng(1)
    ref = rng.beta(5, 2, 2000)  # mostly confident "correct"
    same = prediction_drift_test(ref, rng.beta(5, 2, 300))
    assert same["drifted"] is False
    shifted = prediction_drift_test(ref, rng.beta(2, 5, 300))
    assert shifted["drifted"] is True and shifted["direction"] == "more_interventions"
    assert shifted["intervention_rate_current"] > shifted["intervention_rate_reference"]


def test_narrative_reports_prediction_drift_as_watch():
    from src.drift_explain import build_drift_narrative

    doc = {
        "feature_details": {"attempt_count": {"drifted": False, "ks_stat": 0.02,
                                              "explanation": "x", "impact": "none"}},
        "dataset_drifted": False, "drift_share": 0.0, "weighted_drift_share": 0.0,
        "total_features_checked": 11, "n_current": 200,
        "prediction_drift": {"drifted": True, "intervention_rate_current": 0.45,
                             "intervention_rate_reference": 0.28, "score_effect": 0.3},
    }
    nar = build_drift_narrative(doc)
    assert nar["status"] == "watch"
    assert "scoring live students differently" in nar["headline"]
    assert any("45%" in r and "28%" in r for r in nar["reasons"])


def test_reference_from_window_requires_enough_rows_and_moves_window(quiz_client, tmp_path):
    from src.telemetry import append_interactions, generate_simulated_batch

    client, main_mod = quiz_client
    assert client.post("/telemetry/reference/from-window").status_code == 400
    batch = generate_simulated_batch("normal", 220, seed=3)
    batch = batch.assign(prediction=1, probability=0.8, needs_intervention=0,
                         model_version="test", source="simulator_normal")
    append_interactions(batch.to_dict(orient="records"))
    res = client.post("/telemetry/reference/from-window")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["reference_rows"] == 220 and body["window_starts_after_row"] == 220
    ref = pd.read_csv(tmp_path / "drift" / "active_reference.csv")
    assert len(ref) == 220 and set(ENGINEERED_FEATURES) <= set(ref.columns)
    summary = client.get("/telemetry/summary").json()
    assert summary["window_interactions_count"] == 0
