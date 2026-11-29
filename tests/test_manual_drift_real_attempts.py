"""C7 "Check real quiz attempts" must analyse only Student-app quiz rows (source=live_assessment).

Simulator batches (simulator_*) and diagnostic calls share the live window; they must be
excluded from this check while C4-C6 (/telemetry/simulate) keep evaluating the whole window.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.telemetry import append_interactions, generate_simulated_batch

REPO_ROOT = Path(__file__).resolve().parent.parent


def _rows(n: int, source: str, seed: int, labelled: bool = True) -> list[dict]:
    if n == 0:
        return []
    profile = "drifted" if source == "simulator_drifted" else "normal"
    batch = generate_simulated_batch(profile, n, seed=seed).assign(
        source=source, prediction=1, probability=0.8, needs_intervention=0, model_version="t"
    )
    if not labelled:
        batch["correct"] = None
    return batch.to_dict(orient="records")


def _seed_window(real: int, simulated: int, diagnostic: int = 0) -> None:
    rows = _rows(real, "live_assessment", 1)
    for i, src in enumerate(("simulator_normal", "simulator_struggling", "simulator_drifted")):
        share = simulated // 3 + (1 if i < simulated % 3 else 0)
        rows += _rows(share, src, 10 + i)
    rows += _rows(diagnostic, "api_predict", 30, labelled=False)
    append_interactions(rows)


@pytest.fixture
def spy_monitoring(monkeypatch):
    """Record the exact frame handed to the drift engine by C7."""
    import src.monitoring as mon

    seen: list = []
    original = mon.run_full_monitoring

    def _spy(*args, **kwargs):
        seen.append(kwargs.get("current_df"))
        return original(*args, **kwargs)

    monkeypatch.setattr(mon, "run_full_monitoring", _spy)
    return seen


def _latest_summary(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "drift" / "latest_drift_summary.json").read_text())


# Test A: 16 real + 280 simulated -> only the 16 real rows are analysed
def test_c7_analyses_only_real_quiz_attempts(client, tmp_path, spy_monitoring):
    _seed_window(real=16, simulated=280)
    res = client.post("/telemetry/check-drift")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["window_rows"] == 16
    assert body["analysed_rows"] == 16
    assert body["excluded_non_real_rows"] == 280
    assert body["total_window_rows"] == 296
    assert body["population"] == "real_quiz_attempts"

    (analysed,) = spy_monitoring
    assert len(analysed) == 16
    assert set(analysed["source"]) == {"live_assessment"}

    snap = _latest_summary(tmp_path)
    assert snap["tag"] == "manual_window_check"
    assert snap["n_current"] == 16
    assert snap["population"] == "real_quiz_attempts"
    assert snap["source_filter"][0] == "live_assessment"
    assert snap["quiz_attempts"] == 16 and snap["manual_outcomes"] == 0
    assert snap["real_attempts"] == 16 and snap["excluded_non_real_rows"] == 280


# Test B: fewer than 5 real attempts -> refuse, even with plenty of simulator rows
def test_c7_refuses_with_fewer_than_five_real_attempts(client, spy_monitoring):
    _seed_window(real=4, simulated=280)
    res = client.post("/telemetry/check-drift")
    assert res.status_code == 400
    detail = res.json()["detail"]
    assert "at least 5 real quiz attempts" in detail
    assert "found 4" in detail and "280" in detail
    assert spy_monitoring == []  # no drift calculation was run


# Test C: only simulator traffic -> never treated as real attempts
def test_c7_does_not_count_simulator_rows_as_real(client, spy_monitoring):
    _seed_window(real=0, simulated=280)
    res = client.post("/telemetry/check-drift")
    assert res.status_code == 400
    assert "found 0" in res.json()["detail"]
    assert spy_monitoring == []


# Test D: mixed real / simulated / diagnostic rows -> reported count == rows analysed
def test_c7_reported_count_matches_rows_analysed(client, tmp_path, spy_monitoring):
    _seed_window(real=9, simulated=50, diagnostic=10)
    body = client.post("/telemetry/check-drift").json()
    (analysed,) = spy_monitoring
    assert body["window_rows"] == body["analysed_rows"] == len(analysed) == 9
    assert body["excluded_non_real_rows"] == 60
    assert _latest_summary(tmp_path)["n_current"] == 9


# Test E: C4-C6 (+80 Normal, +80 Struggling, +120 Drifted) keep evaluating the whole window
def test_simulated_batches_still_check_the_whole_window(client, tmp_path):
    if not (REPO_ROOT / "models" / "baseline_model.pkl").exists():
        pytest.skip("needs the DVC baseline model")
    _seed_window(real=16, simulated=0)
    expected_rows = 16
    for profile, count in (("normal", 80), ("struggling", 80), ("drifted", 120)):
        res = client.post("/telemetry/simulate", json={
            "profile": profile, "count": count, "seed": 3, "run_drift_check": True,
        })
        assert res.status_code == 200, res.text
        body = res.json()
        expected_rows += count
        assert body["generated_rows"] == count
        assert body["window_live_rows"] == expected_rows
        snap = _latest_summary(tmp_path)
        assert snap["tag"] == f"sim_{profile}"
        assert snap["n_current"] == expected_rows  # whole labelled window, all sources
        assert "population" not in snap
    assert body["dataset_drifted"] is True  # the drifted cohort still raises the alarm


# Test F: manual snapshot is stored and the DagsHub run is logged with the right metadata
def test_c7_snapshot_and_dagshub_run_metadata(client, monkeypatch):
    import mlflow.tracking

    import src.monitoring as mon

    logged: dict = {"metrics": {}, "texts": []}

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def get_experiment_by_name(self, name):
            logged["experiment"] = name
            return type("E", (), {"experiment_id": "4"})()

        def create_run(self, exp_id, run_name=None, tags=None):
            logged["run_name"], logged["tags"] = run_name, tags
            return type("R", (), {"info": type("I", (), {"run_id": "r1"})()})()

        def log_batch(self, run_id, metrics=()):
            logged["metrics"].update({m.key: m.value for m in metrics})

        def log_text(self, run_id, text, path):
            logged["texts"].append(path)

        def log_artifact(self, run_id, path, artifact_path=None):
            pass

        def set_terminated(self, run_id):
            logged["finished"] = True

    monkeypatch.setenv("MLFLOW_OFFLINE", "0")
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "u")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "p")
    monkeypatch.setattr(mlflow.tracking, "MlflowClient", FakeClient)
    original = mon.log_drift_check_to_mlflow
    monkeypatch.setattr(mon, "log_drift_check_to_mlflow",
                        lambda summary, background=True: original(summary, background=False))

    _seed_window(real=16, simulated=280)
    assert client.post("/telemetry/check-drift").status_code == 200
    assert logged["experiment"] == "student_performance_monitoring"
    assert logged["run_name"] == "drift_manual_window_check"
    assert logged["tags"]["population"] == "real_quiz_attempts"
    assert logged["metrics"]["n_current"] == 16
    assert logged["metrics"]["real_attempts"] == 16
    assert logged["metrics"]["excluded_non_real_rows"] == 280
    assert "drift/feature_distributions.svg" in logged["texts"]
    assert "drift/drift_report.html" in logged["texts"]
    assert "drift/distributions/attempt_count.svg" in logged["texts"]
    assert "drift/trends/attempt_count.svg" in logged["texts"]
    assert logged.get("finished") is True


def test_c7_counts_labelled_manual_outcomes_but_not_unlabelled_diagnostics(client, spy_monitoring):
    """/telemetry/feedback outcomes are real; bare /predict/explain calls are not."""
    rows = _rows(3, "live_assessment", 1)
    rows += _rows(3, "tutor_xai", 2)                    # outcome recorded by a person
    rows += _rows(6, "tutor_xai", 3, labelled=False)    # diagnostic predictions only
    rows += _rows(40, "simulator_drifted", 4)
    append_interactions(rows)
    body = client.post("/telemetry/check-drift").json()
    assert body["window_rows"] == 6
    assert body["quiz_attempts"] == 3 and body["manual_outcomes"] == 3
    assert body["excluded_non_real_rows"] == 46
    (analysed,) = spy_monitoring
    assert len(analysed) == 6 and "simulator_drifted" not in set(analysed["source"])


def test_rollback_moves_registry_champion_only_when_configured(client, monkeypatch):
    """Rollback to baseline syncs DagsHub @champion in the background; offline it's a no-op."""
    if not (REPO_ROOT / "models" / "baseline_model.pkl").exists():
        pytest.skip("needs the DVC baseline model")
    import threading

    import src.register_model as reg

    calls: list = []
    monkeypatch.setattr(reg, "set_champion_to_baseline", lambda: calls.append(1) or {})
    body = {"model_path": "models/baseline_model.pkl"}

    assert client.post("/model/reload", json=body).status_code == 200
    assert calls == []  # MLFLOW_OFFLINE=1 in the test env: never touches the registry

    monkeypatch.setenv("MLFLOW_OFFLINE", "0")
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "u")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "p")
    assert client.post("/model/reload", json=body).status_code == 200
    for t in threading.enumerate():
        if t.name == "registry-rollback":
            t.join(timeout=5)
    assert calls == [1]
