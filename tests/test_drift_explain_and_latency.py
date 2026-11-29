"""Offline tests for plain-English drift explanations, route latency, and Grafana nudges."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.drift_explain import build_drift_narrative, build_feature_details, explain_feature
from src.features import ENGINEERED_FEATURES
from src.telemetry import generate_simulated_batch

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_feature_explanations_are_engine_independent_and_human_readable():
    ref = generate_simulated_batch(profile="normal", count=400, seed=1)
    cur = generate_simulated_batch(profile="drifted", count=200, seed=2)
    details = build_feature_details(ref, cur, list(ENGINEERED_FEATURES), {"hint_ratio": True})

    hints = details["hint_ratio"]
    assert hints["drifted"] is True
    # Always the KS statistic (0-1, larger = more different), never an Evidently p-value
    assert 0.0 <= hints["ks_stat"] <= 1.0 and hints["drift_score"] == hints["ks_stat"]
    assert hints["p_value"] < 0.05
    assert hints["impact"] == "toward_struggling"
    assert "%" in hints["explanation"] and "training:" in hints["explanation"]
    hist = hints["histogram"]
    assert len(hist["reference"]) == len(hist["live"]) == len(hist["labels"])
    assert abs(sum(hist["reference"]) - 1.0) < 0.05

    # Binary flags get a 2-bin No/Yes histogram; log features read in human units
    assert details["bottom_hint"]["histogram"]["binary"] is True
    assert details["log_response_time"]["cur_display"].endswith(("s", "min"))
    # Higher prior accuracy pushes toward mastery
    acc = explain_feature(
        "user_prev_acc", pd.Series([0.4] * 50 + [0.5] * 50), pd.Series([0.9] * 100), True
    )
    assert acc["impact"] == "toward_mastery"


def test_drift_narrative_verdicts():
    assert build_drift_narrative({})["status"] == "no_data"

    ref = generate_simulated_batch(profile="normal", count=300, seed=3)
    same = generate_simulated_batch(profile="normal", count=300, seed=4)
    stable = build_drift_narrative(
        {
            "feature_details": build_feature_details(ref, same, list(ENGINEERED_FEATURES), {}),
            "dataset_drifted": False,
            "drift_share": 0.0,
        },
        window_rows=300,
    )
    assert stable["status"] == "stable" and "300 live rows" in stable["summary"]

    cur = generate_simulated_batch(profile="drifted", count=200, seed=5)
    flags = {"hint_ratio": True, "attempt_count": True, "user_prev_acc": True, "hint_count": True}
    drift_doc = {
        "feature_details": build_feature_details(ref, cur, list(ENGINEERED_FEATURES), flags),
        "dataset_drifted": True,
        "drift_share": 4 / 11,
        "total_features_checked": 11,
    }
    nar = build_drift_narrative(drift_doc)
    assert nar["status"] == "input_drift"
    assert "struggling more" in nar["summary"]
    assert len(nar["reasons"]) == 3 and nar["drifted_features"][0] in flags

    drift_doc["model_drift"] = {
        "model_drift_detected": True,
        "f1_drop": 0.12,
        "reference_metrics": {"f1_score": 0.91},
        "current_metrics": {"f1_score": 0.79},
    }
    perf = build_drift_narrative(drift_doc)
    assert perf["status"] == "performance_drift"
    assert "F1 fell from 0.91 to 0.79" in perf["reasons"][0]


def test_summary_exposes_narrative_after_simulated_drift(client):
    if not (REPO_ROOT / "models" / "baseline_model.pkl").exists():
        return
    r = client.post(
        "/telemetry/simulate",
        json={"profile": "drifted", "count": 120, "seed": 7, "run_drift_check": True},
    )
    assert r.status_code == 200, r.text
    summary = client.get("/telemetry/summary").json()
    nar = summary["drift_narrative"]
    assert nar["status"] in {"input_drift", "performance_drift", "watch"}
    details = summary["drift"]["feature_details"]
    assert set(details) == set(ENGINEERED_FEATURES)
    assert all("explanation" in d and "histogram" in d for d in details.values())


def test_route_latency_middleware_and_sla_summary(client, mastery_payload):
    assert client.get("/health").status_code == 200
    client.get("/metrics")  # scrape path is excluded
    lat = client.get("/latency/summary").json()
    assert "GET /health" in lat["routes"]
    assert not any(k.startswith("GET /metrics") for k in lat["routes"])
    health = lat["routes"]["GET /health"]
    assert health["sla_p95_ms"] == 500.0 and health["within_sla"] in (True, False)
    assert lat["window_size"] == 250

    # Templated paths keep label cardinality bounded
    client.get("/features/student/abc123")
    assert "GET /features/student/{student_id}" in client.get("/latency/summary").json()["routes"]


def test_unlogged_explain_does_not_move_live_stats(client, struggling_payload):
    if not (REPO_ROOT / "models" / "baseline_model.pkl").exists():
        return
    import app.main as main_mod

    before = (main_mod._scored_total_count, main_mod._scored_intervention_count)
    r = client.post("/predict/explain?log_interaction=false", json=struggling_payload)
    assert r.status_code == 200
    assert (main_mod._scored_total_count, main_mod._scored_intervention_count) == before


def test_request_grafana_push_is_noop_when_pusher_not_running(monkeypatch):
    import src.grafana_push as gp

    monkeypatch.setattr(gp, "_pusher_started", False)
    gp._push_now.clear()
    gp.request_grafana_push()
    assert not gp._push_now.is_set()
    monkeypatch.setattr(gp, "_pusher_started", True)
    gp.request_grafana_push()
    assert gp._push_now.is_set()
    gp._push_now.clear()


def test_latency_dashboard_is_valid_and_targets_route_metric():
    import json

    dash = json.loads(
        (REPO_ROOT / "monitoring/grafana/dashboards/api_latency_dashboard.json").read_text()
    )
    assert dash["uid"] == "student-perf-latency"
    exprs = [t["expr"] for p in dash["panels"] for t in p.get("targets", [])]
    assert any("(GET|POST|PUT|DELETE)" in e for e in exprs)
    assert all(p.get("datasource", {}).get("uid") == "prometheus"
               for p in dash["panels"] if p["type"] != "row")
