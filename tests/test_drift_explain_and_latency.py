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
        "labels_sufficient": True,
        "balanced_accuracy_reference": 0.92,
        "balanced_accuracy_current": 0.78,
        "per_class": {
            "struggling": {"evaluated": True, "drifted": True, "recall_reference": 0.84,
                           "recall_current": 0.61, "n_current": 40},
            "on_track": {"evaluated": True, "drifted": False, "recall_reference": 0.99,
                         "recall_current": 0.95, "n_current": 60},
        },
    }
    perf = build_drift_narrative(drift_doc)
    assert perf["status"] == "performance_drift"
    assert "struggling students caught fell 84% → 61%" in perf["reasons"][0]
    assert "balanced accuracy 92% → 78%" in perf["reasons"][0]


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


def test_shadow_retrain_waits_for_operator_approval(client, tmp_path, monkeypatch):
    """require_approval stages a candidate: nothing changes until approve; reject is a no-op."""
    import json

    from scripts.simulate_interactions import simulate_locally
    from src.model_comparison import candidate_recommendation
    from src.retrain import approve_pending_candidate, reject_pending_candidate, retrain_cycle

    baseline = REPO_ROOT / "models" / "baseline_model.pkl"
    if not baseline.exists():
        return
    import src.retrain as retrain_mod

    # Synthetic data cannot clear the real 42-check gate; stub it as passed for this flow test
    monkeypatch.setattr(
        retrain_mod,
        "validate_baseline_metrics",
        lambda **kw: {"passed": True, "passed_checks": 42, "total_checks": 42, "failures": []},
    )
    live_csv = tmp_path / "live.csv"
    monkeypatch.setenv("LIVE_INTERACTIONS_PATH", str(live_csv))
    simulate_locally(
        profile="drifted", rows=80, seed=21, model_path=str(baseline),
        buffer_path=live_csv, run_drift=False, run_retrain=False,
    )
    drift_dir = tmp_path / "drift"
    status_file = drift_dir / "latest_status.json"
    challenger = tmp_path / "challenger.pkl"
    kwargs = dict(
        ref_path=str(tmp_path / "missing_train.csv"), cur_path=str(live_csv),
        test_path=str(tmp_path / "missing_test.csv"), from_live=True, force=True,
        register=False, output_dir=drift_dir, status_path=status_file,
        challenger_path=challenger, promoted_path=tmp_path / "promoted.pkl",
        tracking_uri=f"sqlite:///{tmp_path / 'm.db'}", experiment_name="approval_test",
        require_approval=True,
    )
    res = retrain_cycle(**kwargs)
    assert res["status"] == "awaiting_approval" and res["promoted"] is False
    assert res["watermark_rows"] == 0  # live window untouched until approval
    assert not (drift_dir / "active_reference.csv").exists()
    comp = res["comparison"]
    assert comp["held_out"]["champion"]["f1_score"] > 0
    assert comp["held_out"]["candidate"]["f1_score"] > 0
    assert comp["live_holdout"]["candidate"]["n"] == 24  # 30% of 80 labelled rows, unseen
    assert candidate_recommendation(comp)["decision"] in {"promote", "reject", "neutral", "review"}

    # Reject: status recorded, nothing else changes
    rejected = reject_pending_candidate(status_path=status_file)
    assert rejected["status"] == "rejected" and rejected["pending_approval"] is None
    assert not (drift_dir / "active_reference.csv").exists()

    # Stage again, then approve: reference adapts, watermark advances, version recorded
    retrain_cycle(**kwargs)
    approved = approve_pending_candidate(
        output_dir=drift_dir, status_path=status_file, served_path=str(challenger),
        artifact_uri="azure://models/candidate.pkl", register=False,
    )
    assert approved["status"] == "promoted" and approved["approved_by_operator"] is True
    assert approved["watermark_rows"] == 80
    assert approved["active_artifact_uri"] == "azure://models/candidate.pkl"
    assert (drift_dir / "active_reference.csv").exists()
    assert json.loads(status_file.read_text())["active_model_version"].startswith(
        "random_forest_retrained"
    )


def test_model_comparison_endpoint_offline_uses_repo_reports(client):
    data = client.get("/models/comparison").json()
    assert data["source"] in {"repo_reports", "dagshub"}
    keys = [m["key"] for m in data["models"]]
    assert keys == ["random_forest", "svm_rbf", "logistic_regression"]
    assert data["verdict"]["winner"] == "random_forest"
    assert any("struggling" in r for r in data["verdict"]["reasons"])
    cand = client.get("/models/candidate").json()
    assert "recommendation" in cand and "shadow" in cand


def test_console_is_served_with_lifecycle_pages_and_assets(client):
    html = client.get("/console/").text
    for page in ("overview", "predict", "drift", "retrain", "latency"):
        assert f'id="page-{page}"' in html
    # Model-selection charts live in DagsHub; links go to the Experiments tab, not raw MLflow
    assert 'id="page-selection"' not in html
    assert "https://dagshub.com/suhaybfr/ML-ops/experiments" in html
    assert "ML-ops.mlflow" not in html
    # Demo controls preserved (CLAUDE.md constraint 6)
    for label in ("Rollback to v2", "Reset Window", "Full Demo Reset"):
        assert label in html
    assert "Promote to production" in html and "Reject candidate" in html
    for asset in ("console.css", "console.js", "charts.js"):
        assert client.get(f"/console/assets/{asset}").status_code == 200
    assert client.get("/console/assets/../main.py").status_code == 404
    assert client.get("/console", follow_redirects=False).status_code in (302, 307)


def test_recommendation_flags_struggling_recall_tradeoff():
    from src.model_comparison import candidate_recommendation

    def block(c0, f1):
        return {"class0_recall": c0, "f1_score": f1, "brier_score": 0.1}

    tradeoff = candidate_recommendation(
        {
            "live_holdout": {"champion": block(0.95, 0.50), "candidate": block(0.75, 0.70)},
            "held_out": {"champion": block(0.84, 0.96), "candidate": block(0.85, 0.96)},
        }
    )
    assert tradeoff["decision"] == "review" and "fewer struggling students" in tradeoff["headline"]

    clear_win = candidate_recommendation(
        {"live_holdout": {"champion": block(0.80, 0.50), "candidate": block(0.90, 0.70)}}
    )
    assert clear_win["decision"] == "promote"
    worse = candidate_recommendation(
        {"live_holdout": {"champion": block(0.90, 0.70), "candidate": block(0.88, 0.60)}}
    )
    assert worse["decision"] == "reject"


def test_comparison_svg_renders_valid_document():
    import xml.dom.minidom

    from src.comparison_svg import render_comparison_svg

    assert render_comparison_svg({}) is None
    block = {
        "champion": {"f1_score": 0.96, "class0_recall": 0.84, "brier_score": 0.043, "n": 20000},
        "candidate": {"f1_score": 0.97, "class0_recall": 0.80, "brier_score": 0.040, "n": 20000},
    }
    svg = render_comparison_svg(
        {"champion_version": "v2", "candidate_version": "r3", "held_out": block,
         "training_data": "synthetic"}
    )
    xml.dom.minidom.parseString(svg)
    assert "Champion vs retrained candidate" in svg and "synthetic" in svg
