"""Governance controls: decision audit trail, no anonymous promotion, erasure, PII scrubbing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.governance import build_decision, evidence_from_comparison, scrub_pii

REPO_ROOT = Path(__file__).resolve().parent.parent

COMPARISON = {
    "champion_version": "random_forest_baseline_v2",
    "training_data": "real",
    "live_holdout": {"champion": {"f1_score": 0.60, "class0_recall": 0.55, "brier_score": 0.2, "n": 60},
                     "candidate": {"f1_score": 0.82, "class0_recall": 0.80, "brier_score": 0.1, "n": 60}},
    "held_out": {"champion": {"f1_score": 0.962, "class0_recall": 0.84, "brier_score": 0.04},
                 "candidate": {"f1_score": 0.960, "class0_recall": 0.84, "brier_score": 0.04}},
}


def _stage_candidate(tmp_path: Path) -> None:
    """Write an 'awaiting_approval' lifecycle status, as the retrain job leaves it."""
    drift = tmp_path / "drift"
    drift.mkdir(parents=True, exist_ok=True)
    (drift / "latest_status.json").write_text(json.dumps({
        "status": "awaiting_approval",
        "active_model_version": "random_forest_baseline_v2",
        "watermark_rows": 0,
        "comparison": COMPARISON,
        "pending_approval": {"candidate_version": "random_forest_retrained_r3",
                             "candidate_path": "x.pkl", "run_id": None, "tracking_uri": None},
    }))


def test_promotion_requires_operator_name_and_reason(client):
    assert client.post("/model/shadow/promote").status_code == 422
    assert client.post("/model/shadow/promote", json={"operator": "S", "reason": "ok"}).status_code == 422
    # with both given it gets past governance and fails only because no shadow is active
    res = client.post("/model/shadow/promote", json={"operator": "Suhayb", "reason": "better recall"})
    assert res.status_code == 400 and "Shadow" in res.json()["detail"]


def test_reject_is_audited_with_evidence(client, tmp_path):
    _stage_candidate(tmp_path)
    res = client.post("/model/shadow/clear",
                      json={"operator": "Suhayb", "reason": "too few labelled rows"})
    assert res.status_code == 200 and res.json()["rejected"] is True
    status = json.loads((tmp_path / "drift" / "latest_status.json").read_text())
    assert status["status"] == "rejected" and status["rejection_reason"] == "too few labelled rows"

    (d,) = client.get("/model/decisions").json()["decisions"]
    assert d["action"] == "reject" and d["operator"] == "Suhayb"
    assert d["model_version"] == "random_forest_retrained_r3"
    assert d["evidence"]["new_students"]["f1"] == [0.60, 0.82]
    assert d["evidence"]["recommendation"] == "promote"
    assert d["id"] == res.json()["decision_id"]


def test_rollback_is_audited_and_log_survives_reset_window_only(client):
    if not (REPO_ROOT / "models" / "baseline_model.pkl").exists():
        pytest.skip("needs the DVC baseline model")
    res = client.post("/model/reload", json={"model_path": "models/baseline_model.pkl",
                                             "operator": "Suhayb", "reason": "demo reset"})
    assert res.status_code == 200 and res.json()["decision_id"]
    log = client.get("/model/decisions").json()["decisions"]
    assert log[0]["action"] == "rollback" and log[0]["reason"] == "demo reset"

    assert client.post("/telemetry/reset").status_code == 200            # Reset Window
    assert len(client.get("/model/decisions").json()["decisions"]) == 1
    full = client.post("/telemetry/reset?include_demo_artifacts=true&rollback_to_baseline=true")
    assert full.status_code == 200 and full.json()["cleared_decisions"] == 1
    assert client.get("/model/decisions").json()["decisions"] == []


def test_approval_records_decision_and_tags_registry_version(tmp_path, monkeypatch):
    import src.governance as gov
    import src.retrain as retrain

    tags: dict = {}
    recorded: list = []
    monkeypatch.setattr(gov, "record_decision", lambda d: recorded.append(d) or True)
    monkeypatch.setattr(gov, "tag_registry_version",
                        lambda uri, name, ver, d: tags.update(version=ver, by=d["operator"]) or True)
    monkeypatch.setattr(retrain, "register_and_promote_champion",
                        lambda **kw: {"version": "9", "promoted": True})
    monkeypatch.setattr(retrain, "_page_on_retrain_outcome", lambda **kw: None)
    _stage_candidate(tmp_path)
    status_file = tmp_path / "drift" / "latest_status.json"
    doc = json.loads(status_file.read_text())
    doc["pending_approval"].update(run_id="run123", tracking_uri="sqlite:///x.db")
    status_file.write_text(json.dumps(doc))
    monkeypatch.setenv("LIVE_INTERACTIONS_PATH", str(tmp_path / "live.csv"))
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setattr(retrain, "run_full_monitoring",
                        lambda **kw: {"drift_share": 0.0, "dataset_drifted": False})

    decision = build_decision("approve", operator="Suhayb", reason="beats champion")
    out = retrain.approve_pending_candidate(
        output_dir=tmp_path / "drift", status_path=status_file,
        served_path=str(REPO_ROOT / "models" / "baseline_model.pkl"), decision=decision,
    )
    assert out["active_model_version"] == "random_forest_retrained_v9"
    assert out["decision"]["registry_version"] == "9"
    assert tags == {"version": "9", "by": "Suhayb"}
    assert recorded[0]["model_version"] == "random_forest_retrained_v9"
    assert recorded[0]["previous_version"] == "random_forest_baseline_v2"


def test_erasure_deletes_profile_and_is_idempotent(client):
    from src.storage import get_storage

    get_storage().get_or_create_student("student_to_forget")
    res = client.delete("/students/student_to_forget")
    assert res.status_code == 200 and res.json()["student_deleted"] is True
    assert client.delete("/students/student_to_forget").status_code == 404


def test_build_decision_fills_defaults_and_rejects_unknown_actions():
    d = build_decision("rollback", operator="  ", reason=None)
    assert d["operator"] == "not provided" and d["reason"] == "not provided" and len(d["id"]) == 32
    with pytest.raises(ValueError):
        build_decision("delete_everything", operator="x", reason="y")
    assert evidence_from_comparison(None) == {}


@pytest.mark.parametrize("text, expected", [
    ("mail me at riya.k@gmail.com", "mail me at [email removed]"),
    ("call +91 98450 12345 pls", "call [number removed] pls"),
    ("card 4111111111111111", "card [number removed]"),
    ("question 3 of 18 in the 2024 exam", "question 3 of 18 in the 2024 exam"),
    ("is 1.5 GB a lot", "is 1.5 GB a lot"),
])
def test_scrub_pii(text, expected):
    assert scrub_pii(text) == expected


def test_policy_as_code_passes_and_catches_a_weakened_control(tmp_path):
    import shutil

    from src.governance import check_policy

    rows = check_policy(str(REPO_ROOT))
    failed = [r["check"] for r in rows if not r["ok"]]
    assert not failed, failed
    assert {r["step"][0] for r in rows} == set("12345678")   # all 8 steps are checked

    # A stricter policy than the gate (struggling recall 0.85 > gate 0.80) must fail
    stricter = tmp_path / "policy.yaml"
    text = (REPO_ROOT / "governance_policy.yaml").read_text().replace(
        "class0_recall: 0.80", "class0_recall: 0.85")
    stricter.write_text(text)
    shutil.copy(stricter, tmp_path / "governance_policy.yaml")
    rows = check_policy(str(REPO_ROOT), policy_path=str(stricter))
    bad = [r for r in rows if not r["ok"]]
    assert [r["check"] for r in bad] == ["gate class0_recall >= 0.85"]
