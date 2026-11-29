"""C8 'Use this window as our reference' and lifecycle state that must survive every write.

* The reference is built only from representative rows (real quiz answers + normal
  simulated traffic); the struggling / drifted stress cohorts never define "normal".
* The reference is persisted (Blob) and restored after a restart / in the retrain job.
* A quiet 'skipped_no_drift' check keeps the window start, the approved model and the
  reference; the approved model is restored on start-up whatever the latest status is.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.telemetry import append_interactions, generate_simulated_batch

REPO_ROOT = Path(__file__).resolve().parent.parent
PROFILE = {"simulator_struggling": "struggling", "simulator_drifted": "drifted"}


def _rows(n: int, source: str, seed: int) -> list[dict]:
    batch = generate_simulated_batch(PROFILE.get(source, "normal"), n, seed=seed).assign(
        source=source, prediction=1, probability=0.8, needs_intervention=0, model_version="t"
    )
    return batch.to_dict(orient="records")


def _c4_to_c6_window() -> list[dict]:
    """The window from the bug report: 16 real + 240 normal + 160 struggling + 120 drifted."""
    rows = (_rows(16, "live_assessment", 1) + _rows(240, "simulator_normal", 2)
            + _rows(160, "simulator_struggling", 3) + _rows(120, "simulator_drifted", 4))
    append_interactions(rows)
    return rows


def test_reference_uses_only_real_and_normal_rows(client, tmp_path):
    rows = _c4_to_c6_window()
    res = client.post("/telemetry/reference/from-window")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["reference_rows"] == 256 and body["window_rows"] == 536
    assert body["breakdown"]["real_attempts"] == 16
    assert body["breakdown"]["normal_simulated"] == 240
    assert body["breakdown"]["excluded"] == {"simulator_struggling": 160, "simulator_drifted": 120}
    assert "16 real quiz answers + 240 normal simulated students" in body["message"]
    assert "280 stress-test or diagnostic rows excluded" in body["message"]
    ref = pd.read_csv(tmp_path / "drift" / "active_reference.csv")
    assert len(ref) == 256
    # Exactly the real + normal rows, in order (works with or without the DVC data)
    keep = ("live_assessment", "simulator_normal")
    kept = pd.DataFrame([r for r in rows if r["source"] in keep])
    assert ref["attempt_count"].tolist() == pytest.approx(kept["attempt_count"].tolist())
    assert ref["attempt_count"].mean() < pd.DataFrame(rows)["attempt_count"].mean()
    status = json.loads((tmp_path / "drift" / "latest_status.json").read_text())
    assert status["reference_breakdown"]["excluded_total"] == 280
    assert status["watermark_rows"] == 536


def test_reference_refused_when_only_stress_cohorts(client, tmp_path):
    append_interactions(_rows(300, "simulator_struggling", 5) + _rows(200, "simulator_drifted", 6))
    res = client.post("/telemetry/reference/from-window")
    assert res.status_code == 400
    detail = res.json()["detail"]
    assert "found 0" in detail and "never become the reference" in detail
    assert not (tmp_path / "drift" / "active_reference.csv").exists()
    assert client.get("/telemetry/summary").json()["window_interactions_count"] == 500


def test_normal_students_are_not_drifted_against_the_new_reference(client, tmp_path):
    """The reported 86% false drift: +80 normal students after C8 must now look normal."""
    if not (REPO_ROOT / "models" / "baseline_model.pkl").exists():
        pytest.skip("needs the DVC baseline model")
    _c4_to_c6_window()
    assert client.post("/telemetry/reference/from-window").status_code == 200
    res = client.post("/telemetry/simulate", json={
        "profile": "normal", "count": 80, "seed": 11, "run_drift_check": True,
    })
    assert res.status_code == 200, res.text
    assert res.json()["dataset_drifted"] is False
    snap = json.loads((tmp_path / "drift" / "latest_drift_summary.json").read_text())
    assert snap["n_reference"] == 256 and snap["n_current"] == 80
    assert snap["weighted_drift_share"] < 0.3  # was 0.86 with the stress cohorts included


def test_reference_is_persisted_and_restored_after_restart(client, tmp_path, monkeypatch):
    import app.main as main
    import src.artifact_store as store

    monkeypatch.setattr(store, "LOCAL_ARTIFACTS_DIR", tmp_path / "blob")
    monkeypatch.setattr(store, "is_azure_blob_configured", lambda: True)
    _c4_to_c6_window()
    assert client.post("/telemetry/reference/from-window").status_code == 200
    status = json.loads((tmp_path / "drift" / "latest_status.json").read_text())
    assert status["reference_uri"] and Path(status["reference_uri"]).exists()

    ref_csv = tmp_path / "drift" / "active_reference.csv"
    ref_csv.unlink()  # a new container has an empty disk
    main._restore_active_reference()
    assert len(pd.read_csv(ref_csv)) == 256


def test_quiet_check_keeps_window_approved_model_and_reference(tmp_path, monkeypatch):
    """'skipped_no_drift' used to drop watermark_rows and active_artifact_uri."""
    from src.retrain import retrain_cycle

    baseline = REPO_ROOT / "models" / "baseline_model.pkl"
    if not baseline.exists():
        pytest.skip("needs the DVC baseline model")
    live_csv = tmp_path / "live.csv"
    monkeypatch.setenv("LIVE_INTERACTIONS_PATH", str(live_csv))
    monkeypatch.setenv("DATABASE_URL", "")
    append_interactions(_rows(90, "simulator_normal", 7), buffer_path=live_csv)
    drift_dir = tmp_path / "drift"
    drift_dir.mkdir()
    generate_simulated_batch("normal", 400, seed=8).to_csv(
        drift_dir / "active_reference.csv", index=False
    )
    prev = {
        "status": "promoted", "watermark_rows": 10,
        "active_artifact_path": str(baseline),
        "active_artifact_uri": "az://models/approved_20261129.pkl",
        "active_model_version": "random_forest_retrained_v8",
        "reference_source": "live_window", "reference_uri": "az://models/drift_reference_x.csv",
    }
    status_file = drift_dir / "latest_status.json"
    status_file.write_text(json.dumps(prev))
    res = retrain_cycle(
        ref_path=str(tmp_path / "none.csv"), cur_path=str(live_csv),
        test_path=str(tmp_path / "none.csv"), from_live=True, force=False, register=False,
        output_dir=drift_dir, status_path=status_file, challenger_path=tmp_path / "c.pkl",
        promoted_path=tmp_path / "p.pkl", tracking_uri=f"sqlite:///{tmp_path / 'm.db'}",
        experiment_name="quiet_check",
    )
    assert res["status"] == "skipped_no_drift"
    saved = json.loads(status_file.read_text())
    for key in ("watermark_rows", "active_artifact_uri", "active_model_version",
                "reference_uri", "reference_source"):
        assert saved[key] == prev[key], key


def test_approved_model_restored_even_when_latest_status_is_not_promoted(tmp_path, monkeypatch):
    import app.main as main

    calls: dict = {}
    monkeypatch.setattr(main, "REPO_ROOT", tmp_path)
    (tmp_path / "models").mkdir()
    monkeypatch.setattr(main, "_get_latest_retrain_status", lambda d: {
        "status": "skipped_no_drift", "active_artifact_uri": "az://models/approved_x.pkl",
        "active_model_version": "random_forest_retrained_v8",
    })
    monkeypatch.setattr(main.ModelArtifactStore, "download_model",
                        lambda self, uri, dest: Path(dest).write_bytes(b"pkl") and Path(dest))
    monkeypatch.setattr(main, "reload_active_model",
                        lambda **kw: calls.update(kw) or {"status": "reloaded"})
    main._restore_operator_approved_model()
    assert calls.get("version_label") == "random_forest_retrained_v8"

    calls.clear()  # rollback / reset clear the URI: nothing is restored
    monkeypatch.setattr(main, "_get_latest_retrain_status",
                        lambda d: {"status": "rolled_back", "active_artifact_uri": None})
    main._restore_operator_approved_model()
    assert calls == {}
