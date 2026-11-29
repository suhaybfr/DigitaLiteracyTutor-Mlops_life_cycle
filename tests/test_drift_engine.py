"""Offline tests for the unified drift engine, weighting, DagsHub logging guard, and tools."""

from __future__ import annotations

import xml.dom.minidom

import numpy as np
import pandas as pd
import pytest

from src.drift_explain import (
    feature_drift_test,
    model_importance_weights,
    reset_weight_cache,
)
from src.features import ENGINEERED_FEATURES

FEATS = list(ENGINEERED_FEATURES)


def _frame(n: int, seed: int, shift: dict[str, float] | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f: rng.normal(0.5, 0.15, n) for f in FEATS})
    for flag in ("bottom_hint", "is_rapid_guess", "is_skill_unmapped"):
        df[flag] = (rng.random(n) < 0.15).astype(float)
    for col, delta in (shift or {}).items():
        if col in ("bottom_hint", "is_rapid_guess", "is_skill_unmapped"):
            df[col] = (rng.random(n) < 0.15 + delta).astype(float)
        else:
            df[col] = df[col] + delta
    return df


def test_binary_features_use_chi_square_and_continuous_use_ks():
    rng = np.random.default_rng(0)
    ref = (rng.random(2000) < 0.15).astype(float)
    cur = (rng.random(300) < 0.60).astype(float)
    t = feature_drift_test(ref, cur)
    assert t["test"] == "chi2" and t["drifted"] is True
    assert t["effect"] == pytest.approx(abs(cur.mean() - ref.mean()), abs=1e-3)

    cont = feature_drift_test(rng.normal(0, 1, 2000), rng.normal(1, 1, 300))
    assert cont["test"] == "ks" and cont["drifted"] is True


def test_effect_floor_blocks_trivial_but_significant_shifts():
    rng = np.random.default_rng(1)
    # Huge samples make a tiny shift "significant"; the effect floor must still say no
    t = feature_drift_test(rng.normal(0, 1, 200_000), rng.normal(0.05, 1, 200_000))
    assert t["p_value"] < 0.05 and t["effect"] < 0.10 and t["drifted"] is False


def test_importance_weights_fall_back_to_equal_and_normalise(tmp_path):
    reset_weight_cache()
    w = model_importance_weights(FEATS, model_path=tmp_path / "missing.pkl")
    assert w == pytest.approx({f: 1 / len(FEATS) for f in FEATS})

    class FakeModel:
        feature_importances_ = np.arange(1, len(FEATS) + 1, dtype=float)
        feature_names_in_ = np.array(FEATS)

    w2 = model_importance_weights(FEATS, model=FakeModel())
    assert sum(w2.values()) == pytest.approx(1.0)
    assert w2[FEATS[-1]] > w2[FEATS[0]]


def test_weighted_alarm_ignores_drift_in_features_the_model_does_not_use(tmp_path):
    from src.monitoring import compute_drift_report

    weights = {f: 0.0 for f in FEATS}
    weights.update({"attempt_count": 0.6, "hint_count": 0.4})
    ref = _frame(2000, 0)
    # Three low-weight features shift strongly: 27% of features, but 0% of model weight
    benign = _frame(300, 1, {"log_opportunity": 0.4, "skill_difficulty": 0.4,
                             "log_response_time": 0.4, "is_skill_unmapped": 0.4})
    res = compute_drift_report(ref, benign, output_dir=str(tmp_path), tag="benign",
                               _save_to_db=False, feature_weights=weights)
    assert res["drifted_features_count"] >= 3
    assert res["weighted_drift_share"] == pytest.approx(0.0)
    assert res["dataset_drifted"] is False

    harmful = _frame(300, 2, {"attempt_count": 0.4})
    res2 = compute_drift_report(ref, harmful, output_dir=str(tmp_path), tag="harmful",
                                _save_to_db=False, feature_weights=weights)
    assert res2["drifted_features_count"] == 1
    assert res2["weighted_drift_share"] == pytest.approx(0.6)
    assert res2["dataset_drifted"] is True
    d = res2["feature_details"]
    assert d["attempt_count"]["weight"] == pytest.approx(0.6)
    assert d["is_skill_unmapped"]["test"] == "chi2"


def test_small_window_is_flagged_as_indicative(tmp_path):
    from src.drift_explain import build_drift_narrative
    from src.monitoring import compute_drift_report

    res = compute_drift_report(_frame(2000, 0), _frame(12, 3, {"attempt_count": 0.6}),
                               output_dir=str(tmp_path), tag="tiny", _save_to_db=False)
    assert res["low_sample"] is True
    import json

    summary = json.loads(open(res["latest_summary_path"]).read())
    nar = build_drift_narrative(summary)
    assert any("little statistical power" in r for r in nar["reasons"])


def test_drift_logging_is_a_noop_offline(monkeypatch):
    from src.monitoring import drift_mlflow_logging_enabled, log_drift_check_to_mlflow

    monkeypatch.setenv("MLFLOW_OFFLINE", "1")
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "u")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "p")
    assert drift_mlflow_logging_enabled() is False
    assert log_drift_check_to_mlflow({"tag": "x"}) is None
    monkeypatch.setenv("MLFLOW_OFFLINE", "0")
    monkeypatch.setenv("DRIFT_MLFLOW_LOGGING", "0")
    assert drift_mlflow_logging_enabled() is False


def test_drift_svg_escapes_text_and_is_valid(tmp_path):
    import json

    from src.comparison_svg import render_drift_svg
    from src.monitoring import compute_drift_report

    res = compute_drift_report(_frame(2000, 0), _frame(300, 4, {"hint_count": 0.5}),
                               output_dir=str(tmp_path), tag="svg<&>", _save_to_db=False)
    svg = render_drift_svg(json.loads(open(res["latest_summary_path"]).read()))
    xml.dom.minidom.parseString(svg)
    assert "p &lt; 0.001" in svg and "model weight drifted" in svg


def test_comparison_tool_metrics_behave():
    from scripts.compare_drift_tools import js_distance, psi, wasserstein_normed

    rng = np.random.default_rng(5)
    a = rng.normal(0, 1, 3000)
    same, shifted = rng.normal(0, 1, 3000), rng.normal(1, 1, 3000)
    assert psi(a, same) < 0.05 < 0.2 < psi(a, shifted)
    assert wasserstein_normed(a, same) < 0.1 < wasserstein_normed(a, shifted)
    assert js_distance(a, same) < 0.1 < js_distance(a, shifted)
