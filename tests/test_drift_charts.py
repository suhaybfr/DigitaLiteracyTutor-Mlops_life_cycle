"""Dark drift report + per-feature charts render valid SVG/HTML from a drift summary."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pandas as pd

from src.drift_charts import distribution_svg, render_drift_report_html, trend_svg
from src.drift_explain import build_feature_details
from src.features import ENGINEERED_FEATURES
from src.telemetry import generate_simulated_batch


def _summary() -> dict:
    ref = generate_simulated_batch("normal", 300, seed=1)
    cur = generate_simulated_batch("drifted", 120, seed=2)
    flags = {f: f in ("attempt_count", "hint_count") for f in ENGINEERED_FEATURES}
    details = build_feature_details(ref, cur, ENGINEERED_FEATURES, flags)
    for d in details.values():
        d["weight"] = 1 / len(ENGINEERED_FEATURES)
    return {
        "tag": "sim_drifted <check>", "timestamp": "2026-11-29T00:00:00Z", "engine": "scipy",
        "drift_share": 2 / 11, "weighted_drift_share": 0.42, "alarm_threshold": 0.3,
        "dataset_drifted": True, "n_reference": 300, "n_current": 120, "low_sample": False,
        "feature_details": details, "prediction_drift": None,
        "model_drift": {
            "model_drift_detected": True,
            "per_class": {"struggling": {"evaluated": True, "recall_reference": 0.84,
                                         "recall_current": 0.41, "n_current": 60,
                                         "drifted": True}},
            "balanced_accuracy_reference": 0.91, "balanced_accuracy_current": 0.66,
        },
    }


def test_feature_charts_are_valid_svg_for_numeric_and_binary_features():
    s = _summary()
    for feat in ("attempt_count", "bottom_hint", "user_prev_acc"):
        d = s["feature_details"][feat]
        assert len(d["trend"]["cur_mean"]) == 40 and d["trend"]["ref_std"] >= 0
        for svg in (distribution_svg(feat, d, "perc"), distribution_svg(feat, d, "abs"),
                    trend_svg(feat, d)):
            assert svg and ET.fromstring(svg).tag.endswith("svg")


def test_report_page_has_every_feature_verdict_and_escapes_text():
    page = render_drift_report_html(_summary())
    assert page.startswith("<!DOCTYPE html>") and "<script" not in page
    assert "Performance drift" in page and "84%" in page and "41%" in page
    assert page.count("<details>") == len(ENGINEERED_FEATURES)
    assert "sim_drifted &lt;check&gt;" in page  # user-controlled text is escaped
    assert render_drift_report_html({"feature_details": {}}) is None


def test_trend_needs_two_live_points():
    one = build_feature_details(pd.DataFrame({"attempt_count": [1.0, 2.0, 3.0]}),
                                pd.DataFrame({"attempt_count": [2.0]}),
                                ["attempt_count"], {})["attempt_count"]
    assert trend_svg("attempt_count", one) is None
