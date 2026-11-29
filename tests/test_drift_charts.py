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


def _figs(page: str) -> dict:
    import json
    import re

    blob = re.search(r"<script type='application/json' id='figs'>(.*?)</script>", page, re.S)
    return json.loads(blob.group(1))


def test_interactive_drift_page_is_self_contained_and_has_both_tabs_per_feature():
    from src.interactive_charts import drift_page

    page = drift_page(_summary())
    assert page and "plotly.js v2" in page  # vendored library inlined, no CDN needed
    figs = _figs(page)
    n = len(ENGINEERED_FEATURES)
    assert sum(k.startswith("d") for k in figs) == n          # data distribution per column
    assert sum(k.startswith("t") for k in figs) == n          # data drift over time per column
    assert "perf" in figs                                      # model performance section
    dist = next(v for k, v in figs.items() if k.startswith("d"))
    assert [b["label"] for b in dist["layout"]["updatemenus"][0]["buttons"]] == ["abs", "perc"]
    assert "sim_drifted &lt;check&gt;" in page and "<check>" not in page.split("<script")[0]


def test_interactive_model_comparison_page_scores_models_on_the_same_rows():
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    from src.interactive_charts import model_comparison_page, model_entry

    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] + rng.normal(scale=0.5, size=400) > 0).astype(int)
    a = LogisticRegression().fit(X, y)
    b = LogisticRegression(C=0.01).fit(X[:, :1], y)
    models = [model_entry("A", a, X, "#ed0400"),
              {**model_entry("B", b, X[:, :1], "#8c8c8c")}]
    page = model_comparison_page("t", "s", [("set", y, models)], importances={"f": 1.0})
    figs = _figs(page)
    assert {"s0m", "s0roc", "s0pr", "s0cal", "s0sep", "s0cm0", "s0cm1", "imp"} <= set(figs)
    assert "AUC" in figs["s0roc"]["data"][0]["name"]
    assert "</script>" not in page.split("id='figs'>")[1].split("</script>")[0]
