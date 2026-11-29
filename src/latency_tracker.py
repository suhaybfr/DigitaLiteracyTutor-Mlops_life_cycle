"""Rolling millisecond latency quantile tracker & Prometheus gauge exporter.

Tracks sliding-window (last 250 samples) ``p50``, ``p95``, ``p99``, and ``last``
latencies in milliseconds across inference, XAI, assessment, RAG tutor, and
PostgreSQL operations, exporting ``service_latency_ms{component, quantile}`` so
Grafana dashboards always render live millisecond curves without ``No data`` gaps.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Any, Deque, Dict

import numpy as np

COMPONENTS = (
    "predict",
    "predict_explain",
    "predict_batch",
    "assessment_submit",
    "tutor_ask",
    "db_query",
)
QUANTILES = ("p50", "p95", "p99", "last")
LATENCY_WINDOW = 250

# p95 targets (ms) used for SLA badges in the UI; HTTP routes are "METHOD /path".
_SLA_P95_MS: Dict[str, float] = {
    "predict": 50.0,
    "predict_explain": 150.0,
    "predict_batch": 500.0,
    "assessment_submit": 800.0,
    "tutor_ask": 6000.0,
    "db_query": 400.0,
    "POST /tutor/ask": 6000.0,
    "POST /tutor/documents": 45000.0,
    "POST /telemetry/simulate": 8000.0,
    "POST /telemetry/check-drift": 8000.0,
    "POST /model/retrain": 120000.0,
    "POST /telemetry/reset": 15000.0,
}
_DEFAULT_ROUTE_SLA_MS = 500.0

_lock = threading.Lock()
_windows: Dict[str, Deque[float]] = {c: deque(maxlen=LATENCY_WINDOW) for c in COMPONENTS}


def latency_sla_ms(component: str) -> float:
    """p95 latency target in ms for a component or ``"METHOD /route"``."""
    return _SLA_P95_MS.get(component, _DEFAULT_ROUTE_SLA_MS)


def reset_latency_windows() -> None:
    """Forget all samples (tests / Full Demo Reset). Prometheus gauges keep last values."""
    with _lock:
        for key in list(_windows):
            _windows[key] = deque(maxlen=LATENCY_WINDOW)


_gauge: Any = None


def _get_latency_gauge() -> Any:
    global _gauge
    if _gauge is not None:
        return _gauge
    try:
        from prometheus_client import REGISTRY, Gauge

        existing = getattr(REGISTRY, "_names_to_collectors", {}).get("service_latency_ms")
        if existing is not None:
            _gauge = existing
        else:
            _gauge = Gauge(
                "service_latency_ms",
                "Rolling endpoint and database latency quantiles in milliseconds",
                ["component", "quantile"],
            )
    except Exception:
        _gauge = None
    return _gauge


def observe_latency_ms(component: str, duration_ms: float) -> Dict[str, float]:
    """Record a latency observation in milliseconds and update Prometheus gauges."""
    ms = max(0.0, float(duration_ms))
    with _lock:
        buf = _windows.setdefault(component, deque(maxlen=LATENCY_WINDOW))
        buf.append(ms)
        arr = np.asarray(buf, dtype=float)

    stats = {
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "last": round(ms, 3),
    }
    gauge = _get_latency_gauge()
    if gauge is not None:
        for q_name, q_val in stats.items():
            try:
                gauge.labels(component=component, quantile=q_name).set(q_val)
            except Exception:
                pass
    return stats


def get_latency_summary() -> Dict[str, Dict[str, float]]:
    """Return current rolling millisecond quantiles for all tracked components."""
    out: Dict[str, Dict[str, float]] = {}
    with _lock:
        snapshot = {k: list(v) for k, v in _windows.items() if v}
    for comp, vals in snapshot.items():
        arr = np.asarray(vals, dtype=float)
        out[comp] = {
            "count": len(vals),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "last_ms": round(float(vals[-1]), 3),
        }
    return out
