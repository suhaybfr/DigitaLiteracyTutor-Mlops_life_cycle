"""Zero-dependency Grafana Cloud OTLP/HTTP JSON metrics pusher.

Converts the active ``prometheus_client.REGISTRY`` (plus ``up{job="student-predictor-api"}=1``)
into OpenTelemetry OTLP/HTTP JSON and pushes it to Grafana Cloud's OTLP gateway
(e.g. ``https://otlp-gateway-prod-ap-south-1.grafana.net/otlp/v1/metrics``)
on a background daemon thread every ``GRAFANA_PUSH_INTERVAL_SECONDS`` (default 10 s, min 5 s),
plus an immediate debounced push whenever ``request_grafana_push()`` is called.

Gracefully no-ops when ``GRAFANA_OTLP_ENDPOINT``, ``GRAFANA_OTLP_USER``, or
``GRAFANA_OTLP_TOKEN`` is unset so offline CI and local dev make zero outbound calls.
"""

from __future__ import annotations

import math
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import requests

_pusher_started = False
_pusher_lock = threading.Lock()
_push_now = threading.Event()
# Coalesce bursts (e.g. simulate -> drift check -> retrain) into one push
_PUSH_DEBOUNCE_SECONDS = 1.0


def request_grafana_push() -> None:
    """Ask the background pusher to push right away (no-op when not running).

    Called after state changes (drift checks, simulated traffic, retrain, reload, reset) so
    Grafana Cloud reflects a demo action within seconds instead of the next interval tick.
    """
    if _pusher_started:
        _push_now.set()


def get_grafana_otlp_config() -> Optional[Dict[str, Any]]:
    endpoint = os.environ.get("GRAFANA_OTLP_ENDPOINT", "").strip()
    user = os.environ.get("GRAFANA_OTLP_USER", "").strip()
    token = os.environ.get("GRAFANA_OTLP_TOKEN", "").strip()
    if not (endpoint and user and token):
        return None
    try:
        interval = max(5, int(os.environ.get("GRAFANA_PUSH_INTERVAL_SECONDS", "10")))
    except ValueError:
        interval = 10
    job = (
        os.environ.get("GRAFANA_JOB_NAME", "student-predictor-api").strip()
        or "student-predictor-api"
    )
    return {
        "endpoint": endpoint,
        "user": user,
        "token": token,
        "interval": interval,
        "job": job,
    }


def _to_otlp_attributes(labels: Dict[str, Any], job: str) -> List[Dict[str, Any]]:
    merged = {"job": job}
    for k, v in (labels or {}).items():
        merged[str(k)] = str(v)
    return [{"key": k, "value": {"stringValue": v}} for k, v in merged.items()]


def build_otlp_payload_from_registry(
    registry: Any,
    job: str = "student-predictor-api",
    now_ns: Optional[int] = None,
) -> Dict[str, Any]:
    """Serialize all finite Prometheus registry samples into OTLP/HTTP JSON."""
    ts_str = str(now_ns if now_ns is not None else time.time_ns())
    grouped: Dict[str, List[Dict[str, Any]]] = {
        "up": [
            {
                "asDouble": 1.0,
                "timeUnixNano": ts_str,
                "attributes": _to_otlp_attributes({}, job),
            }
        ]
    }

    for family in registry.collect():
        for sample in family.samples:
            name = sample.name
            if (
                name.endswith("_created")
                or name.startswith("python_")
                or name.startswith("process_")
            ):
                continue
            try:
                val = float(sample.value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(val):
                continue
            grouped.setdefault(name, []).append(
                {
                    "asDouble": val,
                    "timeUnixNano": ts_str,
                    "attributes": _to_otlp_attributes(sample.labels, job),
                }
            )

    metrics = [
        {"name": metric_name, "gauge": {"dataPoints": points}}
        for metric_name, points in grouped.items()
        if points
    ]
    return {
        "resourceMetrics": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": job}},
                    ]
                },
                "scopeMetrics": [{"metrics": metrics}],
            }
        ]
    }


def push_prometheus_registry_to_grafana_otlp(
    registry: Any,
    pre_sync: Optional[Callable[[], None]] = None,
    timeout: int = 10,
) -> Dict[str, Any]:
    """Push a single snapshot of Prometheus metrics to Grafana Cloud OTLP gateway."""
    cfg = get_grafana_otlp_config()
    if cfg is None:
        return {"pushed": False, "reason": "not_configured"}

    if pre_sync is not None:
        try:
            pre_sync()
        except Exception:
            pass

    payload = build_otlp_payload_from_registry(registry, job=cfg["job"])
    try:
        resp = requests.post(
            cfg["endpoint"],
            auth=(cfg["user"], cfg["token"]),
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=timeout,
        )
        resp.raise_for_status()
        metric_count = len(payload["resourceMetrics"][0]["scopeMetrics"][0]["metrics"])
        return {"pushed": True, "status_code": resp.status_code, "metrics": metric_count}
    except Exception as exc:
        return {"pushed": False, "error": f"{type(exc).__name__}: {exc}"}


def start_grafana_metrics_pusher(
    registry: Any,
    pre_sync: Optional[Callable[[], None]] = None,
) -> bool:
    """Start the background Grafana Cloud metrics pusher once (no-op if unconfigured)."""
    global _pusher_started
    cfg = get_grafana_otlp_config()
    if cfg is None:
        return False
    with _pusher_lock:
        if _pusher_started:
            return False
        _pusher_started = True

    interval = int(cfg["interval"])

    def _loop() -> None:
        # Short initial delay so startup finishes loading model & gauges cleanly
        time.sleep(3)
        last_ok: Optional[bool] = None
        while True:
            try:
                res = push_prometheus_registry_to_grafana_otlp(registry, pre_sync=pre_sync)
            except Exception as exc:  # never let the pusher thread die
                res = {"pushed": False, "error": f"{type(exc).__name__}: {exc}"}
            ok = bool(res.get("pushed"))
            # Log only on state transitions (first push, failure, recovery) to avoid log spam
            if ok != last_ok:
                if ok:
                    print(f"[GrafanaPush] OK: pushed {res.get('metrics')} metrics", flush=True)
                else:
                    print(f"[GrafanaPush] WARN: push failing: {res.get('error')}", flush=True)
                last_ok = ok
            # Wake at the regular interval, or early when request_grafana_push() fires
            if _push_now.wait(timeout=interval):
                time.sleep(_PUSH_DEBOUNCE_SECONDS)
                _push_now.clear()

    thread = threading.Thread(target=_loop, name="grafana-otlp-pusher", daemon=True)
    thread.start()
    return True
