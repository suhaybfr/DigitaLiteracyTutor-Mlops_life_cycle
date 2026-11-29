"""Publish the repo's Grafana dashboards to Grafana Cloud (or any Grafana) in one command.

Usage::

    GRAFANA_URL=https://<stack>.grafana.net \\
    GRAFANA_SA_TOKEN=<service-account token with Editor role> \\
    .venv/bin/python scripts/publish_grafana_dashboards.py

The repo JSON references the local provisioning datasource UID ``prometheus``. Grafana
Cloud's hosted Prometheus has a different UID (e.g. ``grafanacloud-prom``), so this script
rewrites every datasource reference to ``GRAFANA_DATASOURCE_UID``, or auto-detects the
first Prometheus datasource when that is unset. Existing dashboards with the same ``uid``
are overwritten in place, so links such as ``/d/student-perf-mlops`` keep working.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = REPO_ROOT / "monitoring" / "grafana" / "dashboards"


def _rewrite_datasource(node: Any, uid: str) -> Any:
    if isinstance(node, dict):
        out = {}
        for key, val in node.items():
            if key == "datasource" and isinstance(val, dict) and val.get("type") == "prometheus":
                out[key] = {"type": "prometheus", "uid": uid}
            else:
                out[key] = _rewrite_datasource(val, uid)
        return out
    if isinstance(node, list):
        return [_rewrite_datasource(v, uid) for v in node]
    return node


def _detect_prometheus_uid(base: str, headers: dict[str, str]) -> str:
    resp = requests.get(f"{base}/api/datasources", headers=headers, timeout=20)
    if resp.status_code in (401, 403):
        # Editor service accounts often cannot list datasources; Grafana Cloud's default
        # hosted Prometheus datasource UID is "grafanacloud-prom".
        print("Cannot list datasources (HTTP %d); using 'grafanacloud-prom'." % resp.status_code)
        return "grafanacloud-prom"
    resp.raise_for_status()
    proms = [d for d in resp.json() if d.get("type") == "prometheus"]
    if not proms:
        raise SystemExit("No Prometheus datasource found; set GRAFANA_DATASOURCE_UID.")
    # Prefer Grafana Cloud's hosted metrics datasource
    proms.sort(key=lambda d: (not str(d.get("uid", "")).startswith("grafanacloud"), d["name"]))
    return str(proms[0]["uid"])


_DASH_API = "apis/dashboard.grafana.app/v1beta1/namespaces/{ns}/dashboards"


def _detect_namespace(base: str, headers: dict[str, str]) -> str:
    """Grafana 12+ exposes dashboards via the app-platform API (``stacks-<id>`` in Cloud)."""
    try:
        resp = requests.get(f"{base}/api/frontend/settings", headers=headers, timeout=20)
        ns = str(resp.json().get("namespace") or "") if resp.ok else ""
    except (requests.RequestException, ValueError):
        return ""
    if not ns:
        return ""
    probe = requests.get(
        f"{base}/{_DASH_API.format(ns=ns)}?limit=1", headers=headers, timeout=20
    )
    return ns if probe.ok else ""


def _publish_app_platform(
    base: str, headers: dict[str, str], ns: str, dash: dict[str, Any], folder_uid: str
) -> tuple[bool, str]:
    """Create or update in place (same uid => same /d/<uid> URL) on Grafana 12+."""
    uid = str(dash["uid"])
    url = f"{base}/{_DASH_API.format(ns=ns)}"
    existing = requests.get(f"{url}/{uid}", headers=headers, timeout=30)
    metadata: dict[str, Any] = {"name": uid}
    if existing.ok:
        cur_meta = existing.json().get("metadata", {})
        metadata["resourceVersion"] = cur_meta.get("resourceVersion")
        if cur_meta.get("annotations"):
            metadata["annotations"] = cur_meta["annotations"]
    if folder_uid:
        metadata.setdefault("annotations", {})["grafana.app/folder"] = folder_uid
    body = {
        "apiVersion": "dashboard.grafana.app/v1beta1",
        "kind": "Dashboard",
        "metadata": metadata,
        "spec": dash,
    }
    if existing.ok:
        resp = requests.put(f"{url}/{uid}", headers=headers, json=body, timeout=30)
    else:
        resp = requests.post(url, headers=headers, json=body, timeout=30)
    return resp.ok, f"HTTP {resp.status_code} {resp.text[:200]}"


def _publish_legacy(
    base: str, headers: dict[str, str], dash: dict[str, Any], folder_uid: str
) -> tuple[bool, str]:
    body: dict[str, Any] = {"dashboard": dash, "overwrite": True, "message": "repo publish"}
    if folder_uid:
        body["folderUid"] = folder_uid
    resp = requests.post(f"{base}/api/dashboards/db", headers=headers, json=body, timeout=30)
    return resp.ok, f"HTTP {resp.status_code} {resp.text[:200]}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder-uid", default=os.environ.get("GRAFANA_FOLDER_UID", ""))
    parser.add_argument("--dry-run", action="store_true", help="Print what would be sent")
    args = parser.parse_args(argv)

    base = os.environ.get("GRAFANA_URL", "").strip().rstrip("/")
    token = os.environ.get("GRAFANA_SA_TOKEN", "").strip()
    if not base or (not token and not args.dry_run):
        print("Set GRAFANA_URL and GRAFANA_SA_TOKEN (service account, Editor role).")
        return 2
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    ds_uid = os.environ.get("GRAFANA_DATASOURCE_UID", "").strip()
    if not ds_uid:
        ds_uid = "grafanacloud-prom" if args.dry_run else _detect_prometheus_uid(base, headers)

    namespace = "" if args.dry_run else _detect_namespace(base, headers)
    failures = 0
    for path in sorted(DASHBOARD_DIR.glob("*.json")):
        dash = _rewrite_datasource(json.loads(path.read_text(encoding="utf-8")), ds_uid)
        dash.pop("id", None)
        if args.dry_run:
            print(f"[dry-run] {path.name} -> uid={dash.get('uid')} datasource={ds_uid}")
            continue
        if namespace:
            ok, detail = _publish_app_platform(base, headers, namespace, dash, args.folder_uid)
        else:
            ok, detail = _publish_legacy(base, headers, dash, args.folder_uid)
        if ok:
            print(f"Published {path.name}: {base}/d/{dash.get('uid')}")
        else:
            failures += 1
            print(f"FAILED {path.name}: {detail}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
