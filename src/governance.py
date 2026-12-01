"""Governance controls enforced in code.

* **Decision audit trail:** every human model decision (approve / reject / rollback) is
  recorded with who made it, why, when, and the evidence it was based on: in the
  ``model_decisions`` store (Supabase or local file) and as tags in MLflow (model version
  for approvals, candidate run for rejections).
* **PII scrubbing:** student text is masked (emails, phone numbers, long digit runs) before
  anything is sent to the external LLM.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

ACTIONS = ("approve", "reject", "rollback")
NOT_PROVIDED = "not provided"


def _clean(text: Optional[str], limit: int) -> str:
    return " ".join(str(text or "").split())[:limit]


def evidence_from_comparison(comparison: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Compact champion-vs-candidate numbers a decision was based on."""
    if not comparison:
        return {}
    out: dict[str, Any] = {
        "champion_version": comparison.get("champion_version"),
        "training_data": comparison.get("training_data"),
    }
    for key, label in (("live_holdout", "new_students"), ("held_out", "original_test")):
        block = comparison.get(key) or {}
        champ, cand = block.get("champion") or {}, block.get("candidate") or {}
        if champ and cand:
            out[label] = {
                "n": cand.get("n"),
                "f1": [champ.get("f1_score"), cand.get("f1_score")],
                "struggling_recall": [champ.get("class0_recall"), cand.get("class0_recall")],
            }
    try:
        from src.model_comparison import candidate_recommendation

        out["recommendation"] = candidate_recommendation(comparison).get("decision")
    except Exception:
        pass
    return out


def build_decision(
    action: str,
    *,
    operator: Optional[str],
    reason: Optional[str],
    model_version: Optional[str] = None,
    previous_version: Optional[str] = None,
    comparison: Optional[dict[str, Any]] = None,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    if action not in ACTIONS:
        raise ValueError(f"unknown decision action {action!r}")
    return {
        "id": uuid.uuid4().hex,
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "action": action,
        "operator": _clean(operator, 80) or NOT_PROVIDED,
        "reason": _clean(reason, 500) or NOT_PROVIDED,
        "model_version": model_version,
        "previous_version": previous_version,
        "evidence": evidence_from_comparison(comparison),
        **(extra or {}),
    }


def record_decision(decision: dict[str, Any]) -> bool:
    """Append to the audit trail. Never raises: a storage hiccup must not undo a deploy."""
    try:
        from src.storage import get_storage

        get_storage().append_decision(decision)
        return True
    except Exception as exc:
        print(f"[Governance] WARNING: decision not recorded ({exc})")
        return False


def list_decisions(limit: int = 20) -> list[dict[str, Any]]:
    from src.storage import get_storage

    return get_storage().list_decisions(limit=limit)


def tag_registry_version(
    tracking_uri: str, model_name: str, version: str, decision: dict[str, Any]
) -> bool:
    """Write the approval onto the MLflow model version (who / when / why / evidence)."""
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=tracking_uri)
        ev = decision.get("evidence") or {}
        tags = {
            "approved_by": decision["operator"],
            "approved_at": decision["at"],
            "approval_reason": decision["reason"],
            "approval_id": decision["id"],
            "previous_champion": str(decision.get("previous_version") or ""),
            "recommendation": str(ev.get("recommendation", "")),
        }
        for k, v in tags.items():
            client.set_model_version_tag(model_name, str(version), k, str(v)[:5000])
        return True
    except Exception as exc:
        print(f"[Governance] Notice: registry tags not written ({exc})")
        return False


def tag_candidate_run(tracking_uri: str, run_id: str, decision: dict[str, Any]) -> bool:
    """Write a rejection onto the candidate's MLflow run."""
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=tracking_uri)
        for k, v in (("decision", "rejected"), ("decided_by", decision["operator"]),
                     ("decided_at", decision["at"]), ("decision_reason", decision["reason"]),
                     ("decision_id", decision["id"])):
            client.set_tag(run_id, k, str(v)[:5000])
        return True
    except Exception as exc:
        print(f"[Governance] Notice: candidate run tags not written ({exc})")
        return False


# --------------------------------------------------------------------------- privacy
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{8,}\d)(?!\w)")
_LONG_DIGITS = re.compile(r"(?<!\d)\d{9,}(?!\d)")


def scrub_pii(text: Optional[str]) -> str:
    """Mask emails, phone numbers and long digit runs (IDs, card numbers) in free text."""
    if not text:
        return text or ""
    out = _EMAIL.sub("[email removed]", str(text))
    out = _PHONE.sub("[number removed]", out)
    return _LONG_DIGITS.sub("[number removed]", out)


# --------------------------------------------------------------------------- policy as code
POLICY_PATH = "governance_policy.yaml"
MUTATING_ROUTES = (
    "/model/reload", "/model/retrain", "/model/shadow/deploy", "/model/shadow/promote",
    "/model/shadow/clear", "/telemetry/reset", "/telemetry/simulate",
    "/telemetry/reference/from-window", "/students/{student_id}",
)


def _route_block(source: str, path: str) -> str:
    """Decorator + signature text for the route serving ``path`` ('' if absent)."""
    i = source.find(f'"{path}"')
    while i != -1:
        start = source.rfind("@app.", 0, i)
        end = source.find("def ", i)
        if start != -1 and end != -1 and source.count("\n", start, i) <= 4:
            return source[start:source.find("\n", end)]
        i = source.find(f'"{path}"', i + 1)
    return ""


def check_policy(repo_root: str = ".", policy_path: str = POLICY_PATH) -> list[dict[str, Any]]:
    """Verify the project still meets governance_policy.yaml. Returns one row per check."""
    from pathlib import Path

    import yaml

    root = Path(repo_root)
    policy = yaml.safe_load((root / policy_path).read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []

    def add(step: str, name: str, ok: bool, detail: str = "") -> None:
        rows.append({"step": step, "check": name, "ok": bool(ok), "detail": detail})

    tier = (policy.get("risk_tier") or {})
    add("1 risk tiering & policy", "risk tier and rationale declared",
        tier.get("tier") in ("low", "medium", "high") and len(tier.get("rationale", "")) > 40,
        f"tier={tier.get('tier')}")
    add("1 risk tiering & policy", "out-of-scope uses listed", bool(tier.get("out_of_scope_uses")))

    for rel in policy.get("required_artifacts", []):
        add("5 documentation", f"artefact exists: {rel}", (root / rel).exists())

    from src.validate_model import DEFAULT_THRESHOLDS as T

    mins = policy.get("quality_gate_minimums") or {}
    for k, v in (mins.get("floors") or {}).items():
        add("4 validation & bias", f"gate {k} >= {v}", float(T.get(k, -1)) >= float(v),
            f"gate={T.get(k)}")
    for k, v in (mins.get("ceilings") or {}).items():
        add("4 validation & bias", f"gate {k} <= {v}", float(T.get(k, 1e9)) <= float(v),
            f"gate={T.get(k)}")

    main_src = (root / "app" / "main.py").read_text(encoding="utf-8")
    if (policy.get("approval") or {}).get("require_operator"):
        add("6 registry & approval", "promotion requires operator + reason",
            "def shadow_promote(body: Optional[OperatorDecision]" in main_src
            and "Promotion needs the operator's name and a reason" in main_src)
    add("6 registry & approval", "decision log endpoint exposed",
        bool(_route_block(main_src, "/model/decisions")))
    if (policy.get("deployment") or {}).get("admin_key_on_mutating_routes"):
        for route in MUTATING_ROUTES:
            block = _route_block(main_src, route)
            add("7 deployment & security", f"admin key on {route}",
                bool(block) and "require_admin_api_key" in block)

    mon = policy.get("monitoring") or {}
    from src.drift_explain import drift_alarm_threshold

    add("8 monitoring & retraining", "drift alarm matches policy",
        abs(drift_alarm_threshold() - float(mon.get("drift_alarm_weighted_share", -1))) < 1e-9,
        f"engine={drift_alarm_threshold()}")
    deploy = (root / "infra" / "deploy_azure.sh").read_text(encoding="utf-8")
    add("8 monitoring & retraining", "retrain schedule matches policy",
        f'"{mon.get("retrain_schedule")}"' in deploy)

    priv = policy.get("privacy") or {}
    if priv.get("pii_scrub_before_llm"):
        add("2 data governance", "PII scrubbed before the LLM",
            "[email removed]" in scrub_pii("x a.b@c.io") and "_scrub_request(body)" in
            (root / "app" / "tutor.py").read_text(encoding="utf-8"))
    if priv.get("right_to_erasure_route"):
        add("2 data governance", "right-to-erasure route exists",
            bool(_route_block(main_src, priv["right_to_erasure_route"])))
    add("2 data governance", "data versioned with DVC",
        (root / "dvc.lock").exists() and (root / "data" / "processed").exists())
    add("3 experiment tracking", "hyperparameters + seeds in params.yaml",
        "random_state" in (root / "params.yaml").read_text(encoding="utf-8"))
    return rows


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Governance policy check (policy as code).")
    ap.add_argument("--check", action="store_true", help="verify governance_policy.yaml")
    ap.add_argument("--root", default=".")
    args = ap.parse_args(argv)
    if not args.check:
        ap.print_help()
        return 0
    rows = check_policy(args.root)
    for r in rows:
        print(f"[{'PASS' if r['ok'] else 'FAIL'}] step {r['step']:<28} {r['check']}"
              + (f"  ({r['detail']})" if r["detail"] else ""))
    failed = [r for r in rows if not r["ok"]]
    print(f"[Governance] {len(rows) - len(failed)}/{len(rows)} policy checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
