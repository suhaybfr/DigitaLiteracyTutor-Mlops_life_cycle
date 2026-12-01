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
