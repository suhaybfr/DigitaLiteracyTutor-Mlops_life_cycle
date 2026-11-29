"""Discord / generic webhook and SMTP email alerting with deduplication & resolution notices.

Two layers:

* ``send_alert_webhook`` — immediate, synchronous fan-out to the configured webhook
  (Discord Embed or generic JSON) **and** SMTP email. Used by ``POST /alerts/test``.
* ``notify_alert`` / ``resolve_alert`` — the production paging path. Alerts sharing a
  ``dedup_key`` are suppressed for ``ALERT_COOLDOWN_SECONDS`` (default 30 min) unless the
  severity escalates; once the condition clears a single "Resolved" notice is sent.
  Delivery runs on a short-lived non-daemon thread so request handlers never block on
  SMTP/Discord, while CLI jobs (the retrain worker) still flush before exiting.

Every function no-ops when neither webhook nor SMTP env vars are configured, so offline
CI and local development never make outbound network calls.
"""

from __future__ import annotations

import html as html_lib
import os
import smtplib
import threading
import time
from datetime import datetime, timezone
from email.message import EmailMessage
from typing import Any, Dict, Optional

import requests

SERVICE_NAME = "student-performance-api"

_SEVERITY_COLORS = {
    "critical": 0xDC2626,  # red
    "warning": 0xD97706,  # amber
    "info": 0x15803D,  # green
}
_SEVERITY_RANK = {"info": 0, "warning": 1, "critical": 2}
_DEFAULT_COOLDOWN_SECONDS = 1800.0

# Discord hard limits (https://discord.com/developers/docs/resources/message#embed-limits)
_DISCORD_TITLE_MAX = 256
_DISCORD_DESC_MAX = 4096
_DISCORD_FIELD_VALUE_MAX = 1024
_DISCORD_MAX_FIELDS = 25


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def get_alert_webhook_url() -> str:
    return (
        os.environ.get("ALERT_WEBHOOK_URL", "").strip()
        or os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    )


def get_email_alert_config() -> Optional[Dict[str, Any]]:
    """Return SMTP email alert config if all required env vars are set, else None."""
    to_addr = os.environ.get("ALERT_EMAIL_TO", "").strip()
    user = os.environ.get("SMTP_USER", "").strip()
    password = os.environ.get("SMTP_PASSWORD", "").strip()
    if not (to_addr and user and password):
        return None
    host = os.environ.get("SMTP_HOST", "smtp.gmail.com").strip() or "smtp.gmail.com"
    try:
        port = int(os.environ.get("SMTP_PORT", "465").strip() or "465")
    except ValueError:
        port = 465
    from_addr = os.environ.get("ALERT_EMAIL_FROM", "").strip() or user
    return {
        "host": host,
        "port": port,
        "user": user,
        "password": password,
        "from_addr": from_addr,
        "to_addr": to_addr,
    }


def is_alerts_configured() -> bool:
    return bool(get_alert_webhook_url() or get_email_alert_config())


def get_alert_cooldown_seconds() -> float:
    """Dedup window for repeated alerts (``ALERT_COOLDOWN_SECONDS``, default 1800)."""
    try:
        return max(0.0, float(os.environ.get("ALERT_COOLDOWN_SECONDS", "")))
    except ValueError:
        return _DEFAULT_COOLDOWN_SECONDS


def _environment_label() -> str:
    explicit = os.environ.get("ALERT_ENVIRONMENT", "").strip()
    if explicit:
        return explicit
    if os.environ.get("CONTAINER_APP_JOB_NAME"):
        return f"azure job · {os.environ['CONTAINER_APP_JOB_NAME']}"
    if os.environ.get("CONTAINER_APP_NAME"):
        return f"azure · {os.environ['CONTAINER_APP_NAME']}"
    return "local"


def _alert_links() -> Dict[str, str]:
    """Deep links rendered into alerts (only those that are configured)."""
    links: Dict[str, str] = {}
    grafana = os.environ.get("GRAFANA_URL", "").strip().rstrip("/")
    if grafana:
        uid = os.environ.get("GRAFANA_DASHBOARD_UID", "").strip() or "student-perf-mlops"
        links["Grafana dashboard"] = f"{grafana}/d/{uid}"
    api_base = os.environ.get("PUBLIC_BASE_URL", "").strip().rstrip("/")
    if not api_base and os.environ.get("CONTAINER_APP_NAME") and os.environ.get(
        "CONTAINER_APP_ENV_DNS_SUFFIX"
    ):
        api_base = (
            f"https://{os.environ['CONTAINER_APP_NAME']}."
            f"{os.environ['CONTAINER_APP_ENV_DNS_SUFFIX']}"
        )
    if api_base:
        links["Drift & retraining console"] = f"{api_base}/tutor/"
    return links


def _is_discord_webhook(url: str) -> bool:
    lower = url.lower()
    return "discord.com/api/webhooks/" in lower or "discordapp.com/api/webhooks/" in lower


def _norm_severity(severity: Optional[str]) -> str:
    sev = (severity or "warning").strip().lower()
    return sev if sev in _SEVERITY_RANK else "warning"


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------


def build_alert_payload(
    title: str,
    message: str,
    severity: str = "warning",
    fields: Optional[Dict[str, Any]] = None,
    webhook_url: str = "",
    action: Optional[str] = None,
) -> Dict[str, Any]:
    """Build either a Discord Embed payload or a generic JSON webhook payload."""
    sev = _norm_severity(severity)
    now_iso = datetime.now(timezone.utc).isoformat()
    env_label = _environment_label()
    links = _alert_links()
    if _is_discord_webhook(webhook_url):
        description = message.strip()
        if action:
            description += f"\n\n**Next step:** {action.strip()}"
        if links:
            description += "\n\n" + " · ".join(f"[{k}]({v})" for k, v in links.items())
        embed_fields = [
            {
                "name": _clip(str(k), 256),
                "value": _clip(str(v) if str(v).strip() else "—", _DISCORD_FIELD_VALUE_MAX),
                "inline": True,
            }
            for k, v in (fields or {}).items()
        ][:_DISCORD_MAX_FIELDS]
        return {
            "username": "MLOps Monitor",
            "embeds": [
                {
                    "title": _clip(f"[{sev.upper()}] {title}", _DISCORD_TITLE_MAX),
                    "description": _clip(description, _DISCORD_DESC_MAX),
                    "color": _SEVERITY_COLORS[sev],
                    "fields": embed_fields,
                    "footer": {"text": f"{SERVICE_NAME} · {env_label}"},
                    "timestamp": now_iso,
                }
            ],
        }

    return {
        "service": "student-performance-predictor",
        "environment": env_label,
        "severity": sev,
        "title": title,
        "message": message,
        "action": action,
        "fields": {str(k): v for k, v in (fields or {}).items()},
        "links": links,
        "timestamp": now_iso,
    }


def _build_email(
    title: str,
    message: str,
    severity: str,
    fields: Optional[Dict[str, Any]],
    action: Optional[str],
    cfg: Dict[str, Any],
) -> EmailMessage:
    sev = _norm_severity(severity)
    sev_upper = sev.upper()
    color = f"#{_SEVERITY_COLORS[sev]:06x}"
    now_txt = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    env_label = _environment_label()
    links = _alert_links()
    esc = html_lib.escape

    lines = [f"[{sev_upper}] {title}", "", message.strip()]
    if action:
        lines += ["", f"Next step: {action.strip()}"]
    if fields:
        lines += ["", "Details:"] + [f"  - {k}: {v}" for k, v in fields.items()]
    if links:
        lines += ["", "Links:"] + [f"  - {k}: {v}" for k, v in links.items()]
    lines += ["", f"{SERVICE_NAME} · {env_label} · {now_txt}"]

    rows_html = "".join(
        "<tr>"
        "<td style='padding:6px 12px 6px 0;font-weight:600;color:#09090b;"
        f"white-space:nowrap;vertical-align:top;'>{esc(str(k))}</td>"
        f"<td style='padding:6px 0;color:#09090b;'>{esc(str(v))}</td>"
        "</tr>"
        for k, v in (fields or {}).items()
    )
    action_html = (
        "<div style='margin:0 0 16px;padding:10px 12px;background:#fafafa;"
        "border:1px solid #e4e4e7;border-radius:6px;color:#09090b;font-size:14px;'>"
        f"<strong>Next step:</strong> {esc(action.strip())}</div>"
        if action
        else ""
    )
    links_html = (
        "<p style='margin:16px 0 0;font-size:13px;'>"
        + " &nbsp;·&nbsp; ".join(
            f"<a href='{esc(v, quote=True)}' style='color:#09090b;'>{esc(k)}</a>"
            for k, v in links.items()
        )
        + "</p>"
        if links
        else ""
    )
    html_body = (
        "<div style='font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:600px;"
        "background:#ffffff;border:1px solid #e4e4e7;border-radius:8px;overflow:hidden;'>"
        f"<div style='height:4px;background:{color};'></div>"
        "<div style='padding:20px;'>"
        f"<p style='margin:0 0 4px;font-size:12px;font-weight:700;letter-spacing:.06em;"
        f"color:{color};'>{esc(sev_upper)}</p>"
        f"<h2 style='margin:0 0 10px;font-size:18px;color:#09090b;'>{esc(title)}</h2>"
        f"<p style='margin:0 0 16px;color:#09090b;font-size:14px;line-height:1.5;'>"
        f"{esc(message.strip())}</p>"
        f"{action_html}"
        f"<table style='border-collapse:collapse;font-size:13px;'>{rows_html}</table>"
        f"{links_html}"
        "<p style='margin:20px 0 0;font-size:11px;color:#52525b;'>"
        f"{esc(SERVICE_NAME)} · {esc(env_label)} · {esc(now_txt)}</p>"
        "</div></div>"
    )

    msg = EmailMessage()
    msg["Subject"] = f"[{sev_upper}] {title} · {SERVICE_NAME}"
    msg["From"] = cfg["from_addr"]
    msg["To"] = cfg["to_addr"]
    msg.set_content("\n".join(lines))
    msg.add_alternative(html_body, subtype="html")
    return msg


# ---------------------------------------------------------------------------
# Immediate delivery
# ---------------------------------------------------------------------------


def send_alert_email(
    title: str,
    message: str,
    severity: str = "warning",
    fields: Optional[Dict[str, Any]] = None,
    timeout: int = 10,
    action: Optional[str] = None,
) -> Dict[str, Any]:
    """Send a formatted alert email via SMTP (Gmail App Password or any SMTP server)."""
    cfg = get_email_alert_config()
    if cfg is None:
        return {"sent": False, "reason": "no_email_configured"}

    msg = _build_email(title, message, severity, fields, action, cfg)
    try:
        if cfg["port"] == 465:
            with smtplib.SMTP_SSL(cfg["host"], cfg["port"], timeout=timeout) as smtp:
                smtp.login(cfg["user"], cfg["password"])
                smtp.send_message(msg)
        else:
            with smtplib.SMTP(cfg["host"], cfg["port"], timeout=timeout) as smtp:
                smtp.ehlo()
                smtp.starttls()
                smtp.ehlo()
                smtp.login(cfg["user"], cfg["password"])
                smtp.send_message(msg)
        return {"sent": True, "to": cfg["to_addr"], "host": cfg["host"]}
    except Exception as exc:
        return {"sent": False, "error": f"{type(exc).__name__}: {exc}"}


def send_alert_webhook(
    title: str,
    message: str,
    severity: str = "warning",
    fields: Optional[Dict[str, Any]] = None,
    webhook_url: Optional[str] = None,
    timeout: int = 10,
    action: Optional[str] = None,
) -> Dict[str, Any]:
    """Send an alert via webhook (Discord) and/or SMTP email right now (non-fatal)."""
    url = (webhook_url if webhook_url is not None else get_alert_webhook_url()).strip()
    email_res = send_alert_email(
        title=title,
        message=message,
        severity=severity,
        fields=fields,
        timeout=timeout,
        action=action,
    )

    if not url:
        if email_res.get("sent"):
            return {"sent": True, "discord": False, "email_sent": True, "email": email_res}
        return {
            "sent": False,
            "reason": "no_webhook_configured",
            "email_sent": False,
            "email": email_res,
        }

    payload = build_alert_payload(
        title=title,
        message=message,
        severity=severity,
        fields=fields,
        webhook_url=url,
        action=action,
    )
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        return {
            "sent": True,
            "status_code": resp.status_code,
            "discord": _is_discord_webhook(url),
            "email_sent": bool(email_res.get("sent")),
            "email": email_res,
        }
    except Exception as exc:
        # Never echo the webhook URL (it embeds a secret token) into logs or API responses
        resp_obj = getattr(exc, "response", None)
        detail = f"HTTP {resp_obj.status_code}" if resp_obj is not None else ""
        return {
            "sent": bool(email_res.get("sent")),
            "error": f"{type(exc).__name__}{': ' + detail if detail else ''}",
            "email_sent": bool(email_res.get("sent")),
            "email": email_res,
        }


# ---------------------------------------------------------------------------
# Deduplicated paging (production path)
# ---------------------------------------------------------------------------

_state_lock = threading.Lock()
_active_alerts: Dict[str, Dict[str, Any]] = {}
_alert_counter: Any = None


def _get_alert_counter() -> Any:
    global _alert_counter
    if _alert_counter is not None:
        return _alert_counter
    try:
        from prometheus_client import REGISTRY, Counter

        existing = getattr(REGISTRY, "_names_to_collectors", {}).get(
            "alert_notifications_total"
        )
        _alert_counter = existing or Counter(
            "alert_notifications_total",
            "Alert notifications by severity and outcome (sent, suppressed, failed)",
            ["severity", "outcome"],
        )
    except Exception:
        _alert_counter = None
    return _alert_counter


def _count(severity: str, outcome: str) -> None:
    counter = _get_alert_counter()
    if counter is not None:
        try:
            counter.labels(severity=severity, outcome=outcome).inc()
        except Exception:
            pass


def reset_alert_state() -> None:
    """Forget active alerts (used by tests and Full Demo Reset)."""
    with _state_lock:
        _active_alerts.clear()


def get_alert_state() -> Dict[str, Dict[str, Any]]:
    """Snapshot of currently active (unresolved) deduplicated alerts."""
    now = time.time()
    with _state_lock:
        return {
            key: {
                "severity": st["severity"],
                "title": st["title"],
                "first_fired_at": st["first_fired_at"],
                "last_sent_at": st["last_sent_at"],
                "suppressed_since_last_sent": st["suppressed"],
                "seconds_since_last_sent": round(now - st["last_sent_ts"], 1),
            }
            for key, st in _active_alerts.items()
        }


def _deliver(
    title: str,
    message: str,
    severity: str,
    fields: Optional[Dict[str, Any]],
    action: Optional[str],
    background: bool,
) -> Dict[str, Any]:
    def _run() -> Dict[str, Any]:
        res = send_alert_webhook(
            title=title, message=message, severity=severity, fields=fields, action=action
        )
        _count(severity, "sent" if res.get("sent") else "failed")
        return res

    if not background:
        return _run()
    # Non-daemon: interpreter waits for in-flight alerts at exit (bounded by HTTP/SMTP timeout)
    threading.Thread(target=_run, name="alert-dispatch", daemon=False).start()
    return {"sent": None, "queued": True}


def notify_alert(
    title: str,
    message: str,
    severity: str = "warning",
    fields: Optional[Dict[str, Any]] = None,
    *,
    dedup_key: Optional[str] = None,
    action: Optional[str] = None,
    cooldown_seconds: Optional[float] = None,
    background: bool = True,
) -> Dict[str, Any]:
    """Page on-call, suppressing repeats of the same ``dedup_key`` unless severity escalates."""
    sev = _norm_severity(severity)
    if not is_alerts_configured():
        return {"sent": False, "reason": "not_configured"}

    if dedup_key:
        cooldown = get_alert_cooldown_seconds() if cooldown_seconds is None else cooldown_seconds
        now = time.time()
        now_iso = datetime.now(timezone.utc).isoformat()
        with _state_lock:
            prev = _active_alerts.get(dedup_key)
            escalated = prev is not None and _SEVERITY_RANK[sev] > _SEVERITY_RANK[prev["severity"]]
            within_cooldown = prev is not None and (now - prev["last_sent_ts"]) < cooldown
            if within_cooldown and not escalated:
                prev["suppressed"] += 1
                _count(sev, "suppressed")
                return {
                    "sent": False,
                    "suppressed": True,
                    "reason": "duplicate_within_cooldown",
                    "dedup_key": dedup_key,
                    "suppressed_count": prev["suppressed"],
                }
            suppressed = prev["suppressed"] if prev else 0
            _active_alerts[dedup_key] = {
                "severity": sev,
                "title": title,
                "first_fired_at": prev["first_fired_at"] if prev else now_iso,
                "last_sent_at": now_iso,
                "last_sent_ts": now,
                "suppressed": 0,
            }
        if escalated:
            title = f"{title} (escalated from {prev['severity']})"
        if suppressed:
            fields = {**(fields or {}), "Repeats suppressed": str(suppressed)}

    out = _deliver(title, message, sev, fields, action, background)
    return {**out, "dedup_key": dedup_key}


def resolve_alert(
    dedup_key: str,
    title: str,
    message: str,
    fields: Optional[Dict[str, Any]] = None,
    *,
    background: bool = True,
) -> Dict[str, Any]:
    """Send one "Resolved" notice if ``dedup_key`` was firing; otherwise do nothing."""
    with _state_lock:
        prev = _active_alerts.pop(dedup_key, None)
    if prev is None or not is_alerts_configured():
        return {"sent": False, "reason": "not_active"}
    fields = {**(fields or {}), "Firing since": prev["first_fired_at"][:19].replace("T", " ")}
    out = _deliver(f"Resolved: {title}", message, "info", fields, None, background)
    return {**out, "dedup_key": dedup_key, "resolved": True}


# Register eagerly with zeroed label sets so /metrics and Grafana show the series pre-incident
if _get_alert_counter() is not None:
    for _sev in _SEVERITY_RANK:
        for _outcome in ("sent", "suppressed", "failed"):
            _alert_counter.labels(severity=_sev, outcome=_outcome)
