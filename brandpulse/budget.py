"""Apify free-tier budget governor and usage ledger.

Enforces a hard monthly safety cap (default $4.00 on the $5.00 free plan),
checks GET /v2/users/me/limits before each run, computes per-domain daily pace
from real measured run costs, passes maxItems & maxTotalChargeUsd per run, and
records every run in a local JSON ledger under BRANDPULSE_DATA_DIR.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import requests

_PKG_DIR = Path(__file__).resolve().parent
_LOCK = threading.Lock()

FREE_PLAN_MONTHLY_USD = 5.0
NUM_DOMAINS = 5


def get_monthly_cap_usd() -> float:
    raw = os.environ.get("APIFY_MONTHLY_CAP_USD", "4.0").strip()
    try:
        val = float(raw)
    except ValueError:
        val = 4.0
    return max(0.0, min(FREE_PLAN_MONTHLY_USD, val))


def get_ledger_path() -> Path:
    env_dir = os.environ.get("BRANDPULSE_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / "apify_budget_ledger.json"
    return _PKG_DIR / "data" / "apify_budget_ledger.json"


def _load_ledger() -> dict[str, Any]:
    path = get_ledger_path()
    if not path.exists():
        return {"runs": [], "last_limits": None}
    try:
        with _LOCK:
            data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {"runs": [], "last_limits": None}
        data.setdefault("runs", [])
        data.setdefault("last_limits", None)
        return data
    except Exception:
        return {"runs": [], "last_limits": None}


def _save_ledger(data: dict[str, Any]) -> None:
    path = get_ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def fetch_apify_limits(
    token: Optional[str] = None,
    http_get: Optional[Callable[..., Any]] = None,
) -> dict[str, Any]:
    """Read current monthly usage and cycle dates from GET /v2/users/me/limits."""
    api_token = (token if token is not None else os.environ.get("APIFY_API_TOKEN", "")).strip()
    if not api_token:
        return {"ok": False, "error": "APIFY_API_TOKEN is not set"}

    getter = http_get or requests.get
    try:
        resp = getter(
            "https://api.apify.com/v2/users/me/limits",
            headers={"Authorization": f"Bearer {api_token}"},
            timeout=10,
        )
        if not getattr(resp, "ok", False):
            return {"ok": False, "error": f"Apify limits HTTP {getattr(resp, 'status_code', 'err')}"}
        body = resp.json()
        data = body.get("data") if isinstance(body, dict) and "data" in body else body
        if not isinstance(data, dict):
            return {"ok": False, "error": "Unexpected Apify limits response shape"}

        cycle = data.get("monthlyUsageCycle") or {}
        current = data.get("current") or {}
        limits = data.get("limits") or {}

        spent = float(
            current.get("monthlyUsageUsd")
            or data.get("monthlyUsageUsd")
            or 0.0
        )
        reset_at = cycle.get("endAt")
        start_at = cycle.get("startAt")
        max_monthly = float(limits.get("maxMonthlyUsageUsd") or FREE_PLAN_MONTHLY_USD)

        parsed = {
            "ok": True,
            "spent_usd": round(spent, 6),
            "start_at": start_at,
            "reset_at": reset_at,
            "max_monthly_usd": max_monthly,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }
        ledger = _load_ledger()
        ledger["last_limits"] = parsed
        _save_ledger(ledger)
        return parsed
    except Exception as exc:
        msg = str(exc)
        if api_token:
            msg = msg.replace(api_token, "[REDACTED]")
        return {"ok": False, "error": msg}


def _days_left_in_cycle(reset_at: Optional[str], now: Optional[datetime] = None) -> int:
    cur = now or datetime.now(timezone.utc)
    if reset_at:
        try:
            dt = datetime.fromisoformat(str(reset_at).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            delta = (dt - cur).total_seconds() / 86400.0
            return max(1, int(delta) + (1 if delta % 1 > 0 else 0))
        except Exception:
            pass
    # Fallback: days left in current calendar month
    next_month = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
    return max(1, (next_month - cur).days)


def _measured_cost_per_item(runs: list[dict[str, Any]]) -> tuple[Optional[float], str]:
    """Compute real cost per item from recorded Apify runs (usageTotalUsd / items_returned)."""
    total_usd = 0.0
    total_items = 0
    for r in runs:
        usd = r.get("usageTotalUsd")
        items = r.get("items_returned")
        if usd is not None and items is not None and int(items) > 0 and float(usd) >= 0:
            total_usd += float(usd)
            total_items += int(items)
    if total_items > 0 and total_usd > 0:
        return total_usd / total_items, "measured"
    return None, "unmeasured"


def record_apify_run(
    domain: str,
    items_returned: int,
    usage_total_usd: Optional[float],
    run_id: Optional[str] = None,
    status: str = "SUCCEEDED",
    timestamp: Optional[str] = None,
) -> dict[str, Any]:
    """Append an Apify run record to the local budget ledger."""
    entry = {
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "domain": domain,
        "run_id": run_id,
        "status": status,
        "items_returned": int(max(0, items_returned)),
        "usageTotalUsd": round(float(usage_total_usd), 6) if usage_total_usd is not None else None,
    }
    ledger = _load_ledger()
    ledger["runs"].append(entry)
    _save_ledger(ledger)
    return entry


def check_run_budget(
    domain: str,
    configured_max_items: int = 40,
    token: Optional[str] = None,
    http_get: Optional[Callable[..., Any]] = None,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Determine if a domain run is allowed and compute maxItems & maxTotalChargeUsd."""
    cap = get_monthly_cap_usd()
    ledger = _load_ledger()
    runs = ledger.get("runs") or []

    limits_info = fetch_apify_limits(token=token, http_get=http_get)
    if limits_info.get("ok"):
        spent = float(limits_info["spent_usd"])
        reset_at = limits_info.get("reset_at")
    else:
        # Fallback to local ledger sum if API check failed
        spent = sum(float(r.get("usageTotalUsd") or 0.0) for r in runs)
        reset_at = (ledger.get("last_limits") or {}).get("reset_at")

    remaining = max(0.0, cap - spent)
    reset_label = str(reset_at)[:10] if reset_at else "end of billing cycle"

    if spent >= cap or remaining <= 0.0001:
        return {
            "allowed": False,
            "exhausted": True,
            "reason": f"BUDGET EXHAUSTED until {reset_label}",
            "spent_usd": round(spent, 4),
            "cap_usd": cap,
            "remaining_usd": 0.0,
            "reset_date": reset_at,
            "max_items": 0,
            "max_total_charge_usd": 0.0,
        }

    days_left = _days_left_in_cycle(reset_at, now=now)
    domain_daily_budget = remaining / float(days_left) / float(NUM_DOMAINS)

    cost_per_item, cost_source = _measured_cost_per_item(runs)
    if cost_per_item is not None and cost_per_item > 0:
        paced_items = int(domain_daily_budget / cost_per_item)
    else:
        # No measured run yet: allow a single small probe batch capped by remaining budget
        paced_items = min(configured_max_items, 10)

    max_items = max(0, min(configured_max_items, paced_items))
    max_total_charge = round(min(remaining, max(0.01, domain_daily_budget)), 4)

    if max_items <= 0:
        return {
            "allowed": False,
            "exhausted": False,
            "reason": f"Daily pace limit reached for {domain} (remaining ${remaining:.2f} over {days_left}d)",
            "spent_usd": round(spent, 4),
            "cap_usd": cap,
            "remaining_usd": round(remaining, 4),
            "reset_date": reset_at,
            "days_left": days_left,
            "max_items": 0,
            "max_total_charge_usd": 0.0,
            "cost_source": cost_source,
        }

    return {
        "allowed": True,
        "exhausted": False,
        "reason": "ok",
        "spent_usd": round(spent, 4),
        "cap_usd": cap,
        "remaining_usd": round(remaining, 4),
        "reset_date": reset_at,
        "days_left": days_left,
        "max_items": max_items,
        "max_total_charge_usd": max_total_charge,
        "cost_per_item": cost_per_item,
        "cost_source": cost_source,
    }


def get_budget_status(now: Optional[datetime] = None) -> dict[str, Any]:
    """Return full budget & usage summary for the admin dashboard."""
    cap = get_monthly_cap_usd()
    ledger = _load_ledger()
    runs = ledger.get("runs") or []
    last_limits = ledger.get("last_limits") or {}

    ledger_spent = sum(float(r.get("usageTotalUsd") or 0.0) for r in runs)
    spent = float(last_limits["spent_usd"]) if last_limits.get("ok") else ledger_spent
    spent = max(spent, ledger_spent) if last_limits.get("ok") is False else spent

    reset_at = last_limits.get("reset_at")
    days_left = _days_left_in_cycle(reset_at, now=now)
    remaining = max(0.0, cap - spent)
    exhausted = spent >= cap or remaining <= 0.0001
    warning_80 = spent >= 0.8 * cap

    total_items = sum(int(r.get("items_returned") or 0) for r in runs)
    cost_per_item, cost_source = _measured_cost_per_item(runs)
    cost_per_1000 = round(cost_per_item * 1000.0, 4) if cost_per_item is not None else None

    # Projected days until exhausted based on observed daily burn
    projected_days: Optional[float] = None
    if runs and spent > 0:
        timestamps = []
        for r in runs:
            ts = r.get("timestamp")
            if ts:
                try:
                    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    timestamps.append(dt)
                except Exception:
                    pass
        if timestamps:
            span_days = max(1.0, ((now or datetime.now(timezone.utc)) - min(timestamps)).total_seconds() / 86400.0)
            daily_burn = spent / span_days
            if daily_burn > 0:
                projected_days = round(remaining / daily_burn, 1)

    est_posts_per_cat_month: Optional[int] = None
    if cost_per_item and cost_per_item > 0:
        est_posts_per_cat_month = int((cap / cost_per_item) / NUM_DOMAINS)

    reset_label = str(reset_at)[:10] if reset_at else "end of billing cycle"
    return {
        "spent_usd": round(spent, 4),
        "cap_usd": cap,
        "free_plan_usd": FREE_PLAN_MONTHLY_USD,
        "remaining_usd": round(remaining, 4),
        "pct_of_cap": round(min(100.0, (spent / cap * 100.0) if cap > 0 else 100.0), 1),
        "warning_80_pct": warning_80,
        "exhausted": exhausted,
        "banner": f"BUDGET EXHAUSTED until {reset_label}" if exhausted else None,
        "reset_date": reset_at,
        "days_left": days_left,
        "total_items_fetched": total_items,
        "cost_per_1000_items_usd": cost_per_1000,
        "cost_source": cost_source,
        "projected_days_until_exhausted": projected_days,
        "measured_posts_per_category_month": est_posts_per_cat_month,
        "recent_runs": runs[-15:][::-1],
    }
