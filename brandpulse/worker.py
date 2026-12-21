"""Scheduled background worker for BrandPulse live data collection and weekly retraining.

Run via: python -m brandpulse.worker
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

# Ensure brandpulse/ is importable when run as `python -m brandpulse.worker`
_PKG_DIR = Path(__file__).resolve().parent
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

from collector import collect_for_brand, start_collector_scheduler  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from domains import load_domains  # noqa: E402

load_dotenv(_PKG_DIR.parent / ".env")

logger = logging.getLogger("brandpulse.worker")

_DEFAULT_STATUS_FILE = _PKG_DIR / "data" / "worker_status.json"


def _worker_status_file() -> Path:
    env_dir = os.environ.get("BRANDPULSE_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / "worker_status.json"
    return _DEFAULT_STATUS_FILE


def get_collect_interval_hours() -> int:
    raw = os.environ.get("COLLECT_INTERVAL_HOURS", os.environ.get("COLLECTOR_INTERVAL_HOURS", "6"))
    try:
        val = int(raw)
    except ValueError:
        val = 6
    return max(1, min(24, val))


def get_worker_status() -> dict[str, Any]:
    path = _worker_status_file()
    if not path.exists():
        return {
            "status": "not_started",
            "last_run": None,
            "next_run": None,
            "interval_hours": get_collect_interval_hours(),
            "last_error": None,
        }
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {
            "status": "unknown",
            "last_run": None,
            "next_run": None,
            "interval_hours": get_collect_interval_hours(),
            "last_error": None,
        }


def _save_worker_status(state: dict[str, Any]) -> None:
    path = _worker_status_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def run_collection_cycle(
    fetch_fn: Optional[Callable[[list[str]], tuple[list[dict[str, Any]], Optional[str]]]] = None,
    interval_hours: Optional[int] = None,
) -> dict[str, Any]:
    """Collect incremental snapshots for every domain's seed hashtag list."""
    hours = interval_hours or get_collect_interval_hours()
    now = datetime.now(timezone.utc)
    next_run = (now + timedelta(hours=hours)).isoformat()

    if fetch_fn is None:
        from api import _fetch_apify  # noqa: E402

        fetch_fn = lambda tags: _fetch_apify(tags, timeout_sec=120)

    domains = load_domains()
    results: dict[str, Any] = {}
    errors: list[str] = []

    for domain_key, cfg in domains.items():
        hashtags = list(cfg.get("seed_hashtags") or [])
        if not hashtags:
            continue
        try:
            res = collect_for_brand(
                brand_id=f"domain_{domain_key}",
                brand_name=cfg.get("display_name", domain_key),
                hashtags=hashtags,
                fetch_fn=fetch_fn,
            )
            results[domain_key] = {
                "new_posts": res.get("new_posts", 0),
                "snapshots_added": res.get("snapshots_added", 0),
                "error": res.get("error"),
            }
            if res.get("error"):
                errors.append(f"{domain_key}: {res['error']}")
        except Exception as exc:
            logger.exception("Worker collection failed for domain %s", domain_key)
            errors.append(f"{domain_key}: {exc}")

    state = {
        "status": "error" if errors and not results else ("partial_error" if errors else "ok"),
        "last_run": now.isoformat(),
        "next_run": next_run,
        "interval_hours": hours,
        "last_error": "; ".join(errors) if errors else None,
        "domains": results,
    }
    _save_worker_status(state)
    return state


def run_weekly_retrain() -> dict[str, Any]:
    """Weekly entry point that runs retrain across all 4 classifier tasks."""
    root = _PKG_DIR.parent
    scripts_dir = root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import retrain  # noqa: E402

    out: dict[str, Any] = {}
    for task in ("sentiment", "category", "format", "hook"):
        out[task] = retrain.run_retrain(task=task, force=False, log_mlflow=True)
    return out


def main(run_once: bool = False) -> int:
    token = os.environ.get("APIFY_API_TOKEN", "").strip()
    if not token:
        print(
            "ERROR: APIFY_API_TOKEN is not set. Set APIFY_API_TOKEN in your .env before starting brandpulse.worker.",
            file=sys.stderr,
        )
        return 1

    hours = get_collect_interval_hours()
    run_collection_cycle(interval_hours=hours)
    if run_once:
        return 0

    scheduler = start_collector_scheduler(lambda: run_collection_cycle(interval_hours=hours), interval_hours=hours)
    if scheduler is not None:
        try:
            scheduler.add_job(run_weekly_retrain, "interval", weeks=1, id="brandpulse_weekly_retrain", replace_existing=True)
        except Exception as exc:
            logger.warning("Could not schedule weekly retrain: %s", exc)

    print(f"BrandPulse worker running (collect every {hours}h). Press Ctrl+C to exit.")
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        if scheduler is not None:
            scheduler.shutdown(wait=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(run_once="--once" in sys.argv))
