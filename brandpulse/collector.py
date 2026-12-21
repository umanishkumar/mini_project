"""Incremental collector with deduplication, engagement snapshots, retries, and APScheduler."""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from preprocessing.cleaner import (
    MODEL_VERSION,
    RULES_VERSION,
    _opt_nonneg_int,
    compute_content_hash,
    compute_post_id,
    preprocess_batch,
)
from storage.store import store

logger = logging.getLogger("brandpulse.collector")

DEFAULT_SCHEDULE_HOURS = int(os.environ.get("COLLECTOR_INTERVAL_HOURS", "6") or "6")

_scheduler = None
_refresh_state: dict[str, dict[str, Any]] = {}
_refresh_lock = threading.Lock()


def get_refresh_status(brand_id: str) -> dict[str, Any]:
    with _refresh_lock:
        return dict(_refresh_state.get(brand_id, {"status": "idle", "message": None, "updated_at": None}))


def _set_refresh_status(brand_id: str, status: str, message: Optional[str] = None, result: Optional[dict] = None) -> None:
    with _refresh_lock:
        _refresh_state[brand_id] = {
            "status": status,
            "message": message,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "result": result,
        }


def serve_then_refresh(
    brand_id: str,
    brand_name: str,
    domain: str,
    hashtags: list[str],
    fetch_fn: Optional[Callable[[list[str]], tuple[list[dict[str, Any]], Optional[str]]]] = None,
    store_instance=None,
    run_async: bool = True,
) -> dict[str, Any]:
    """Return cached domain/brand pool immediately, then refresh in background without blocking."""
    db = store_instance or store
    now = datetime.now(timezone.utc)

    all_proc = db.find("processed_posts", limit=0)
    pool_posts = [
        p for p in all_proc
        if (p.get("domain") == domain) or (p.get("brand_id") == brand_id)
    ]

    timestamps = []
    for p in pool_posts:
        ts_str = p.get("collected_at") or p.get("published_at")
        if ts_str:
            try:
                dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                timestamps.append(dt)
            except Exception:
                pass

    last_refreshed_at = max(timestamps).isoformat() if timestamps else None
    age_hours = round((now - max(timestamps)).total_seconds() / 3600.0, 2) if timestamps else None
    stale_warning = (age_hours is None) or (age_hours > 24.0)

    def _bg_job() -> None:
        _set_refresh_status(brand_id, "refreshing", "Refreshing posts in background...")
        try:
            res = collect_for_brand(
                brand_id=brand_id,
                brand_name=brand_name,
                hashtags=hashtags,
                fetch_fn=fetch_fn,
                store_instance=db,
            )
            if res.get("status") == "error" or res.get("status") == "skipped":
                _set_refresh_status(
                    brand_id,
                    "cache_only",
                    f"Serving cached data: live refresh unavailable ({res.get('error') or 'no fetcher'}).",
                    result=res,
                )
            else:
                _set_refresh_status(
                    brand_id,
                    "refreshed",
                    f"Refreshed {res.get('new_posts', 0)} new posts.",
                    result=res,
                )
        except Exception as exc:
            _set_refresh_status(
                brand_id,
                "cache_only",
                f"Serving cached data: background refresh failed ({exc}).",
            )

    if run_async:
        import threading as _th
        _set_refresh_status(brand_id, "refreshing", "Background refresh started.")
        _th.Thread(target=_bg_job, daemon=True).start()
    else:
        _bg_job()

    refresh_st = get_refresh_status(brand_id)
    is_stale = stale_warning or (refresh_st.get("status") == "cache_only")
    return {
        "brand_id": brand_id,
        "domain": domain,
        "cached_post_count": len(pool_posts),
        "posts": pool_posts,
        "last_refreshed_at": last_refreshed_at,
        "age_hours": age_hours,
        "stale_age_hours": age_hours,
        "stale": is_stale,
        "stale_warning": stale_warning,
        "refresh": refresh_st,
    }


def run_per_domain_collection(
    domains_cfg: dict[str, Any],
    fetch_fn: Optional[Callable[[list[str]], tuple[list[dict[str, Any]], Optional[str]]]] = None,
    store_instance=None,
) -> dict[str, Any]:
    """Run incremental collection per domain with retries & rate-limit backoff."""
    db = store_instance or store
    summary: dict[str, Any] = {}
    for dom_key, cfg in domains_cfg.items():
        seeds = cfg.get("seed_hashtags") or []
        if not seeds:
            continue
        res = collect_for_brand(
            brand_id=f"domain_{dom_key}",
            brand_name=cfg.get("display_name", dom_key),
            hashtags=seeds[:4],
            fetch_fn=fetch_fn,
            store_instance=db,
            max_retries=2,
            backoff_seconds=2.0,
        )
        summary[dom_key] = res
    return summary


def collect_for_brand(
    brand_id: str,
    brand_name: str,
    hashtags: list[str],
    fetch_fn: Optional[Callable[[list[str]], tuple[list[dict[str, Any]], Optional[str]]]] = None,
    store_instance=None,
    max_retries: int = 2,
    backoff_seconds: float = 1.0,
) -> dict[str, Any]:
    """Incrementally collect posts, deduplicate by post_id, record snapshots, and preprocess."""
    db = store_instance or store
    collected_at = datetime.now(timezone.utc).isoformat()

    if fetch_fn is None:
        return {
            "status": "skipped",
            "brand_id": brand_id,
            "fetched": 0,
            "new_posts": 0,
            "updated_posts": 0,
            "deduped_skipped": 0,
            "snapshots_added": 0,
            "processed_count": 0,
            "error": "No fetch function provided.",
            "collected_at": collected_at,
        }

    fetched_posts: list[dict[str, Any]] = []
    last_error: Optional[str] = None

    for attempt in range(max_retries + 1):
        try:
            posts, err = fetch_fn(hashtags)
            if err and ("429" in err or "rate" in err.lower() or "timeout" in err.lower()):
                last_error = err
                if attempt < max_retries:
                    time.sleep(backoff_seconds * (attempt + 1))
                    continue
            fetched_posts = posts or []
            last_error = err
            break
        except Exception as exc:
            last_error = str(exc)
            logger.warning("Collector attempt %d failed for %s: %s", attempt + 1, brand_id, exc)
            if attempt < max_retries:
                time.sleep(backoff_seconds * (attempt + 1))

    new_posts = 0
    updated_posts = 0
    deduped_skipped = 0
    snapshots_added = 0
    raw_batch: list[dict[str, Any]] = []

    for raw in fetched_posts:
        if not isinstance(raw, dict):
            continue
        post_id = compute_post_id(raw)
        content_hash = compute_content_hash(raw)
        published_at = str(raw.get("timestamp") or raw.get("published_at") or "").strip() or None

        raw_doc = dict(raw)
        raw_doc.update(
            {
                "post_id": post_id,
                "brand_id": brand_id,
                "brand_name": brand_name,
                "published_at": published_at,
                "collected_at": collected_at,
                "content_hash": content_hash,
                "source": str(raw.get("source") or "apify"),
                "data_origin": str(raw.get("data_origin") or "real"),
            }
        )

        existing = db.find_one("raw_posts", {"post_id": post_id, "brand_id": brand_id})
        if existing is None:
            db.upsert_one("raw_posts", {"post_id": post_id, "brand_id": brand_id}, raw_doc)
            new_posts += 1
        elif existing.get("content_hash") != content_hash:
            db.upsert_one("raw_posts", {"post_id": post_id, "brand_id": brand_id}, raw_doc)
            updated_posts += 1
        else:
            deduped_skipped += 1

        raw_batch.append(raw_doc)

        # Record periodic engagement snapshot
        snapshot_doc = {
            "post_id": post_id,
            "brand_id": brand_id,
            "captured_at": collected_at,
            "likes": _opt_nonneg_int(raw.get("likes")),
            "comments": _opt_nonneg_int(raw.get("comments")),
            "shares": _opt_nonneg_int(raw.get("shares")),
            "views": _opt_nonneg_int(raw.get("views")),
        }
        db.insert_one("snapshots", snapshot_doc)
        snapshots_added += 1

    prep_res = preprocess_batch(
        raw_batch,
        brand_id=brand_id,
        store_instance=db,
        rules_version=RULES_VERSION,
        model_version=MODEL_VERSION,
    )

    return {
        "status": "error" if (last_error and not fetched_posts) else "ok",
        "brand_id": brand_id,
        "fetched": len(fetched_posts),
        "new_posts": new_posts,
        "updated_posts": updated_posts,
        "deduped_skipped": deduped_skipped,
        "snapshots_added": snapshots_added,
        "processed_count": prep_res["processed_count"],
        "skipped_unchanged": prep_res["skipped_unchanged"],
        "error": last_error,
        "collected_at": collected_at,
    }


def start_collector_scheduler(
    job_fn: Callable[[], None],
    interval_hours: int = DEFAULT_SCHEDULE_HOURS,
):
    """Start APScheduler BackgroundScheduler for periodic incremental collection."""
    global _scheduler
    if _scheduler is not None:
        return _scheduler
    try:
        from apscheduler.schedulers.background import BackgroundScheduler

        scheduler = BackgroundScheduler(daemon=True)
        scheduler.add_job(
            job_fn,
            "interval",
            hours=max(1, int(interval_hours)),
            id="brandpulse_incremental_collector",
            replace_existing=True,
        )
        scheduler.start()
        _scheduler = scheduler
        logger.info("APScheduler started (interval=%dh).", interval_hours)
        return scheduler
    except Exception as exc:
        logger.warning("APScheduler failed to start (%s); manual collection still works.", exc)
        return None


class SocialDataSource:
    """Pluggable social data source interface (Apify, YouTube Data API, Reddit, etc.)."""

    name: str = "base"

    def fetch_posts(self, queries: list[str], limit: int = 20) -> tuple[list[dict[str, Any]], Optional[str]]:
        raise NotImplementedError


class ApifyDataSource(SocialDataSource):
    name = "apify"

    def __init__(self, fetch_fn: Optional[Callable[[list[str]], tuple[list[dict[str, Any]], Optional[str]]]] = None):
        self._fetch_fn = fetch_fn

    def fetch_posts(self, queries: list[str], limit: int = 20) -> tuple[list[dict[str, Any]], Optional[str]]:
        if self._fetch_fn is None:
            return [], "Apify fetch function not configured"
        return self._fetch_fn(queries)


class RedditDataSource(SocialDataSource):
    """Lightweight second data source using Reddit public JSON search API."""

    name = "reddit"

    def fetch_posts(self, queries: list[str], limit: int = 10) -> tuple[list[dict[str, Any]], Optional[str]]:
        import json
        import urllib.parse
        import urllib.request

        posts: list[dict[str, Any]] = []
        try:
            for q in queries[:3]:
                url = f"https://www.reddit.com/search.json?q={urllib.parse.quote(q)}&limit={limit}&sort=hot"
                req = urllib.request.Request(url, headers={"User-Agent": "BrandPulse/1.0"})
                with urllib.request.urlopen(req, timeout=8) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                for child in (data.get("data") or {}).get("children") or []:
                    d = child.get("data") or {}
                    posts.append({
                        "post_id": f"reddit_{d.get('id', '')}",
                        "platform": "reddit",
                        "caption": f"{d.get('title', '')} {d.get('selftext', '')[:200]}".strip(),
                        "likes": int(d.get("score") or 0),
                        "comments_count": int(d.get("num_comments") or 0),
                        "hashtags": [q],
                        "collected_at": datetime.now(timezone.utc).isoformat(),
                    })
            return posts, None
        except Exception as exc:
            return [], str(exc)


def fetch_with_snapshot_fallback(
    sources: list[SocialDataSource],
    queries: list[str],
    domain: str = "other",
    store_instance=None,
) -> dict[str, Any]:
    """Try registered data sources in order; on total failure, serve last good snapshot marked stale=True."""
    db = store_instance or store
    errors: list[str] = []
    for src in sources:
        posts, err = src.fetch_posts(queries)
        if posts and not err:
            return {"source": src.name, "posts": posts, "stale": False, "stale_age_hours": 0.0, "error": None}
        if err:
            errors.append(f"{src.name}: {err}")

    # Fallback to last good cached snapshot
    cached = [p for p in db.find("processed_posts", limit=0) if (p.get("domain") == domain or not domain)]
    now = datetime.now(timezone.utc)
    timestamps: list[datetime] = []
    for p in cached:
        ts = p.get("collected_at") or p.get("published_at")
        if ts:
            try:
                dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                timestamps.append(dt)
            except Exception:
                pass
    age_hours = round((now - max(timestamps)).total_seconds() / 3600.0, 2) if timestamps else None
    return {
        "source": "snapshot_cache",
        "posts": cached,
        "stale": True,
        "stale_age_hours": age_hours,
        "error": "; ".join(errors) if errors else "All sources failed",
    }


def get_scheduler_status() -> dict[str, Any]:
    return {
        "running": bool(_scheduler is not None and getattr(_scheduler, "running", False)),
        "interval_hours": DEFAULT_SCHEDULE_HOURS,
    }
