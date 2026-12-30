"""Incremental collector with deduplication, engagement snapshots, retries, and APScheduler."""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from feature_flags import collect_comments_enabled, paused_features_enabled
from preprocessing.cleaner import (
    MODEL_VERSION,
    RULES_VERSION,
    _opt_nonneg_int,
    compute_content_hash,
    compute_post_id,
    preprocess_batch,
)
from quality_checks import append_jsonl, get_quarantine_path, record_stage_checks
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


def _parse_iso_dt(val: Any) -> Optional[datetime]:
    if not val:
        return None
    s = str(val).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _is_valid_count(val: Any) -> bool:
    if val is None or val == "":
        return True
    if isinstance(val, bool):
        return False
    try:
        n = int(val)
        return n >= 0
    except (TypeError, ValueError):
        return False


def validate_raw_item(
    raw: Any,
    require_url: bool = False,
    require_timestamp: bool = False,
    now: Optional[datetime] = None,
) -> tuple[bool, list[str]]:
    """Stage 1 Check 1: validate a single collected item."""
    if not isinstance(raw, dict):
        return False, ["item_not_dict"]

    reasons: list[str] = []
    has_id = any(str(raw.get(k) or "").strip() for k in ("post_id", "id", "shortCode", "shortcode", "code"))
    url = str(raw.get("post_url") or raw.get("url") or "").strip()
    if not has_id and not url:
        reasons.append("missing_id")

    if url:
        if not (url.startswith("http://") or url.startswith("https://")) or len(url) < 10:
            reasons.append("invalid_url")
    elif require_url:
        reasons.append("missing_url")

    ts_raw = raw.get("published_at") or raw.get("timestamp")
    if ts_raw is not None and str(ts_raw).strip() != "":
        dt = _parse_iso_dt(ts_raw)
        ref_now = now or datetime.now(timezone.utc)
        if dt is None:
            reasons.append("invalid_timestamp")
        elif (dt - ref_now).total_seconds() > 300:
            reasons.append("future_timestamp")
    elif require_timestamp:
        reasons.append("missing_timestamp")

    caption = raw.get("caption")
    if caption is not None and not isinstance(caption, str):
        reasons.append("caption_not_text")

    for field in ("likes", "comments", "shares", "views"):
        if not _is_valid_count(raw.get(field)):
            reasons.append(f"invalid_{field}_count")

    return len(reasons) == 0, reasons


def evaluate_batch_sanity(
    items: list[dict[str, Any]],
    requested_count: Optional[int],
    searched_hashtags: list[str],
    duplicate_count: int,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Stage 1 Check 2: independent batch-level sanity check."""
    flags: list[str] = []
    n = len(items)
    norm_tags = [str(t).lstrip("#").strip().lower() for t in (searched_hashtags or []) if str(t).strip()]

    # Zero-result run
    if n == 0:
        flags.append("zero_result_run")

    # Hashtag match share
    matched = 0
    if n > 0 and norm_tags:
        for it in items:
            it_tags = " ".join(str(x).lstrip("#").lower() for x in (it.get("hashtags") or []))
            cap = str(it.get("caption") or "").lower()
            if any(t in it_tags or f"#{t}" in cap or t in cap for t in norm_tags):
                matched += 1
        match_share = round(matched / n, 3)
        if n >= 3 and match_share < 0.25:
            flags.append(f"low_hashtag_match_share ({match_share:.2f} < 0.25)")
    else:
        match_share = 1.0 if n > 0 else 0.0

    # Duplicate ratio
    dup_ratio = round(duplicate_count / n, 3) if n > 0 else 0.0
    if n >= 5 and dup_ratio > 0.80:
        flags.append(f"high_duplicate_ratio ({dup_ratio:.2f} > 0.80)")

    # Returned vs requested sanity
    if requested_count is not None and requested_count >= 10 and n > int(requested_count * 2.5):
        flags.append(f"excessive_items_returned ({n} vs requested {requested_count})")

    metrics = {
        "returned": n,
        "requested": requested_count,
        "hashtag_match_share": match_share,
        "duplicate_ratio": dup_ratio,
    }
    return len(flags) == 0, flags, metrics


def collect_for_brand(
    brand_id: str,
    brand_name: str,
    hashtags: list[str],
    fetch_fn: Optional[Callable[[list[str]], tuple[list[dict[str, Any]], Optional[str]]]] = None,
    store_instance=None,
    max_retries: int = 2,
    backoff_seconds: float = 1.0,
    requested_count: Optional[int] = None,
    require_url: bool = False,
    require_timestamp: bool = False,
    block_on_suspicious: bool = True,
) -> dict[str, Any]:
    """Incrementally collect posts, run Stage 1 Checks 1 & 2, quarantine invalid items, deduplicate, and preprocess."""
    db = store_instance or store
    collected_at = datetime.now(timezone.utc).isoformat()

    if fetch_fn is None:
        return {
            "status": "skipped",
            "brand_id": brand_id,
            "fetched": 0,
            "valid_items": 0,
            "quarantined_count": 0,
            "new_posts": 0,
            "updated_posts": 0,
            "deduped_skipped": 0,
            "snapshots_added": 0,
            "processed_count": 0,
            "suspicious_run": False,
            "sanity_flags": [],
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

    # Stage 1 Check 1: validate every item; quarantine invalid ones with reasons
    valid_items: list[dict[str, Any]] = []
    quarantined_count = 0
    quarantine_reasons: list[str] = []
    q_path = get_quarantine_path("stage1_collect")

    for raw in fetched_posts:
        ok, reasons = validate_raw_item(raw, require_url=require_url, require_timestamp=require_timestamp)
        if not ok:
            quarantined_count += 1
            quarantine_reasons.extend(reasons)
            append_jsonl(
                q_path,
                {
                    "stage": "stage1_collect",
                    "check": "check1",
                    "brand_id": brand_id,
                    "reasons": reasons,
                    "item": raw,
                    "quarantined_at": collected_at,
                },
            )
            continue
        valid_items.append(raw)

    # Preview duplicate count for Stage 1 Check 2 before writing
    seen_in_batch: set[str] = set()
    dup_preview = 0
    for raw in valid_items:
        pid = compute_post_id(raw)
        ch = compute_content_hash(raw)
        if pid in seen_in_batch:
            dup_preview += 1
            continue
        seen_in_batch.add(pid)
        existing = db.find_one("raw_posts", {"post_id": pid, "brand_id": brand_id})
        if existing is not None and existing.get("content_hash") == ch:
            dup_preview += 1

    sanity_ok, sanity_flags, sanity_metrics = evaluate_batch_sanity(
        items=valid_items,
        requested_count=requested_count,
        searched_hashtags=hashtags,
        duplicate_count=dup_preview,
    )

    suspicious_run = (not sanity_ok) and bool(fetched_posts or not last_error)
    record_stage_checks(
        "stage1_collect",
        check1_passed=len(valid_items),
        check1_failed=quarantined_count,
        check2_passed=1 if not suspicious_run else 0,
        check2_failed=1 if suspicious_run else 0,
        quarantined=quarantined_count,
        suspicious_runs=1 if suspicious_run else 0,
        reasons=list(set(quarantine_reasons)) + sanity_flags,
    )

    if suspicious_run:
        append_jsonl(
            q_path,
            {
                "stage": "stage1_collect",
                "check": "check2",
                "brand_id": brand_id,
                "suspicious_run": True,
                "flags": sanity_flags,
                "metrics": sanity_metrics,
                "quarantined_at": collected_at,
            },
        )
        if block_on_suspicious:
            return {
                "status": "flagged_suspicious",
                "brand_id": brand_id,
                "fetched": len(fetched_posts),
                "valid_items": len(valid_items),
                "quarantined_count": quarantined_count,
                "new_posts": 0,
                "updated_posts": 0,
                "deduped_skipped": dup_preview,
                "snapshots_added": 0,
                "processed_count": 0,
                "skipped_unchanged": 0,
                "suspicious_run": True,
                "sanity_flags": sanity_flags,
                "sanity_metrics": sanity_metrics,
                "error": last_error or f"Suspicious run flagged for human review: {', '.join(sanity_flags)}",
                "collected_at": collected_at,
            }

    new_posts = 0
    updated_posts = 0
    deduped_skipped = 0
    snapshots_added = 0
    raw_batch: list[dict[str, Any]] = []

    for raw in valid_items:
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
        "valid_items": len(valid_items),
        "quarantined_count": quarantined_count,
        "new_posts": new_posts,
        "updated_posts": updated_posts,
        "deduped_skipped": deduped_skipped,
        "snapshots_added": snapshots_added,
        "processed_count": prep_res["processed_count"],
        "skipped_unchanged": prep_res["skipped_unchanged"],
        "dropped_in_clean": prep_res.get("dropped_count", 0),
        "suspicious_run": suspicious_run,
        "sanity_flags": sanity_flags,
        "sanity_metrics": sanity_metrics,
        "error": last_error,
        "collected_at": collected_at,
    }


def collect_comments_for_posts(
    post_urls: list[str],
    domain: str = "other",
    fetch_comments_fn: Optional[Callable[[list[str], int, float], tuple[list[dict[str, Any]], Optional[str]]]] = None,
    store_instance=None,
) -> dict[str, Any]:
    """Collect REAL Instagram comments ONLY when COLLECT_COMMENTS=true (separate budget cap)."""
    if not collect_comments_enabled():
        return {
            "status": "disabled",
            "comments_collected": 0,
            "reason": "COLLECT_COMMENTS is false (sentiment: no real comments yet).",
        }
    cap_usd = max(0.05, float(os.environ.get("APIFY_COMMENTS_CAP_USD", "0.50") or "0.50"))
    max_items = max(1, int(os.environ.get("APIFY_COMMENTS_MAX_ITEMS", "50") or "50"))
    if fetch_comments_fn is None:
        return {
            "status": "skipped",
            "comments_collected": 0,
            "reason": "No comment fetcher configured.",
        }
    db = store_instance or store
    comments, err = fetch_comments_fn(post_urls[:10], max_items, cap_usd)
    stored = 0
    for c in comments or []:
        if not isinstance(c, dict):
            continue
        txt = str(c.get("text") or c.get("comment") or "").strip()
        if not txt:
            continue
        cid = str(c.get("comment_id") or c.get("id") or f"c_{hash(txt) & 0xffffffff:08x}")
        db.upsert_one(
            "comments",
            {"comment_id": cid},
            {
                "comment_id": cid,
                "post_id": c.get("post_id"),
                "post_url": c.get("post_url"),
                "domain": domain,
                "text": txt,
                "author": c.get("username") or c.get("author"),
                "data_origin": "real",
                "is_comment": True,
                "collected_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        stored += 1
    return {"status": "ok" if not err else "error", "comments_collected": stored, "error": err}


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
        if not paused_features_enabled():
            return [], "Reddit source is paused (set PAUSED_FEATURES_ENABLED=true to enable)."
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
