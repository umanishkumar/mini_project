"""Trend Intelligence Engine: windowed topic velocity, independent sentiment, fatigue & confidence."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from domains import load_domains, resolve_domain_key
from guardrails.policy import check_policy_text
from ml.classifiers import classifier_registry
from ml.topics import cluster_topics
from storage.store import store

WINDOW_HOURS: dict[str, int] = {
    "24h": 24,
    "3d": 72,
    "7d": 168,
    "30d": 720,
}

MIN_SAMPLE_FOR_TREND = 5


def _parse_dt(val: Any) -> Optional[datetime]:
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


def _engagement(post: dict[str, Any]) -> float:
    return float(
        int(post.get("likes") or 0)
        + 2 * int(post.get("comments") or 0)
        + 3 * int(post.get("shares") or 0)
    )


def compute_topic_trends(
    posts: list[dict[str, Any]],
    snapshots: list[dict[str, Any]] | None = None,
    comments: list[dict[str, Any]] | None = None,
    domain_or_brand: str = "",
    window: str = "7d",
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Compute per-topic trend direction, independent sentiment, content-fatigue, and confidence."""
    win = window if window in WINDOW_HOURS else "7d"
    hours = WINDOW_HOURS[win]
    ref_now = now or datetime.now(timezone.utc)
    cutoff = ref_now - timedelta(hours=hours)
    midpoint = ref_now - timedelta(hours=hours / 2.0)

    # Filter policy-compliant posts & keep timestamps
    safe_posts: list[dict[str, Any]] = []
    latest_dt: Optional[datetime] = None
    for p in posts or []:
        if not isinstance(p, dict):
            continue
        is_safe, _, _, _ = check_policy_text(str(p.get("caption") or ""))
        if not is_safe:
            continue
        dt = _parse_dt(p.get("published_at") or p.get("timestamp") or p.get("collected_at"))
        if dt and (latest_dt is None or dt > latest_dt):
            latest_dt = dt
        if dt is None or dt >= cutoff:
            safe_posts.append({**p, "_dt": dt})

    # Snapshot growth lookup by post_id
    snap_growth_by_post: dict[str, float] = {}
    if snapshots:
        by_pid: dict[str, list[tuple[datetime, float]]] = {}
        for s in snapshots:
            pid = str(s.get("post_id") or "")
            sdt = _parse_dt(s.get("captured_at"))
            if pid and sdt and sdt >= cutoff:
                eng = float(int(s.get("likes") or 0) + 2 * int(s.get("comments") or 0) + 3 * int(s.get("shares") or 0))
                by_pid.setdefault(pid, []).append((sdt, eng))
        for pid, pts in by_pid.items():
            if len(pts) >= 2:
                pts.sort(key=lambda x: x[0])
                base = max(pts[0][1], 1.0)
                snap_growth_by_post[pid] = (pts[-1][1] - pts[0][1]) / base

    # Map comments by post_id
    comments_by_post: dict[str, list[str]] = {}
    for c in comments or []:
        pid = str(c.get("post_id") or "")
        txt = str(c.get("text") or c.get("comment") or "").strip()
        if pid and txt:
            comments_by_post.setdefault(pid, []).append(txt)

    domain_key = resolve_domain_key(domain_or_brand)
    clustered = cluster_topics(safe_posts, brand_name=domain_or_brand, seed=42)
    raw_topics = clustered.get("topics") or []

    enriched_topics: list[dict[str, Any]] = []
    for t in raw_topics:
        t_posts = t.get("posts") or []
        n = len(t_posts)

        # Split into prior half vs recent half of window
        prior_eng: list[float] = []
        recent_eng: list[float] = []
        all_eng: list[float] = []
        snap_deltas: list[float] = []
        dated_count = 0

        for idx, p in enumerate(t_posts):
            eng = _engagement(p)
            all_eng.append(eng)
            pid = str(p.get("post_id") or "")
            if pid in snap_growth_by_post:
                snap_deltas.append(snap_growth_by_post[pid])
            dt = p.get("_dt")
            if dt is not None:
                dated_count += 1
                if dt >= midpoint:
                    recent_eng.append(eng)
                else:
                    prior_eng.append(eng)
            else:
                if idx >= n // 2:
                    recent_eng.append(eng)
                else:
                    prior_eng.append(eng)

        moving_avg = round(sum(all_eng) / max(n, 1), 2)
        prior_avg = sum(prior_eng) / max(len(prior_eng), 1)
        recent_avg = sum(recent_eng) / max(len(recent_eng), 1)

        if snap_deltas:
            eng_growth = sum(snap_deltas) / len(snap_deltas)
        elif prior_eng and prior_avg > 0:
            eng_growth = (recent_avg - prior_avg) / prior_avg
        else:
            eng_growth = 0.0

        vol_ratio = (len(recent_eng) - len(prior_eng)) / max(len(prior_eng), 1) if prior_eng else 0.0
        velocity = round(0.55 * eng_growth + 0.45 * vol_ratio, 4)

        if velocity >= 0.10:
            direction = "rising"
        elif velocity <= -0.10:
            direction = "falling"
        else:
            direction = "flat"

        # Independent sentiment computation (on comments if available, else captions)
        sent_texts: list[str] = []
        for p in t_posts:
            pid = str(p.get("post_id") or "")
            if pid in comments_by_post:
                sent_texts.extend(comments_by_post[pid][:5])
            elif p.get("caption"):
                sent_texts.append(str(p["caption"]))

        sent_counts: Counter[str] = Counter()
        sources: Counter[str] = Counter()
        for txt in sent_texts[:30]:
            pred = classifier_registry.predict_sentiment(txt, domain=domain_key)
            sent_counts[pred["label"]] += 1
            sources[pred.get("source", "llm")] += 1

        total_sent = max(sum(sent_counts.values()), 1)
        sent_score = round((sent_counts["positive"] - sent_counts["negative"]) / total_sent, 4)
        if sent_score >= 0.15:
            sent_label = "positive"
        elif sent_score <= -0.15:
            sent_label = "negative"
        else:
            sent_label = "neutral"

        # Content fatigue: volume/direction UP while sentiment DOWN
        content_fatigue = bool(direction == "rising" and (sent_score < -0.10 or sent_counts["negative"] > sent_counts["positive"]))

        # Sample size & confidence guard
        if n < MIN_SAMPLE_FOR_TREND:
            confidence = "low"
            trend_status = "insufficient data"
        elif n < 15:
            confidence = "medium"
            trend_status = direction
        else:
            confidence = "high"
            trend_status = direction

        window_coverage = round(dated_count / max(n, 1), 2)
        dominant_source = "ml" if sources["ml"] >= sources["llm"] and sources["ml"] > 0 else "llm"

        enriched_topics.append(
            {
                "topic_id": t.get("topic_id"),
                "label": t.get("label"),
                "keywords": t.get("keywords", []),
                "post_count": n,
                "sample_size": n,
                "window_coverage": window_coverage,
                "engagement_growth_rate": round(eng_growth, 4),
                "moving_average": moving_avg,
                "trend_velocity": velocity,
                "direction": direction,
                "trend_status": trend_status,
                "confidence": confidence,
                "sentiment": sent_label,
                "sentiment_score": sent_score,
                "sentiment_breakdown": {
                    "positive": sent_counts["positive"],
                    "negative": sent_counts["negative"],
                    "neutral": sent_counts["neutral"],
                },
                "content_fatigue": content_fatigue,
                "source": dominant_source,
            }
        )

    freshness = "fresh" if latest_dt and (ref_now - latest_dt) <= timedelta(hours=24) else ("stale" if latest_dt else "no_data")

    return {
        "domain_or_brand": domain_or_brand,
        "resolved_domain": domain_key,
        "window": win,
        "window_hours": hours,
        "total_posts_in_window": len(safe_posts),
        "topic_count": len(enriched_topics),
        "topics": enriched_topics,
        "data_freshness": freshness,
        "latest_post_at": latest_dt.isoformat() if latest_dt else None,
        "computed_at": ref_now.isoformat(),
    }


def get_trends_for_target(
    domain_or_brand: str,
    window: str = "7d",
    store_instance=None,
) -> dict[str, Any]:
    """Load posts, snapshots, and comments from store for a domain or brand_id and compute trends."""
    db = store_instance or store
    domains = load_domains()
    resolved = resolve_domain_key(domain_or_brand)

    all_posts = db.find("processed_posts") or db.find("raw_posts")
    if domain_or_brand in domains or resolved != "other":
        # Match posts belonging to brands in this domain, or matching domain_key
        profiles = db.find("brand_profiles")
        matching_brand_ids = {
            p.get("brand_id")
            for p in profiles
            if resolve_domain_key(p.get("industry")) == resolved
        }
        posts = [
            p for p in all_posts
            if p.get("domain") == resolved
            or p.get("brand_id") in matching_brand_ids
            or p.get("brand_id") == domain_or_brand
        ]
        if not posts:
            posts = all_posts
    else:
        posts = [p for p in all_posts if p.get("brand_id") == domain_or_brand]

    snapshots = db.find("snapshots")
    comments = db.find("comments")
    return compute_topic_trends(
        posts=posts,
        snapshots=snapshots,
        comments=comments,
        domain_or_brand=domain_or_brand,
        window=window,
    )
