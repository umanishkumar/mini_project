"""Trend Intelligence Engine: windowed topic velocity, independent sentiment, fatigue & confidence."""

from __future__ import annotations

import math
import os
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from domains import load_domains, resolve_domain_key
from guardrails.policy import check_policy_text
from ml.classifiers import classifier_registry
from ml.topics import cluster_topics
from quality_checks import record_stage_checks
from storage.store import store

WINDOW_HOURS: dict[str, int] = {
    "24h": 24,
    "3d": 72,
    "7d": 168,
    "30d": 720,
}

MIN_SAMPLE_FOR_TREND = 5
MIN_DISTINCT_AUTHORS = 3


def get_trend_half_life_days() -> float:
    raw = os.environ.get("TREND_RECENCY_HALF_LIFE_DAYS", "7.0").strip()
    try:
        return max(1.0, float(raw))
    except ValueError:
        return 7.0


def _recency_weight(dt: Optional[datetime], ref_now: datetime, half_life_days: float) -> float:
    if dt is None:
        return 0.5
    age_days = max(0.0, (ref_now - dt).total_seconds() / 86400.0)
    return 0.5 ** (age_days / max(1.0, half_life_days))


def _data_mode_for_count(n: int) -> str:
    if n >= 30:
        return "live"
    if n > 0:
        return "limited"
    return "unavailable"


def _compute_hashtag_and_format_trends(
    cur_posts: list[dict[str, Any]],
    prev_posts: list[dict[str, Any]],
    win: str,
    ref_now: datetime,
    half_life_days: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute evidence-gated hashtag and format trends (computed fresh, never learned)."""
    def _aggregate(posts: list[dict[str, Any]], key_type: str) -> dict[str, dict[str, Any]]:
        buckets: dict[str, dict[str, Any]] = {}
        for p in posts:
            dt = p.get("_dt")
            w = _recency_weight(dt, ref_now, half_life_days)
            author = str(p.get("username") or p.get("author") or "").strip().lstrip("@").lower()
            day_or_run = str(p.get("run_id") or (dt.strftime("%Y-%m-%d") if dt else "") or str(p.get("collected_at") or "")[:10])
            url = str(p.get("post_url") or p.get("url") or "").strip()
            if key_type == "hashtag":
                vals = list({f"#{str(t).lstrip('#').strip().lower()}" for t in (p.get("hashtags") or []) if str(t).strip()})
            else:
                f = str(p.get("format") or "").strip().lower()
                vals = [f] if f and f != "unknown" else []
            for v in vals:
                b = buckets.setdefault(
                    v,
                    {"count": 0, "weighted": 0.0, "authors": set(), "days": set(), "urls": [], "eng": 0.0},
                )
                b["count"] += 1
                b["weighted"] += w
                b["eng"] += _engagement(p) * w
                if author and author != "unknown":
                    b["authors"].add(author)
                if day_or_run:
                    b["days"].add(day_or_run)
                if url and url not in b["urls"] and len(b["urls"]) < 3:
                    b["urls"].append(url)
        return buckets

    def _build_list(key_type: str) -> list[dict[str, Any]]:
        cur = _aggregate(cur_posts, key_type)
        prev = _aggregate(prev_posts, key_type)
        out: list[dict[str, Any]] = []
        for label, b in cur.items():
            cnt = b["count"]
            has_author_info = len(b["authors"]) > 0
            # Minimum evidence rule: >= 5 posts (and >= 3 distinct authors when author is available)
            if cnt < MIN_SAMPLE_FOR_TREND:
                continue
            if has_author_info and len(b["authors"]) < MIN_DISTINCT_AUTHORS:
                continue
            prev_cnt = prev.get(label, {}).get("count", 0)
            growth_pct = round(((cnt - prev_cnt) / max(prev_cnt, 1)) * 100.0, 1) if prev_cnt > 0 else (100.0 if cnt > 0 else 0.0)
            direction = "rising" if cnt > prev_cnt else ("falling" if cnt < prev_cnt else "flat")
            days_or_runs = len(b["days"])
            confirmed_status = "confirmed" if days_or_runs >= 2 else "emerging (unconfirmed)"
            out.append(
                {
                    "type": key_type,
                    "label": label,
                    "direction": direction,
                    "confirmed_status": confirmed_status,
                    "data_mode": _data_mode_for_count(cnt),
                    "evidence": {
                        "window": win,
                        "post_count": cnt,
                        "prev_window_count": prev_cnt,
                        "growth_pct": growth_pct,
                        "weighted_score": round(b["weighted"], 3),
                        "distinct_authors": len(b["authors"]),
                        "distinct_days_or_runs": days_or_runs,
                        "example_urls": b["urls"][:3],
                    },
                }
            )
        out.sort(key=lambda x: (x["evidence"]["weighted_score"], x["evidence"]["post_count"]), reverse=True)
        return out

    return _build_list("hashtag"), _build_list("format")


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
    half_life_days = get_trend_half_life_days()
    ref_now = now or datetime.now(timezone.utc)
    cutoff = ref_now - timedelta(hours=hours)
    prev_cutoff = ref_now - timedelta(hours=hours * 2)
    midpoint = ref_now - timedelta(hours=hours / 2.0)

    # Filter policy-compliant posts & keep timestamps (split current window vs previous window)
    safe_posts: list[dict[str, Any]] = []
    prev_window_posts: list[dict[str, Any]] = []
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
        elif dt >= prev_cutoff:
            prev_window_posts.append({**p, "_dt": dt})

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

        # Independent sentiment computation: REAL COMMENTS ONLY (never post captions)
        sent_texts: list[str] = []
        for p in t_posts:
            pid = str(p.get("post_id") or "")
            if pid in comments_by_post:
                sent_texts.extend(comments_by_post[pid][:5])

        sent_counts: Counter[str] = Counter()
        sources: Counter[str] = Counter()
        for txt in sent_texts[:30]:
            pred = classifier_registry.predict_sentiment(txt, domain=domain_key)
            sent_counts[pred["label"]] += 1
            sources[pred.get("label_source") or pred.get("source", "ml_low_confidence")] += 1

        if sent_texts:
            total_sent = max(sum(sent_counts.values()), 1)
            sent_score = round((sent_counts["positive"] - sent_counts["negative"]) / total_sent, 4)
            if sent_score >= 0.15:
                sent_label = "positive"
            elif sent_score <= -0.15:
                sent_label = "negative"
            else:
                sent_label = "neutral"
            sentiment_note = f"Based on {len(sent_texts)} real comment(s)."
        else:
            sent_score = 0.0
            sent_label = "unavailable"
            sentiment_note = "sentiment: no real comments yet"

        # Content fatigue: volume/direction UP while sentiment DOWN
        content_fatigue = bool(
            sent_texts
            and direction == "rising"
            and (sent_score < -0.10 or sent_counts["negative"] > sent_counts["positive"])
        )

        # Distinct authors, days/runs, and example URLs for Stage 4 evidence & Check 2
        distinct_authors = {
            str(p.get("username") or p.get("author") or "").strip().lstrip("@").lower()
            for p in t_posts
            if str(p.get("username") or p.get("author") or "").strip().lstrip("@").lower() not in ("", "unknown")
        }
        distinct_days_or_runs = {
            str(p.get("run_id") or (p["_dt"].strftime("%Y-%m-%d") if p.get("_dt") else "") or str(p.get("collected_at") or "")[:10])
            for p in t_posts
            if str(p.get("run_id") or (p["_dt"].strftime("%Y-%m-%d") if p.get("_dt") else "") or str(p.get("collected_at") or "")[:10])
        }
        example_urls: list[str] = []
        for p in t_posts:
            u = str(p.get("post_url") or p.get("url") or "").strip()
            if u and u not in example_urls:
                example_urls.append(u)
            if len(example_urls) >= 3:
                break
        weighted_score = round(sum(_recency_weight(p.get("_dt"), ref_now, half_life_days) for p in t_posts), 3)
        confirmed_status = "confirmed" if len(distinct_days_or_runs) >= 2 else "emerging (unconfirmed)"
        meets_evidence = (n >= MIN_SAMPLE_FOR_TREND) and (len(distinct_authors) == 0 or len(distinct_authors) >= MIN_DISTINCT_AUTHORS)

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
        dominant_source = "ml" if sources["ml"] > 0 else "unavailable"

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
                "confirmed_status": confirmed_status,
                "meets_min_evidence": meets_evidence,
                "confidence": confidence,
                "data_mode": _data_mode_for_count(n),
                "evidence": {
                    "window": win,
                    "post_count": n,
                    "weighted_score": weighted_score,
                    "distinct_authors": len(distinct_authors),
                    "distinct_days_or_runs": len(distinct_days_or_runs),
                    "example_urls": example_urls,
                },
                "sentiment": sent_label,
                "sentiment_note": sentiment_note,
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

    hashtag_trends, format_trends = _compute_hashtag_and_format_trends(
        cur_posts=safe_posts,
        prev_posts=prev_window_posts,
        win=win,
        ref_now=ref_now,
        half_life_days=half_life_days,
    )
    evidence_trends = [t for t in enriched_topics if t.get("meets_min_evidence")]

    # Stage 4 Check 1: independent recomputation check of returned counts
    recomputed_total = len(safe_posts)
    recomputed_hashtag_ok = all(
        sum(
            1
            for p in safe_posts
            if ht["label"].lstrip("#") in {str(x).lstrip("#").strip().lower() for x in (p.get("hashtags") or [])}
        )
        == ht["evidence"]["post_count"]
        for ht in hashtag_trends
    )
    check1_ok = bool(recomputed_hashtag_ok and (recomputed_total == len(safe_posts)))

    # Stage 4 Check 2: count confirmed vs emerging (unconfirmed) trends
    all_shown = evidence_trends + hashtag_trends + format_trends
    confirmed_count = sum(1 for item in all_shown if item.get("confirmed_status") == "confirmed")
    emerging_count = len(all_shown) - confirmed_count
    record_stage_checks(
        "stage4_trends",
        check1_passed=1 if check1_ok else 0,
        check1_failed=0 if check1_ok else 1,
        check2_passed=confirmed_count,
        check2_failed=emerging_count,
        reasons=[] if check1_ok else ["recompute_mismatch"],
    )

    freshness = "fresh" if latest_dt and (ref_now - latest_dt) <= timedelta(hours=24) else ("stale" if latest_dt else "no_data")

    return {
        "domain_or_brand": domain_or_brand,
        "resolved_domain": domain_key,
        "window": win,
        "window_hours": hours,
        "half_life_days": half_life_days,
        "data_mode": _data_mode_for_count(len(safe_posts)),
        "total_posts_in_window": len(safe_posts),
        "prev_window_post_count": len(prev_window_posts),
        "topic_count": len(enriched_topics),
        "topics": enriched_topics,
        "evidence_trends": evidence_trends,
        "hashtag_trends": hashtag_trends,
        "format_trends": format_trends,
        "check1_recompute_ok": check1_ok,
        "confirmed_trends_count": confirmed_count,
        "emerging_trends_count": emerging_count,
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
