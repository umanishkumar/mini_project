"""Opportunity scoring: momentum (7-day half-life), brand fit, and competitive whitespace."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .weights import compute_weights


def _parse_timestamp(ts: Any) -> Optional[datetime]:
    if not ts:
        return None
    if isinstance(ts, (int, float)):
        try:
            return datetime.fromtimestamp(float(ts), tz=timezone.utc)
        except Exception:
            return None
    s = str(ts).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _post_engagement(post: dict[str, Any]) -> float:
    likes = float(post.get("likes") or 0)
    comments = float(post.get("comments") or 0)
    shares = float(post.get("shares") or 0)
    views = float(post.get("views") or 0)
    return max(0.0, likes + 2.0 * comments + 3.0 * shares + 0.05 * views)


def compute_topic_momentum(posts: list[dict[str, Any]], now: Optional[datetime] = None) -> float:
    """Recency-weighted engagement (half-life 7 days) vs the older half of the same topic."""
    if not posts:
        return 0.0
    now = now or datetime.now(timezone.utc)
    half_life_days = 7.0

    dated_posts: list[tuple[datetime, float]] = []
    for idx, p in enumerate(posts):
        dt = _parse_timestamp(p.get("timestamp"))
        eng = _post_engagement(p)
        if dt is not None:
            dated_posts.append((dt, eng))

    if len(dated_posts) < 2:
        # Fallback if timestamps are missing: compare first half vs second half engagement
        engs = [_post_engagement(p) for p in posts]
        if len(engs) == 1:
            return float(np.clip(1.0 / (1.0 + math.exp(-engs[0] / 500.0)), 0.0, 1.0))
        mid = len(engs) // 2
        recent_avg = float(np.mean(engs[:mid])) if mid > 0 else 0.0
        older_avg = float(np.mean(engs[mid:])) if len(engs[mid:]) > 0 else 0.0
        ratio = (recent_avg + 1.0) / (older_avg + 1.0)
        return float(np.clip(ratio / (ratio + 1.0), 0.0, 1.0))

    dated_posts.sort(key=lambda x: x[0], reverse=True)
    mid = max(1, len(dated_posts) // 2)
    recent_slice = dated_posts[:mid]
    older_slice = dated_posts[mid:]

    def weighted_eng(slice_items: list[tuple[datetime, float]]) -> float:
        total_w = 0.0
        total_v = 0.0
        for dt, eng in slice_items:
            age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
            decay = 0.5 ** (age_days / half_life_days)
            total_w += decay
            total_v += decay * eng
        return total_v / max(total_w, 1e-6)

    recent_val = weighted_eng(recent_slice)
    older_val = weighted_eng(older_slice) if older_slice else recent_val
    ratio = (recent_val + 1.0) / (older_val + 1.0)
    score = ratio / (ratio + 1.0)
    return float(np.clip(score, 0.0, 1.0))


def build_brand_dna_text(
    brand: dict[str, Any],
    approved_captions: list[str] | None = None,
) -> str:
    """Combine brand description, tone, industry, audience, hashtags, and approved captions."""
    parts = [
        str(brand.get("name") or ""),
        str(brand.get("industry") or ""),
        str(brand.get("tone") or ""),
        str(brand.get("audience") or ""),
        str(brand.get("description") or ""),
        " ".join(str(t) for t in (brand.get("hashtags") or [])),
        " ".join(approved_captions or []),
    ]
    return " ".join(p.strip() for p in parts if p and p.strip())


def _compute_audience_interest(topic: dict[str, Any]) -> float:
    """Deterministic audience interest from comment/share conversation density in [0, 1]."""
    if "audience_interest" in topic and topic["audience_interest"] is not None:
        return float(np.clip(float(topic["audience_interest"]), 0.0, 1.0))
    posts = topic.get("posts") or []
    if not posts:
        return 0.5
    ratios: list[float] = []
    for p in posts:
        likes = max(0.0, float(p.get("likes") or 0))
        comments = max(0.0, float(p.get("comments") or 0))
        shares = max(0.0, float(p.get("shares") or 0))
        # High comment+share relative to likes+10 indicates active audience curiosity
        density = (2.0 * comments + 3.0 * shares) / max(likes + 10.0, 10.0)
        ratios.append(min(1.0, density * 2.5))
    return float(np.clip(np.mean(ratios), 0.0, 1.0))


def _compute_sentiment_signal(topic: dict[str, Any]) -> float:
    """Map topic sentiment_score [-1, 1] or label to [0, 1] (0.5 = neutral)."""
    if "sentiment_score" in topic and topic["sentiment_score"] is not None:
        return float(np.clip((float(topic["sentiment_score"]) + 1.0) / 2.0, 0.0, 1.0))
    lbl = str(topic.get("sentiment") or "neutral").lower()
    if lbl == "positive":
        return 0.8
    if lbl == "negative":
        return 0.2
    return 0.5


def _compute_preference_signal(topic: dict[str, Any], preference_profile: Optional[dict[str, Any]]) -> float:
    """Score how well a topic matches the brand's active preference profile in [0, 1]."""
    if not preference_profile:
        return 0.5
    prefs = preference_profile.get("preferences") or preference_profile
    pref_topics = prefs.get("topics") or {}
    val = pref_topics.get("value") if isinstance(pref_topics, dict) else pref_topics
    if not val:
        return 0.5
    if isinstance(val, str):
        preferred_terms = [v.strip().lower() for v in val.split(",") if v.strip()]
    elif isinstance(val, list):
        preferred_terms = [str(v).strip().lower() for v in val if str(v).strip()]
    else:
        return 0.5
    if not preferred_terms:
        return 0.5
    haystack = " ".join([
        str(topic.get("label") or ""),
        " ".join(str(k) for k in (topic.get("keywords") or [])),
        str(topic.get("centroid_text") or "")[:300],
    ]).lower()
    hits = sum(1 for term in preferred_terms if term in haystack)
    return float(np.clip(0.5 + 0.5 * min(1.0, hits / max(len(preferred_terms), 1)), 0.0, 1.0))


def score_opportunities(
    topics: list[dict[str, Any]],
    brand: dict[str, Any],
    approved_captions: list[str] | None = None,
    weights_override: list[float] | None = None,
    preference_profile: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Compute [momentum, fit, whitespace, sentiment, audience_interest, preference] and opportunity in [0, 1]."""
    if not topics:
        weights_info = compute_weights(brand_name=brand.get("name"))
        return {
            "opportunities": [],
            "weights_used": weights_override or weights_info["weights"],
            "weights_info": weights_info,
        }

    brand_dna = build_brand_dna_text(brand, approved_captions=approved_captions)
    topic_texts = [str(t.get("centroid_text") or t.get("label") or "") for t in topics]

    # Compute cosine similarity between topic centroids and brand DNA vector
    fits: list[float] = []
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=3000)
        mat = vec.fit_transform([brand_dna] + topic_texts)
        brand_vec = mat[0:1]
        topic_vecs = mat[1:]
        sims = cosine_similarity(topic_vecs, brand_vec).ravel()
        fits = [float(np.clip(s, 0.0, 1.0)) for s in sims]
    except Exception:
        fits = [0.5 for _ in topics]

    weights_info = compute_weights(brand_name=brand.get("name"))
    w = weights_override or weights_info["weights"]
    w_arr = np.array(w, dtype=float)
    if float(w_arr.sum()) <= 0:
        w_arr = np.array([0.4, 0.3, 0.3], dtype=float)
    w_arr = w_arr / float(w_arr.sum())

    scored: list[dict[str, Any]] = []
    for topic, fit_score in zip(topics, fits):
        momentum = compute_topic_momentum(topic.get("posts") or [])
        comp_share = float(np.clip(topic.get("competitor_share", 0.0), 0.0, 1.0))
        brand_share = float(np.clip(topic.get("brand_share", 0.0), 0.0, 1.0))

        base_whitespace = 1.0 - comp_share
        # Boost when topic is brand-relevant (fit > 0.1) and brand_share ~ 0
        boost = 0.15 * fit_score * max(0.0, 1.0 - brand_share * 4.0)
        whitespace = float(np.clip(base_whitespace + boost, 0.0, 1.0))

        base_opp = float(np.clip(np.dot(w_arr, [momentum, fit_score, whitespace]), 0.0, 1.0))
        sentiment_sig = _compute_sentiment_signal(topic)
        audience_interest = _compute_audience_interest(topic)
        preference_sig = _compute_preference_signal(topic, preference_profile)
        opp = float(
            np.clip(
                0.70 * base_opp + 0.12 * sentiment_sig + 0.10 * audience_interest + 0.08 * preference_sig,
                0.0,
                1.0,
            )
        )

        # Plain-English, marketer-friendly explanation for every score
        if momentum >= 0.65:
            mom_phrase = "gaining strong momentum right now"
        elif momentum >= 0.45:
            mom_phrase = "getting steady engagement this week"
        else:
            mom_phrase = "moving slowly compared to older posts"

        if fit_score >= 0.25:
            fit_phrase = "a natural match for your brand voice"
        elif fit_score >= 0.12:
            fit_phrase = "a solid fit for your audience"
        else:
            fit_phrase = "a fresh adjacent angle outside your usual tags"

        if whitespace >= 0.75:
            ws_phrase = "wide open with very little competitor noise"
        elif whitespace >= 0.45:
            ws_phrase = "moderately open with room to stand out"
        else:
            ws_phrase = "heavily crowded by competitors"

        sent_phrase = (
            "positive audience mood"
            if sentiment_sig >= 0.60
            else ("mixed/cautious mood" if sentiment_sig >= 0.40 else "critical or frustrated mood")
        )
        interest_phrase = (
            "high comment & share curiosity"
            if audience_interest >= 0.60
            else ("steady conversation" if audience_interest >= 0.35 else "passive scrolling")
        )
        pref_phrase = (
            "matches your saved brand preferences"
            if preference_sig > 0.55
            else "neutral against your saved preferences"
        )

        why = (
            f"This topic is {mom_phrase} and is {ws_phrase} "
            f"({int(comp_share * 100)}% competitor posts across {topic.get('post_count', 0)} posts). "
            f"It is {fit_phrase}, shows {sent_phrase} with {interest_phrase}, and {pref_phrase}."
        )

        score_explanations = {
            "momentum": f"{int(momentum * 100)}% — {mom_phrase}.",
            "fit": f"{int(fit_score * 100)}% — {fit_phrase}.",
            "whitespace": f"{int(whitespace * 100)}% — {ws_phrase}.",
            "sentiment": f"{int(sentiment_sig * 100)}% — {sent_phrase}.",
            "audience_interest": f"{int(audience_interest * 100)}% — {interest_phrase}.",
            "preference_signal": f"{int(preference_sig * 100)}% — {pref_phrase}.",
            "opportunity": f"{int(opp * 100)}% overall deterministic opportunity score.",
        }

        scored.append(
            {
                "topic_id": topic["topic_id"],
                "label": topic["label"],
                "keywords": topic.get("keywords", []),
                "post_count": int(topic.get("post_count", 0)),
                "example_captions": topic.get("example_captions", [])[:4],
                "competitor_share": round(comp_share, 4),
                "brand_share": round(brand_share, 4),
                "momentum": round(momentum, 4),
                "fit": round(fit_score, 4),
                "whitespace": round(whitespace, 4),
                "sentiment_signal": round(sentiment_sig, 4),
                "audience_interest": round(audience_interest, 4),
                "preference_signal": round(preference_sig, 4),
                "opportunity": round(opp, 4),
                "why": why,
                "score_explanations": score_explanations,
                "method": topic.get("method", "kmeans_silhouette"),
            }
        )

    scored.sort(key=lambda x: x["opportunity"], reverse=True)
    return {
        "opportunities": scored,
        "weights_used": [round(float(x), 4) for x in w_arr],
        "weights_info": weights_info,
    }
