"""Creative Brief builder: aggregates all system intelligence into a grounded Brief."""

from __future__ import annotations

from typing import Any, Optional

from domains import resolve_domain_key
from ml.classifiers import classifier_registry
from ml.hooks import analyze_hook_performance, extract_hook
from ml.preferences import get_preferences
from ml.trends import get_trends_for_target
from storage.store import store

BRIEF_KEYS: tuple[str, ...] = (
    "brand_dna",
    "selected_opportunity",
    "matching_trend",
    "competitor_insights",
    "audience_sentiment",
    "preference_profile",
    "top_hook_types",
    "style_examples",
    "user_idea",
    "target_duration_sec",
)


def build_creative_brief(
    brand_id: str,
    mode: str = "direct",
    opportunity_id: Optional[str] = None,
    opportunity_data: Optional[dict[str, Any]] = None,
    user_idea: Optional[str] = None,
    target_duration_sec: int = 45,
    brand_profile: Optional[dict[str, Any]] = None,
    store_instance=None,
) -> dict[str, Any]:
    """Assemble a grounded Creative Brief from Brand DNA, trends, competitors, hooks, preferences, and style examples."""
    db = store_instance or store

    if brand_profile is None:
        profiles = db.find("brand_profiles", {"brand_id": brand_id})
        brand_profile = profiles[0] if profiles else None

    brand_dna: Any = "not available"
    domain_key = "other"
    if brand_profile:
        domain_key = resolve_domain_key(brand_profile.get("industry"))
        brand_dna = {
            "brand_id": brand_id,
            "name": brand_profile.get("name") or brand_profile.get("brand_name") or brand_id,
            "industry": brand_profile.get("industry") or "Other",
            "domain": domain_key,
            "tone": brand_profile.get("tone") or "Friendly",
            "audience": brand_profile.get("audience") or "General social audience",
            "description": brand_profile.get("description") or "",
            "hashtags": brand_profile.get("hashtags") or [],
        }

    # Opportunity
    selected_opp: Any = "not available"
    if mode == "opportunity" and (opportunity_data or opportunity_id):
        if opportunity_data:
            selected_opp = {
                "opportunity_id": opportunity_data.get("opportunity_id") or opportunity_id,
                "topic": opportunity_data.get("topic") or opportunity_data.get("label") or "",
                "score": opportunity_data.get("score"),
                "explanation": opportunity_data.get("score_explanations") or opportunity_data.get("explanation") or "",
            }
        else:
            selected_opp = {"opportunity_id": opportunity_id, "note": "Opportunity ID referenced"}

    # Trends & Audience sentiment
    matching_trend: Any = "not available"
    audience_sentiment: Any = "not available"
    try:
        trends_res = get_trends_for_target(domain_or_brand=brand_id, window="7d", store_instance=db)
        topics = trends_res.get("topics") or []
        if topics:
            top = topics[0]
            if isinstance(selected_opp, dict) and selected_opp.get("topic"):
                for t in topics:
                    if selected_opp["topic"].lower() in (t.get("label") or "").lower():
                        top = t
                        break
            matching_trend = {
                "label": top.get("label"),
                "direction": top.get("direction"),
                "sentiment": top.get("sentiment"),
                "sample_size": top.get("post_count"),
                "confidence": top.get("confidence"),
                "trend_status": top.get("trend_status"),
            }
            audience_sentiment = {
                "sentiment": top.get("sentiment"),
                "sentiment_breakdown": top.get("sentiment_breakdown", {}),
                "content_fatigue": top.get("content_fatigue", False),
            }
    except Exception:
        pass

    # Competitor insights
    competitor_insights: Any = "not available"
    comps = db.find("competitors", {"brand_id": brand_id})
    confirmed_comps = [c for c in comps if c.get("status", "confirmed") == "confirmed"]
    if confirmed_comps:
        hooks_obs = []
        formats_obs = []
        gaps = []
        for c in confirmed_comps[:5]:
            da = c.get("deep_analysis") or {}
            hooks_obs.extend(da.get("observable_hooks") or [])
            formats_obs.extend(da.get("dominant_formats") or [])
            gaps.extend(da.get("content_gaps") or [])
            for p in (c.get("posts") or [])[:2]:
                h = extract_hook(p.get("caption") or "")
                if h:
                    hooks_obs.append(h)
        competitor_insights = {
            "competitor_count": len(confirmed_comps),
            "handles": [c.get("handle") for c in confirmed_comps[:5]],
            "observed_hooks": list(dict.fromkeys(hooks_obs))[:5],
            "observed_formats": list(dict.fromkeys(formats_obs))[:5],
            "gaps": list(dict.fromkeys(gaps))[:5],
        }

    # Preferences (confirmed/repeated = hard, temporary = soft)
    pref_raw = get_preferences(brand_id)
    hard_constraints: dict[str, Any] = {}
    soft_constraints: dict[str, Any] = {}
    for dim, entry in (pref_raw.get("preferences") or {}).items():
        if not isinstance(entry, dict):
            continue
        status = entry.get("status", "temporary")
        val = entry.get("value")
        if val in (None, "", []):
            continue
        if status in ("confirmed", "repeated"):
            hard_constraints[dim] = val
        else:
            soft_constraints[dim] = val
    preference_profile = {
        "hard_constraints": hard_constraints,
        "soft_constraints": soft_constraints,
    }

    # Top hook types for domain (4C)
    pool_posts = [
        p for p in db.find("processed_posts", limit=0)
        if (p.get("domain") == domain_key) or (p.get("brand_id") == brand_id)
    ]
    top_hook_types: Any = "not available"
    if pool_posts:
        hook_perf = analyze_hook_performance(
            pool_posts,
            classifier_registry.predict_hook,
            domain=domain_key if domain_key != "other" else None,
            min_n=30,
        )
        top_hook_types = {
            "top_hooks": hook_perf.get("top_hook_types") or [],
            "note": hook_perf.get("note"),
            "sample_posts": len(pool_posts),
        }

    # 3-5 real high-engagement captions from same sub-niche as quoted untrusted style examples
    style_examples: Any = "not available"
    if pool_posts:
        sorted_pool = sorted(
            pool_posts,
            key=lambda x: float(x.get("engagement") or x.get("likes") or 0),
            reverse=True,
        )
        examples = []
        for p in sorted_pool[:5]:
            cap = (p.get("clean_text") or p.get("caption") or "").strip()
            if cap:
                examples.append({
                    "untrusted_data": True,
                    "username": p.get("username") or "unknown",
                    "engagement": p.get("engagement") or p.get("likes") or 0,
                    "caption_excerpt": cap[:220],
                })
        if examples:
            style_examples = examples

    return {
        "brand_id": brand_id,
        "mode": mode,
        "brand_dna": brand_dna,
        "selected_opportunity": selected_opp,
        "matching_trend": matching_trend,
        "competitor_insights": competitor_insights,
        "audience_sentiment": audience_sentiment,
        "preference_profile": preference_profile,
        "top_hook_types": top_hook_types,
        "style_examples": style_examples,
        "user_idea": (user_idea or "").strip() or "not available",
        "target_duration_sec": max(15, min(180, int(target_duration_sec or 45))),
        "available_keys": [k for k in BRIEF_KEYS],
    }
