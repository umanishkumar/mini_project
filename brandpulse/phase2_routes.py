"""FastAPI router for BrandPulse Phase 1 (Guard, Auth, Feedback, Onboarding, Collector) and Phase 2 (Domains, Competitors, Trends, Models)."""

from __future__ import annotations

import os
from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from auth import (
    LoginRequest,
    SignupRequest,
    assert_brand_ownership,
    get_current_user,
    is_auth_required,
    login_user,
    make_brand_id,
    signup_user,
)
from collector import (
    collect_for_brand,
    get_refresh_status,
    get_scheduler_status,
    serve_then_refresh,
)
from competitors import analyze_confirmed_competitor, discover_competitors
from domains import load_domains
from guardrails.dependency import guard_input_dependency
from guardrails.guard_model import guard_model
from guardrails.policy import to_human_readable
from guardrails.schemas import normalize_text
from ml.classifiers import (
    CATEGORY_MODEL_PATH,
    FORMAT_MODEL_PATH,
    SENTIMENT_MODEL_PATH,
    DomainRequiredError,
    classifier_registry,
)
from ml.evaluation import evaluate_offline_replay
from ml.hooks import analyze_hook_performance
from ml.monitoring import LabelRejected, compute_daily_drift, get_review_queue, resolve_review_item
from ml.preferences import (
    get_preferences,
    record_preference_signal,
    reset_preferences,
    update_preferences,
)
from ml.trends import get_trends_for_target
from ml.weights import compute_weights, record_feedback
from onboarding import ONBOARDING_INDUSTRIES, extract_brand_dna
from storage.store import store

router = APIRouter(tags=["BrandPulse Intelligence Layer"])

_fetch_apify_fn: Optional[Callable[[list[str]], tuple[list[dict[str, Any]], Optional[str]]]] = None


def set_apify_fetcher(fn: Callable[[list[str]], tuple[list[dict[str, Any]], Optional[str]]]) -> None:
    global _fetch_apify_fn
    _fetch_apify_fn = fn


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------

class GuardCheckRequest(BaseModel):
    text: str


class FeedbackRequest(BaseModel):
    idea_id: str
    topic_id: str = "general"
    action: str  # approve | reject
    brand_name: Optional[str] = None
    brand_id: Optional[str] = None
    momentum: float = 0.5
    fit: float = 0.5
    whitespace: float = 0.5


class OnboardingExtractRequest(BaseModel):
    brand_id: Optional[str] = None
    brand_name: str
    description: str


class OnboardingConfirmRequest(BaseModel):
    brand_id: Optional[str] = None
    brand_name: str
    industry: str = "Other"
    subcategory: str = ""
    products: list[str] = []
    audience: str = ""
    market: str = "India"
    niche: str = ""
    tone: str = "Bold, Gen-Z"
    goals: str = "Awareness and community growth"
    competitors: list[str] = []
    hashtags: list[str] = []
    description: str = ""


class CollectorRunRequest(BaseModel):
    brand_id: Optional[str] = None
    name: str
    hashtags: list[str] = []


class DirectScriptRequest(BaseModel):
    brand_name: str = "Brand"
    tone: str = "Bold, Gen-Z"
    topic_or_brief: str
    target_duration: str = "3-5 min"


class CompetitorDiscoverRequest(BaseModel):
    brand_id: str


class CompetitorConfirmRequest(BaseModel):
    brand_id: str
    handle: str
    action: str = "confirm"  # confirm | reject | add_manual
    niche: Optional[str] = None
    profile_link: Optional[str] = None
    main_content_themes: list[str] = []
    observable_content_patterns: list[str] = []
    public_engagement_indicators: dict = {}
    relevance_score: Optional[float] = None
    relevance_breakdown: dict = {}
    why_relevant: Optional[str] = None
    posts: list[dict] = []


class ModelPredictRequest(BaseModel):
    text: str
    task: str = "sentiment"  # sentiment | category | format
    domain: Optional[str] = None
    media_type: str = "UNKNOWN"


class PreferenceSignalRequest(BaseModel):
    signal_type: str = "approve"  # approve | reject | edit | save | repeated_topic_selection | authorised_performance
    updates: dict[str, Any] = {}
    confirm: bool = False


class PreferenceEditRequest(BaseModel):
    preferences: dict[str, Any]
    confirm: bool = True


# ---------------------------------------------------------------------------
# Phase 1: Guard, Auth, Feedback, Onboarding, Storage, Collector
# ---------------------------------------------------------------------------

@router.get("/api/guard/policy")
def guard_policy():
    return to_human_readable()


@router.get("/api/guard/status")
def guard_status():
    return {
        "status": "active",
        "model_loaded": guard_model.load(),
        "policy": to_human_readable(),
    }


@router.post("/api/guard/check", dependencies=[Depends(guard_input_dependency)])
def guard_check(payload: GuardCheckRequest):
    return {"status": "safe", "normalized": normalize_text(payload.text)}


@router.post("/api/auth/signup")
def auth_signup(payload: SignupRequest):
    return signup_user(payload)


@router.post("/api/auth/login")
def auth_login(payload: LoginRequest):
    return login_user(payload)


@router.post("/api/feedback", dependencies=[Depends(get_current_user), Depends(guard_input_dependency)])
def submit_feedback(payload: FeedbackRequest, current_user: Optional[dict] = Depends(get_current_user)):
    resolved_bid = assert_brand_ownership(current_user, payload.brand_id)
    ev = record_feedback(
        idea_id=payload.idea_id,
        topic_id=payload.topic_id,
        action=payload.action,
        brand_name=payload.brand_name,
        brand_id=resolved_bid or payload.brand_id,
        momentum=payload.momentum,
        fit=payload.fit,
        whitespace=payload.whitespace,
    )
    weights = compute_weights(brand_name=payload.brand_name, brand_id=resolved_bid or payload.brand_id)
    return {"status": "recorded", "event": ev, "weights": weights}


@router.get("/api/model/weights")
def get_model_weights(brand_name: Optional[str] = None, brand_id: Optional[str] = None):
    return compute_weights(brand_name=brand_name, brand_id=brand_id)


@router.post("/api/onboarding/extract", dependencies=[Depends(guard_input_dependency)])
def onboarding_extract(payload: OnboardingExtractRequest):
    dna = extract_brand_dna(brand_name=payload.brand_name, description=payload.description)
    return {
        "status": "extracted",
        "brand_id": payload.brand_id or make_brand_id(payload.brand_name),
        "dna": dna,
        "industries": list(ONBOARDING_INDUSTRIES),
    }


@router.post("/api/onboarding/confirm", dependencies=[Depends(guard_input_dependency)])
def onboarding_confirm(payload: OnboardingConfirmRequest):
    b_id = payload.brand_id or make_brand_id(payload.brand_name)
    profile = payload.model_dump()
    profile["brand_id"] = b_id
    profile["name"] = payload.brand_name
    store.upsert_one("brand_profiles", {"brand_id": b_id}, profile)
    for comp in payload.competitors:
        store.upsert_one(
            "competitors",
            {"brand_id": b_id, "name": comp.lower()},
            {"brand_id": b_id, "name": comp, "handle": f"@{comp.lstrip('@')}", "status": "confirmed"},
        )
    return {"status": "confirmed", "brand_id": b_id, "profile": profile}


@router.get("/api/data/status")
def data_status(brand_id: Optional[str] = None):
    from worker import get_worker_status

    status = store.get_data_status(brand_id=brand_id)
    status["scheduler"] = get_scheduler_status()
    status["worker"] = get_worker_status()
    return status


@router.post("/api/collector/run", dependencies=[Depends(guard_input_dependency)])
def run_collector_now(config: CollectorRunRequest):
    b_id = config.brand_id or make_brand_id(config.name)
    terms = [t if str(t).startswith("#") else f"#{t}" for t in (config.hashtags or []) if str(t).strip()]
    return collect_for_brand(
        brand_id=b_id,
        brand_name=config.name,
        hashtags=terms,
        fetch_fn=_fetch_apify_fn,
    )


def _call_groq_for_direct_script(
    brand_name: str,
    brief: str,
    tone: str,
    target_duration: str,
    scene_range: str,
    word_range: str,
) -> Optional[dict]:
    import requests
    from config import GROQ_API_BASE, GROQ_API_KEY, GROQ_MAX_TOKENS, GROQ_MODEL

    api_key = os.environ.get("GROQ_API_KEY", GROQ_API_KEY or "").strip()
    if not api_key:
        return None

    system_prompt = (
        "You are a senior short-form & YouTube scriptwriter for brands. "
        "Return ONLY valid JSON with keys: title (str), logline (str), "
        "scenes (list of {scene_number: int, visual: str, dialogue: str, duration_sec: int}), "
        "full_script_document (str)."
    )
    user_prompt = (
        f"Brand: {brand_name}\n"
        f"Brief: {brief}\n"
        f"Tone: {tone}\n"
        f"Target duration: {target_duration} ({scene_range} scenes, {word_range} words)\n"
        "Write an engaging, policy-compliant video script."
    )
    resp = requests.post(
        f"{GROQ_API_BASE}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": GROQ_MODEL,
            "temperature": 0.5,
            "max_tokens": GROQ_MAX_TOKENS,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=25,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    start, end = content.find("{"), content.rfind("}") + 1
    if start == -1 or end <= start:
        return None
    parsed = json.loads(content[start:end])
    if not isinstance(parsed, dict) or not parsed.get("full_script_document") or not isinstance(parsed.get("scenes"), list):
        return None
    return parsed


@router.post("/api/script/direct", dependencies=[Depends(guard_input_dependency)])
def generate_direct_script(payload: DirectScriptRequest):
    dur_lower = (payload.target_duration or "").lower()
    if "60" in dur_lower or "90" in dur_lower:
        scene_range, word_range = "5 to 7", "350 to 500"
    elif "2-3" in dur_lower or "3 min" in dur_lower:
        scene_range, word_range = "8 to 10", "700 to 1,000"
    elif "8-10" in dur_lower or "10 min" in dur_lower:
        scene_range, word_range = "16 to 20", "2,000 to 2,800"
    else:
        scene_range, word_range = "11 to 14", "1,200 to 1,600"

    base = {
        "status": "ready",
        "brand_name": payload.brand_name,
        "tone": payload.tone,
        "scene_range": scene_range,
        "word_range": word_range,
        "brief": payload.topic_or_brief,
    }

    try:
        generated = _call_groq_for_direct_script(
            brand_name=payload.brand_name,
            brief=payload.topic_or_brief,
            tone=payload.tone,
            target_duration=payload.target_duration,
            scene_range=scene_range,
            word_range=word_range,
        )
    except Exception as exc:
        base["generated"] = False
        base["message"] = f"LLM script generation failed ({exc}); returning brief only."
        return base

    if not generated:
        base["generated"] = False
        base["message"] = "GROQ_API_KEY is not configured; returning structured brief only."
        return base

    # Validate output through guard/policy check
    full_doc = str(generated.get("full_script_document") or "")
    policy_label, policy_conf = guard_model.predict(full_doc)
    if policy_label in {"policy_violation", "abusive"} and float(policy_conf) >= 0.7:
        base["generated"] = False
        base["message"] = "Generated script failed safety guard; returning brief only."
        return base

    base.update({
        "generated": True,
        "title": str(generated.get("title") or f"{payload.brand_name} Script"),
        "logline": str(generated.get("logline") or ""),
        "scenes": list(generated.get("scenes") or []),
        "full_script_document": full_doc,
    })
    return base


# ---------------------------------------------------------------------------
# Phase 2: Domains, Competitors, Windowed Trends, Model Cards & Predictions
# ---------------------------------------------------------------------------

@router.get("/api/domains")
def list_domains():
    """Return the 5 supported domains + Other, indicating whether trained models exist."""
    raw_domains = load_domains()
    artifacts_ready = all(
        p.exists() for p in (SENTIMENT_MODEL_PATH, CATEGORY_MODEL_PATH, FORMAT_MODEL_PATH)
    )
    items = []
    for key, info in raw_domains.items():
        items.append(
            {
                "key": key,
                "display_name": info.get("display_name", key),
                "trained_models_available": bool(info.get("trained_models_available", True) and artifacts_ready),
                "sub_niches": info.get("sub_niches", []),
                "seed_hashtags": info.get("seed_hashtags", []),
            }
        )
    items.append(
        {
            "key": "other",
            "display_name": "Other (LLM Fallback)",
            "trained_models_available": False,
            "sub_niches": [],
            "seed_hashtags": [],
        }
    )
    return {"domains": items, "artifacts_ready": artifacts_ready}


@router.post("/api/competitors/discover", dependencies=[Depends(get_current_user), Depends(guard_input_dependency)])
def api_discover_competitors(payload: CompetitorDiscoverRequest, current_user: Optional[dict] = Depends(get_current_user)):
    """Discover potential competitors for a confirmed brand profile, ranked strictly by relevance."""
    resolved_bid = assert_brand_ownership(current_user, payload.brand_id) or payload.brand_id
    profiles = store.find("brand_profiles", query={"brand_id": resolved_bid})
    if not profiles:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "BRAND_NOT_CONFIRMED",
                "message": f"Confirmed brand profile '{resolved_bid}' not found. Confirm Brand DNA first.",
            },
        )
    return discover_competitors(profiles[0], fetch_fn=_fetch_apify_fn, store_instance=store)


@router.post("/api/competitors/confirm", dependencies=[Depends(get_current_user), Depends(guard_input_dependency)])
def api_confirm_competitor(payload: CompetitorConfirmRequest, current_user: Optional[dict] = Depends(get_current_user)):
    """Confirm, reject, or manually add a competitor; run deep analysis only on confirmed ones."""
    resolved_bid = assert_brand_ownership(current_user, payload.brand_id) or payload.brand_id
    action = payload.action.strip().lower()
    if action not in ("confirm", "reject", "add_manual"):
        raise HTTPException(status_code=400, detail="action must be confirm, reject, or add_manual")

    clean_handle = payload.handle.strip().lstrip("@")
    if not clean_handle:
        raise HTTPException(status_code=400, detail="Competitor handle is required")
    norm_handle = f"@{clean_handle}"

    profiles = store.find("brand_profiles", query={"brand_id": resolved_bid})
    brand_profile = profiles[0] if profiles else {"brand_id": resolved_bid, "hashtags": []}

    status_val = "rejected" if action == "reject" else "confirmed"
    record = {
        "brand_id": resolved_bid,
        "name": clean_handle.lower(),
        "handle": norm_handle,
        "profile_link": payload.profile_link or f"https://www.instagram.com/{clean_handle}/",
        "niche": payload.niche or brand_profile.get("industry") or "Other",
        "main_content_themes": payload.main_content_themes,
        "observable_content_patterns": payload.observable_content_patterns,
        "public_engagement_indicators": payload.public_engagement_indicators,
        "relevance_score": payload.relevance_score,
        "relevance_breakdown": payload.relevance_breakdown,
        "why_relevant": payload.why_relevant,
        "status": status_val,
        "manual": action == "add_manual",
        "posts": payload.posts,
    }

    if status_val == "confirmed":
        record["deep_analysis"] = analyze_confirmed_competitor(record, brand_profile)
    else:
        record["deep_analysis"] = None

    store.upsert_one(
        "competitors",
        {"brand_id": resolved_bid, "name": clean_handle.lower()},
        record,
    )
    all_comps = store.find("competitors", query={"brand_id": resolved_bid})
    return {
        "status": status_val,
        "competitor": record,
        "confirmed": [c for c in all_comps if c.get("status", "confirmed") == "confirmed"],
        "rejected": [c for c in all_comps if c.get("status") == "rejected"],
    }


@router.get("/api/competitors")
def api_list_competitors(brand_id: str, current_user: Optional[dict] = Depends(get_current_user)):
    """List confirmed and rejected competitors for a brand."""
    resolved_bid = assert_brand_ownership(current_user, brand_id) or brand_id
    all_comps = store.find("competitors", query={"brand_id": resolved_bid})
    return {
        "brand_id": resolved_bid,
        "confirmed": [c for c in all_comps if c.get("status", "confirmed") == "confirmed"],
        "rejected": [c for c in all_comps if c.get("status") == "rejected"],
        "all": all_comps,
    }


class ServeRefreshRequest(BaseModel):
    brand_id: str
    brand_name: str = ""
    domain: str = "other"
    hashtags: list[str] = []


@router.post("/api/trends/serve-refresh", dependencies=[Depends(get_current_user), Depends(guard_input_dependency)])
def api_serve_then_refresh(payload: ServeRefreshRequest, current_user: Optional[dict] = Depends(get_current_user)):
    """Serve cached domain/brand pool immediately, then refresh in background without blocking."""
    resolved_bid = assert_brand_ownership(current_user, payload.brand_id) or payload.brand_id
    res = serve_then_refresh(
        brand_id=resolved_bid,
        brand_name=payload.brand_name or resolved_bid,
        domain=payload.domain,
        hashtags=payload.hashtags,
        fetch_fn=_fetch_apify_fn,
        store_instance=store,
        run_async=True,
    )
    trends = get_trends_for_target(domain_or_brand=resolved_bid, window="7d", store_instance=store)
    res["trends"] = trends
    return res


@router.get("/api/trends/refresh-status/{brand_id}")
def api_refresh_status(brand_id: str, current_user: Optional[dict] = Depends(get_current_user)):
    resolved_bid = assert_brand_ownership(current_user, brand_id) or brand_id
    return get_refresh_status(resolved_bid)


@router.get("/api/trends/{domain_or_brand}")
def api_get_windowed_trends(domain_or_brand: str, window: str = "7d"):
    """Return windowed (24h/3d/7d/30d) topic trends with independent sentiment and confidence."""
    return get_trends_for_target(domain_or_brand=domain_or_brand, window=window, store_instance=store)


@router.get("/api/models/cards")
def api_model_cards():
    """Return version, training data size, gold-set metrics, last trained, and limitations."""
    cards = classifier_registry.get_model_cards()
    cards["supported_domains"] = list(load_domains().keys())
    return cards


@router.get("/api/models/review-queue")
def api_get_review_queue(status: str = "pending"):
    items = get_review_queue(status=status)
    return {"items": items, "count": len(items)}


class ReviewResolveRequest(BaseModel):
    verified_label: str
    annotator_id: str = "human_reviewer"


@router.post("/api/models/review-queue/{item_id}")
def api_resolve_review_item(item_id: str, payload: ReviewResolveRequest):
    try:
        resolved = resolve_review_item(
            item_id=item_id,
            verified_label=payload.verified_label,
            annotator_id=payload.annotator_id,
        )
    except LabelRejected as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not resolved:
        raise HTTPException(status_code=404, detail="Review item not found")
    return {"status": resolved.get("status", "verified"), "item": resolved}


@router.get("/api/models/drift")
def api_model_drift():
    return compute_daily_drift(log_mlflow=False)


@router.post("/api/models/predict", dependencies=[Depends(guard_input_dependency)])
def api_model_predict(payload: ModelPredictRequest):
    """Classify a single text item with confidence threshold and LLM fallback tagging."""
    task = payload.task.strip().lower()
    try:
        if task == "sentiment":
            return classifier_registry.predict_sentiment(payload.text, domain=payload.domain)
        if task == "category":
            return classifier_registry.predict_category(payload.text, domain=payload.domain)
        if task == "format":
            return classifier_registry.predict_format(payload.text, media_type=payload.media_type, domain=payload.domain)
        if task == "hook":
            return classifier_registry.predict_hook(payload.text, domain=payload.domain)
    except DomainRequiredError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "DOMAIN_REQUIRED", "message": str(exc)},
        ) from exc
    raise HTTPException(status_code=400, detail="task must be sentiment, category, format, or hook")


@router.get("/api/hooks/performance")
def api_hook_performance(domain: Optional[str] = None):
    """Within-account percentile-normalized engagement per hook type (association only, n>=30)."""
    posts = store.find("processed_posts", limit=0)
    return analyze_hook_performance(
        posts=posts,
        predict_fn=classifier_registry.predict_hook,
        domain=domain,
        min_n=30,
    )


# ---------------------------------------------------------------------------
# Phase 3: Brand Preference Profile & Offline Replay Evaluation
# ---------------------------------------------------------------------------

@router.get("/api/preferences/{brand_id}")
def api_get_preferences(brand_id: str, current_user: Optional[dict] = Depends(get_current_user)):
    """View a brand's preference profile (tone, length, humour, hook_style, formats, topics)."""
    resolved_bid = assert_brand_ownership(current_user, brand_id) or brand_id
    return get_preferences(resolved_bid)


@router.post("/api/preferences/{brand_id}/signal", dependencies=[Depends(get_current_user), Depends(guard_input_dependency)])
def api_record_preference_signal(
    brand_id: str,
    payload: PreferenceSignalRequest,
    current_user: Optional[dict] = Depends(get_current_user),
):
    """Record an implicit/explicit signal; promotes only after repeated signals or user confirmation."""
    resolved_bid = assert_brand_ownership(current_user, brand_id) or brand_id
    return record_preference_signal(
        brand_id=resolved_bid,
        signal_type=payload.signal_type,
        updates=payload.updates,
        confirm=payload.confirm,
    )


@router.put("/api/preferences/{brand_id}", dependencies=[Depends(get_current_user), Depends(guard_input_dependency)])
def api_edit_preferences(
    brand_id: str,
    payload: PreferenceEditRequest,
    current_user: Optional[dict] = Depends(get_current_user),
):
    """User-confirmed edit of brand preference profile."""
    resolved_bid = assert_brand_ownership(current_user, brand_id) or brand_id
    return update_preferences(
        brand_id=resolved_bid,
        preferences_patch=payload.preferences,
        confirm=payload.confirm,
    )


@router.post("/api/preferences/{brand_id}/reset")
def api_reset_preferences(brand_id: str, current_user: Optional[dict] = Depends(get_current_user)):
    """Reset a brand's preference profile back to clean defaults."""
    resolved_bid = assert_brand_ownership(current_user, brand_id) or brand_id
    return reset_preferences(resolved_bid)


@router.get("/api/system/status")
def api_system_status():
    """Return storage backend, model versions, key presence (bool only), data counts per domain, and last collection time."""
    cards = classifier_registry.get_model_cards()
    model_versions = {
        name: {
            "version": (info.get("version") or cards.get("version")) if isinstance(info, dict) else None,
            "loaded": info.get("status") != "not_trained" if isinstance(info, dict) else False,
        }
        for name, info in cards.get("models", {}).items()
    }
    model_versions["guard"] = {
        "version": "1.0.0",
        "loaded": bool(guard_model._load()),
    }
    keys_present = {
        "GROQ_API_KEY": bool(os.environ.get("GROQ_API_KEY", "").strip()),
        "APIFY_API_TOKEN": bool(os.environ.get("APIFY_API_TOKEN", "").strip()),
        "FAL_API_KEY": bool(os.environ.get("FAL_API_KEY", "").strip()),
        "REPLICATE_API_TOKEN": bool(os.environ.get("REPLICATE_API_TOKEN", "").strip()),
        "MONGODB_URI": bool(os.environ.get("MONGODB_URI", "").strip()),
    }
    domains_cfg = list(load_domains().keys())
    raw_posts = store.find("raw_posts", limit=0)
    processed_posts = store.find("processed_posts", limit=0)
    comments = store.find("comments", limit=0)
    snapshots = store.find("snapshots", limit=0)

    counts_per_domain: dict[str, dict[str, int]] = {
        d: {"raw_posts": 0, "processed_posts": 0, "comments": 0, "snapshots": 0}
        for d in domains_cfg + ["other"]
    }
    for row in raw_posts:
        d = row.get("domain") or "other"
        counts_per_domain.setdefault(d, {"raw_posts": 0, "processed_posts": 0, "comments": 0, "snapshots": 0})
        counts_per_domain[d]["raw_posts"] += 1
    for row in processed_posts:
        d = row.get("domain") or "other"
        counts_per_domain.setdefault(d, {"raw_posts": 0, "processed_posts": 0, "comments": 0, "snapshots": 0})
        counts_per_domain[d]["processed_posts"] += 1
    for row in comments:
        d = row.get("domain") or "other"
        counts_per_domain.setdefault(d, {"raw_posts": 0, "processed_posts": 0, "comments": 0, "snapshots": 0})
        counts_per_domain[d]["comments"] += 1
    for row in snapshots:
        d = row.get("domain") or "other"
        counts_per_domain.setdefault(d, {"raw_posts": 0, "processed_posts": 0, "comments": 0, "snapshots": 0})
        counts_per_domain[d]["snapshots"] += 1

    sched = get_scheduler_status()
    last_collection_time = sched.get("last_run_at")

    return {
        "storage_backend": store.backend_name,
        "auth_required": is_auth_required(),
        "model_versions": model_versions,
        "keys_present": keys_present,
        "counts_per_domain": counts_per_domain,
        "totals": {
            "raw_posts": len(raw_posts),
            "processed_posts": len(processed_posts),
            "comments": len(comments),
            "snapshots": len(snapshots),
        },
        "last_collection_time": last_collection_time,
        "scheduler": sched,
    }


@router.get("/api/evaluation/replay")
def api_offline_replay_evaluation(k: int = 5):
    """Offline replay of logged + simulated feedback reporting Approval Rate & NDCG@5 before vs after."""
    return evaluate_offline_replay(k=k)
