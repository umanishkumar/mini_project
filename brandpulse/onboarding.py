"""Brand Onboarding: Free-text description -> structured Brand DNA extraction (9 categories)."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Optional

from guardrails.policy import to_system_prompt_rules
from guardrails.schemas import ALLOWED_TONES, normalize_text

logger = logging.getLogger("brandpulse.onboarding")

ONBOARDING_INDUSTRIES: tuple[str, ...] = (
    "Beauty & Skincare",
    "Tech & Gadgets",
    "Fashion & Apparel",
    "Food & Beverage",
    "Fitness & Wellness",
    "Education",
    "Home & Lifestyle",
    "Finance & Retail",
    "Other",
)

_INDUSTRY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Beauty & Skincare": (
        "skincare", "serum", "sunscreen", "cosmetic", "makeup", "lip", "hair",
        "shampoo", "moisturizer", "cleanser", "beauty", "spf", "ayurvedic skin",
    ),
    "Tech & Gadgets": (
        "smartphone", "laptop", "earbuds", "smartwatch", "camera", "saas", "software",
        "app", "ai ", "gadget", "electronics", "headphone", "charger", "tech", "phone",
    ),
    "Fashion & Apparel": (
        "clothing", "apparel", "kurta", "denim", "linen", "shirt", "dress", "sneaker",
        "footwear", "handbag", "jewel", "fashion", "streetwear", "saree", "wardrobe",
    ),
    "Food & Beverage": (
        "coffee", "tea", "snack", "bakery", "sourdough", "chocolate", "protein bar",
        "beverage", "drink", "restaurant", "cafe", "food", "spice", "granola", "juice",
    ),
    "Fitness & Wellness": (
        "fitness", "yoga", "gym", "workout", "supplement", "protein", "meditation",
        "wellness", "sleep", "athletic", "pilates", "running", "recovery",
    ),
    "Education": (
        "course", "cohort", "edtech", "tutoring", "learning", "students", "exam",
        "bootcamp", "academy", "school", "upskill", "workshop", "curriculum",
    ),
    "Home & Lifestyle": (
        "furniture", "decor", "candle", "ceramic", "bedding", "kitchenware", "bamboo",
        "home", "living", "planter", "organizer", "aroma", "linen towel",
    ),
    "Finance & Retail": (
        "fintech", "upi", "investment", "mutual fund", "insurance", "credit", "bank",
        "ecommerce", "marketplace", "d2c store", "payment", "budgeting", "wealth",
    ),
}


def _infer_industry_fallback(text: str) -> str:
    low = f" {text.lower()} "
    best_cat = "Other"
    best_hits = 0
    for cat, kws in _INDUSTRY_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in low)
        if hits > best_hits:
            best_hits = hits
            best_cat = cat
    return best_cat


def _infer_tone_fallback(text: str) -> str:
    low = text.lower()
    if any(w in low for w in ("luxury", "premium", "bespoke", "atelier", "crafted")):
        return "Luxury, Professional"
    if any(w in low for w in ("gen-z", "gen z", "college", "creators", "bold", "edgy")):
        return "Bold, Gen-Z"
    if any(w in low for w in ("minimal", "clean", "simple")):
        return "Minimal, Friendly"
    if any(w in low for w in ("playful", "fun", "colorful")):
        return "Playful, Friendly"
    return "Friendly, Professional"


def _heuristic_extract_brand_dna(
    brand_name: str,
    description: str,
) -> dict[str, Any]:
    """Deterministic fallback extractor when Groq API is unavailable."""
    cleaned = normalize_text(description)
    industry = _infer_industry_fallback(cleaned)
    tone = _infer_tone_fallback(cleaned)

    words = [w.strip(".,;:!?()[]") for w in cleaned.split() if len(w) > 3]
    products = []
    for kw in _INDUSTRY_KEYWORDS.get(industry, ()):
        if kw.strip() in cleaned.lower() and kw.strip() not in products:
            products.append(kw.strip().title())
        if len(products) >= 3:
            break
    if not products and words:
        products = [" ".join(words[:2]).title()]

    base_tag = re.sub(r"[^A-Za-z0-9]", "", brand_name or "Brand")[:20] or "Brand"
    ind_tag = re.sub(r"[^A-Za-z0-9]", "", industry.split("&")[0])[:20] or "Niche"

    return {
        "brand_name": normalize_text(brand_name) or "Your Brand",
        "industry": industry,
        "subcategory": f"{industry} Direct-to-Consumer",
        "products": products,
        "audience": "Digital-first consumers and creators seeking trustworthy quality.",
        "market": "India / Global Online",
        "niche": f"{industry} focused on {products[0] if products else 'quality'}",
        "tone": tone,
        "goals": ["Build brand awareness", "Drive community engagement"],
        "hashtags": [f"#{base_tag}", f"#{ind_tag}"],
        "competitors": [],
        "extraction_source": "heuristic_fallback",
        "confidence": 0.65,
    }


def _normalize_dna_payload(raw: dict[str, Any], brand_name: str, description: str) -> dict[str, Any]:
    fallback = _heuristic_extract_brand_dna(brand_name, description)

    ind_raw = normalize_text(raw.get("industry") or "")
    ind_map = {c.lower(): c for c in ONBOARDING_INDUSTRIES}
    industry = ind_map.get(ind_raw.lower(), fallback["industry"])

    tone_raw = raw.get("tone") or fallback["tone"]
    if isinstance(tone_raw, list):
        tone_parts = [normalize_text(x) for x in tone_raw if normalize_text(x)]
    else:
        tone_parts = [normalize_text(x) for x in str(tone_raw).split(",") if normalize_text(x)]
    tone_map = {t.lower(): t for t in ALLOWED_TONES}
    valid_tones = []
    for t in tone_parts:
        canon = tone_map.get(t.lower())
        if canon and canon not in valid_tones:
            valid_tones.append(canon)
    tone = ", ".join(valid_tones[:3]) if valid_tones else fallback["tone"]

    def _str_list(val: Any, default: list[str], max_items: int = 6) -> list[str]:
        if isinstance(val, list):
            items = [normalize_text(x) for x in val if normalize_text(x)]
        elif isinstance(val, str) and val.strip():
            items = [normalize_text(x) for x in val.split(",") if normalize_text(x)]
        else:
            items = default
        return items[:max_items] if items else default

    hashtags = []
    for tag in _str_list(raw.get("hashtags"), fallback["hashtags"], max_items=6):
        t = tag if tag.startswith("#") else f"#{tag}"
        t = "#" + re.sub(r"[^A-Za-z0-9_]", "", t.lstrip("#"))[:38]
        if len(t) >= 3 and t not in hashtags:
            hashtags.append(t)

    return {
        "brand_name": normalize_text(raw.get("brand_name") or brand_name) or fallback["brand_name"],
        "industry": industry,
        "subcategory": normalize_text(raw.get("subcategory")) or fallback["subcategory"],
        "products": _str_list(raw.get("products"), fallback["products"], max_items=5),
        "audience": normalize_text(raw.get("audience")) or fallback["audience"],
        "market": normalize_text(raw.get("market")) or fallback["market"],
        "niche": normalize_text(raw.get("niche")) or fallback["niche"],
        "tone": tone,
        "goals": _str_list(raw.get("goals"), fallback["goals"], max_items=4),
        "hashtags": hashtags or fallback["hashtags"],
        "competitors": _str_list(raw.get("competitors"), [], max_items=6),
        "extraction_source": str(raw.get("extraction_source") or "groq"),
        "confidence": float(raw.get("confidence") or 0.85),
    }


def extract_brand_dna(
    brand_name: str,
    description: str,
    llm_fn: Optional[Callable[[str, str], str]] = None,
) -> dict[str, Any]:
    """Extract structured Brand DNA from free-text description using LLM with safe fallback."""
    cleaned_desc = normalize_text(description)
    cleaned_name = normalize_text(brand_name)

    if llm_fn is None:
        return _heuristic_extract_brand_dna(cleaned_name, cleaned_desc)

    system_prompt = (
        f"{to_system_prompt_rules()}\n\n"
        "You extract structured Brand DNA JSON from a user's free-text brand description.\n"
        f"industry MUST be one of: {', '.join(ONBOARDING_INDUSTRIES)}.\n"
        f"tone MUST be 1 to 3 items from: {', '.join(ALLOWED_TONES)}.\n"
        "Return ONLY valid JSON with keys: brand_name, industry, subcategory, products (array), "
        "audience, market, niche, tone, goals (array), hashtags (array), competitors (array)."
    )
    user_prompt = (
        f"Brand name: {cleaned_name}\n"
        f"Free-text description: {cleaned_desc}\n"
        "Extract the structured Brand DNA JSON."
    )
    try:
        raw_text = llm_fn(system_prompt, user_prompt)
        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            return _heuristic_extract_brand_dna(cleaned_name, cleaned_desc)
        parsed["extraction_source"] = "groq"
        parsed["confidence"] = 0.88
        return _normalize_dna_payload(parsed, cleaned_name, cleaned_desc)
    except Exception as exc:
        logger.warning("Onboarding LLM extraction failed (%s); using heuristic fallback.", exc)
        return _heuristic_extract_brand_dna(cleaned_name, cleaned_desc)
