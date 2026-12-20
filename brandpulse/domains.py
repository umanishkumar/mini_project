"""Loader and helpers for the 5 supported BrandPulse domains (brandpulse/config/domains.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml

DOMAINS_YAML_PATH = Path(__file__).parent / "config" / "domains.yaml"

_INDUSTRY_TO_DOMAIN: dict[str, str] = {
    "tech & gadgets": "tech_gadgets",
    "tech_gadgets": "tech_gadgets",
    "beauty & skincare": "beauty_skincare",
    "beauty_skincare": "beauty_skincare",
    "fashion & apparel": "fashion_apparel",
    "fashion_apparel": "fashion_apparel",
    "food & beverage": "food_beverage",
    "food_beverage": "food_beverage",
    "fitness & wellness": "fitness_wellness",
    "fitness_wellness": "fitness_wellness",
}


def load_domains(yaml_path: Path = DOMAINS_YAML_PATH) -> dict[str, dict[str, Any]]:
    """Load the 5 domains from brandpulse/config/domains.yaml."""
    if not yaml_path.exists():
        return {}
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    return dict(data.get("domains") or {})


def resolve_domain_key(industry_or_domain: Optional[str]) -> str:
    """Map an industry display name or domain key to one of the 5 domain keys, or 'other'."""
    if not industry_or_domain:
        return "other"
    low = str(industry_or_domain).strip().lower()
    return _INDUSTRY_TO_DOMAIN.get(low, "other")


def is_trained_domain(domain_key: str) -> bool:
    domains = load_domains()
    return domain_key in domains and bool(domains[domain_key].get("trained_models_available", True))


_TEXT_DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "tech_gadgets": ("phone", "laptop", "camera", "battery", "gadget", "software", "app", "usb", "tech", "earbuds", "iphone", "pixel"),
    "beauty_skincare": ("skin", "serum", "retinol", "lipstick", "makeup", "foundation", "cleanser", "moisturizer", "spf", "glow", "hair"),
    "fashion_apparel": ("outfit", "dress", "shirt", "jeans", "sneakers", "saree", "fashion", "fabric", "wear", "wardrobe", "style"),
    "food_beverage": ("coffee", "tea", "recipe", "taste", "snack", "protein bar", "drink", "bake", "sourdough", "kitchen", "flavor"),
    "fitness_wellness": ("workout", "gym", "yoga", "cardio", "protein", "sleep", "wellness", "meditation", "running", "fitness"),
}


def infer_domain_from_text(text: str) -> Optional[str]:
    """Infer one of the 5 trained domain keys from text keywords, or return None."""
    low = (text or "").strip().lower()
    if not low:
        return None
    best_domain: Optional[str] = None
    best_hits = 0
    for dom, kws in _TEXT_DOMAIN_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in low)
        if hits > best_hits:
            best_hits = hits
            best_domain = dom
    return best_domain


def prune_low_volume_seeds(
    seed_counts_30d: dict[str, int],
    min_posts: int = 30,
) -> dict[str, Any]:
    """Keep only seed hashtags returning >= min_posts in the last 30 days."""
    kept = [tag for tag, cnt in seed_counts_30d.items() if int(cnt) >= min_posts]
    dropped = {tag: int(cnt) for tag, cnt in seed_counts_30d.items() if int(cnt) < min_posts}
    return {
        "kept_seeds": kept,
        "dropped_seeds": dropped,
        "min_posts_threshold": min_posts,
    }
