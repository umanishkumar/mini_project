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
