"""Central feature-flag helper for paused BrandPulse modules."""

from __future__ import annotations

import os


def paused_features_enabled() -> bool:
    """Return True only when PAUSED_FEATURES_ENABLED is explicitly enabled."""
    return os.environ.get("PAUSED_FEATURES_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}


def collect_comments_enabled() -> bool:
    """Return True only when COLLECT_COMMENTS=true (separate budget cap)."""
    return os.environ.get("COLLECT_COMMENTS", "false").strip().lower() in {"1", "true", "yes", "on"}
