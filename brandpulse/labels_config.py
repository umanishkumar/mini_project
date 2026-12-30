"""Config-driven label loader reading brandpulse/config/labels.yaml."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

LABELS_YAML_PATH = Path(__file__).resolve().parent / "config" / "labels.yaml"

_FALLBACK_CONFIG: dict[str, Any] = {
    "version": "2.0.0",
    "enable_proposed_splits": True,
    "tasks": {
        "sentiment": {
            "source_type": "comments",
            "base_classes": ["positive", "negative", "neutral"],
            "split_classes": [],
        },
        "category": {
            "source_type": "captions",
            "base_classes": ["educational", "promotional", "entertainment", "opinion_review", "personal_story"],
            "split_classes": [],
        },
        "format": {
            "source_type": "captions",
            "base_classes": [
                "unboxing", "tutorial", "comparison", "demonstration",
                "talking_head_review", "reaction", "vlog_storytelling", "other",
            ],
            "split_classes": ["showcase_promo"],
        },
        "hook": {
            "source_type": "hook_first_line",
            "base_classes": [
                "question", "bold_claim", "story", "how_to",
                "list_number", "curiosity_teaser", "challenge_pov", "other",
            ],
            "split_classes": ["cta_promo"],
        },
    },
}


@lru_cache(maxsize=4)
def _read_yaml_cached(path_str: str, mtime_ns: int) -> dict[str, Any]:
    path = Path(path_str)
    if not path.exists():
        return _FALLBACK_CONFIG
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("tasks"), dict):
            return data
    except Exception:
        pass
    return _FALLBACK_CONFIG


def load_labels_config(path: Path | None = None) -> dict[str, Any]:
    target = path or LABELS_YAML_PATH
    mtime_ns = target.stat().st_mtime_ns if target.exists() else 0
    return _read_yaml_cached(str(target), mtime_ns)


def splits_enabled(config: dict[str, Any] | None = None) -> bool:
    env_val = os.environ.get("LABELS_ENABLE_SPLITS", "").strip().lower()
    if env_val in {"1", "true", "yes", "on"}:
        return True
    if env_val in {"0", "false", "no", "off"}:
        return False
    cfg = config or load_labels_config()
    return bool(cfg.get("enable_proposed_splits", True))


def get_task_classes(task: str, include_splits: bool | None = None) -> tuple[str, ...]:
    """Return ordered class tuple for a task from labels.yaml."""
    cfg = load_labels_config()
    t_key = (task or "").strip().lower()
    t_cfg = (cfg.get("tasks") or {}).get(t_key) or {}
    base = [str(c).strip().lower() for c in (t_cfg.get("base_classes") or []) if str(c).strip()]
    use_splits = splits_enabled(cfg) if include_splits is None else bool(include_splits)
    if use_splits:
        for s in t_cfg.get("split_classes") or []:
            cs = str(s).strip().lower()
            if cs and cs not in base:
                base.append(cs)
    return tuple(base)


def get_all_task_classes(include_splits: bool | None = None) -> dict[str, tuple[str, ...]]:
    cfg = load_labels_config()
    return {
        t_key: get_task_classes(t_key, include_splits=include_splits)
        for t_key in (cfg.get("tasks") or {}).keys()
    }


def get_labels_version() -> str:
    return str(load_labels_config().get("version") or "2.0.0")
