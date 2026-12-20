"""Brand Preference Profile: tone, length, humour, hook_style, formats, topics with lifecycle statuses."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

PREF_DIMENSIONS: tuple[str, ...] = ("tone", "length", "humour", "hook_style", "formats", "topics")
VALID_STATUSES: tuple[str, ...] = ("temporary", "repeated", "confirmed", "inferred")
VALID_SIGNALS: tuple[str, ...] = (
    "approve",
    "reject",
    "edit",
    "save",
    "repeated_topic_selection",
    "authorised_performance",
)
PROMOTE_THRESHOLD = 3

PREFERENCES_FILE = (
    Path(os.environ["BRANDPULSE_DATA_DIR"]) / "preferences.json"
    if os.environ.get("BRANDPULSE_DATA_DIR")
    else Path(__file__).parent / "data" / "preferences.json"
)


def _resolve_pref_file(pref_file: Optional[Path]) -> Path:
    if pref_file is not None and pref_file != PREFERENCES_FILE:
        return pref_file
    if os.environ.get("BRANDPULSE_DATA_DIR"):
        return Path(os.environ["BRANDPULSE_DATA_DIR"]) / "preferences.json"
    return PREFERENCES_FILE
_LOCK = threading.Lock()


DOMAIN_PREFERENCE_DEFAULTS: dict[str, dict[str, Any]] = {
    "tech_gadgets": {
        "tone": "informative",
        "length": "45s",
        "humour": "light",
        "hook_style": "question",
        "formats": ["comparison", "unboxing", "demonstration"],
    },
    "beauty_skincare": {
        "tone": "warm",
        "length": "30s",
        "humour": "subtle",
        "hook_style": "how_to",
        "formats": ["tutorial", "demonstration", "talking_head_review"],
    },
    "fashion_apparel": {
        "tone": "aspirational",
        "length": "30s",
        "humour": "playful",
        "hook_style": "challenge_pov",
        "formats": ["vlog_storytelling", "comparison", "unboxing"],
    },
    "food_beverage": {
        "tone": "energetic",
        "length": "30s",
        "humour": "light",
        "hook_style": "curiosity_teaser",
        "formats": ["tutorial", "reaction", "demonstration"],
    },
    "fitness_wellness": {
        "tone": "motivating",
        "length": "45s",
        "humour": "minimal",
        "hook_style": "bold_claim",
        "formats": ["tutorial", "talking_head_review", "vlog_storytelling"],
    },
}


def _lookup_brand_domain(brand_id: str) -> Optional[str]:
    try:
        from domains import resolve_domain_key
        from storage.store import store

        prof = store.find_one("brand_profiles", {"brand_id": brand_id})
        if prof and (prof.get("industry") or prof.get("domain")):
            dom = resolve_domain_key(prof.get("industry") or prof.get("domain"))
            if dom != "other":
                return dom
    except Exception:
        pass
    return None


def default_preference_profile(brand_id: str, domain: Optional[str] = None) -> dict[str, Any]:
    dom_key = domain or _lookup_brand_domain(brand_id)
    defaults = DOMAIN_PREFERENCE_DEFAULTS.get(dom_key or "", {})
    prefs: dict[str, Any] = {}
    for dim in PREF_DIMENSIONS:
        has_default = dim in defaults
        val = list(defaults[dim]) if (has_default and isinstance(defaults[dim], list)) else (defaults.get(dim) if has_default else ([] if dim in ("formats", "topics") else ""))
        prefs[dim] = {
            "value": val,
            "status": "temporary",
            "source": "domain_default" if has_default else "empty",
            "signal_count": 0,
            "last_signal": None,
            "counts": {},
        }
    return {
        "brand_id": brand_id,
        "domain": dom_key,
        "preferences": prefs,
        "signal_log": [],
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def _load_all(pref_file: Path = PREFERENCES_FILE) -> dict[str, dict[str, Any]]:
    path = _resolve_pref_file(pref_file)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def _save_all(data: dict[str, dict[str, Any]], pref_file: Path = PREFERENCES_FILE) -> None:
    path = _resolve_pref_file(pref_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def get_preferences(brand_id: str, pref_file: Path = PREFERENCES_FILE, domain: Optional[str] = None) -> dict[str, Any]:
    with _LOCK:
        all_prefs = _load_all(pref_file)
        if brand_id not in all_prefs:
            return default_preference_profile(brand_id, domain=domain)
        return all_prefs[brand_id]


def record_preference_signal(
    brand_id: str,
    signal_type: str,
    updates: dict[str, Any],
    confirm: bool = False,
    pref_file: Path = PREFERENCES_FILE,
) -> dict[str, Any]:
    """Record a preference signal; never promote to permanent from a single request."""
    sig = signal_type.strip().lower()
    if sig not in VALID_SIGNALS:
        sig = "approve"

    with _LOCK:
        all_prefs = _load_all(pref_file)
        profile = all_prefs.get(brand_id) or default_preference_profile(brand_id)
        prefs = profile["preferences"]

        for dim, raw_val in (updates or {}).items():
            if dim not in PREF_DIMENSIONS or raw_val is None:
                continue
            slot = prefs[dim]
            counts: dict[str, int] = dict(slot.get("counts") or {})

            vals = raw_val if isinstance(raw_val, list) else [raw_val]
            clean_vals = [str(v).strip() for v in vals if str(v).strip()]
            if not clean_vals:
                continue

            if sig == "reject":
                for v in clean_vals:
                    counts[v] = max(0, counts.get(v, 0) - 1)
                    if isinstance(slot["value"], list) and v in slot["value"]:
                        slot["value"] = [x for x in slot["value"] if x != v]
                    elif slot["value"] == v:
                        slot["value"] = ""
                slot["counts"] = counts
                slot["last_signal"] = sig
                continue

            for v in clean_vals:
                counts[v] = counts.get(v, 0) + 1
            slot["counts"] = counts
            slot["signal_count"] = int(slot.get("signal_count", 0)) + 1
            slot["last_signal"] = sig
            slot["source"] = "user_signal"

            if dim in ("formats", "topics"):
                ranked = [k for k, cnt in sorted(counts.items(), key=lambda kv: kv[1], reverse=True) if cnt > 0]
                slot["value"] = ranked[:5]
            else:
                slot["value"] = clean_vals[-1]

            # Status lifecycle: never permanent on 1 request unless explicit user confirmation
            if confirm or sig == "edit":
                slot["status"] = "confirmed"
            elif sig == "authorised_performance" and slot.get("status") != "confirmed":
                slot["status"] = "inferred"
            else:
                top_count = max(counts.values()) if counts else 0
                if slot.get("status") == "confirmed":
                    pass
                elif top_count >= PROMOTE_THRESHOLD:
                    slot["status"] = "repeated"
                else:
                    slot["status"] = "temporary"

        profile["signal_log"] = (profile.get("signal_log") or [])[-29:] + [
            {
                "signal": sig,
                "updates": updates,
                "confirm": confirm,
                "at": datetime.now(timezone.utc).isoformat(),
            }
        ]
        profile["updated_at"] = datetime.now(timezone.utc).isoformat()
        all_prefs[brand_id] = profile
        _save_all(all_prefs, pref_file)
        return profile


def update_preferences(
    brand_id: str,
    preferences_patch: dict[str, Any],
    confirm: bool = True,
    pref_file: Path = PREFERENCES_FILE,
) -> dict[str, Any]:
    """Explicit user edit/confirm of preference dimensions."""
    return record_preference_signal(
        brand_id=brand_id,
        signal_type="edit",
        updates=preferences_patch,
        confirm=confirm,
        pref_file=pref_file,
    )


def reset_preferences(brand_id: str, pref_file: Path = PREFERENCES_FILE) -> dict[str, Any]:
    """Reset a brand's preference profile back to clean defaults."""
    with _LOCK:
        all_prefs = _load_all(pref_file)
        fresh = default_preference_profile(brand_id)
        all_prefs[brand_id] = fresh
        _save_all(all_prefs, pref_file)
        return fresh
