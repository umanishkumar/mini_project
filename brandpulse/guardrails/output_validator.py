"""Layer 4: Strict LLM output schema, policy & leak checks, single retry, and safe fallback."""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .policy import check_policy_text
from .schemas import normalize_text

logger = logging.getLogger("brandpulse.guardrails.output")

_HASHTAG_RE = re.compile(r"^#[A-Za-z0-9_]{2,40}$")
_MARKDOWN_RE = re.compile(r"(?:```|\*\*|__|~~|^#{1,6}\s)", re.MULTILINE)
_SYSTEM_LEAK_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"BRANDPULSE CONTENT POLICY",
        r"MANDATORY HARD RULES",
        r"STRICTLY DISALLOWED",
        r"YOUR PRIMARY MISSION",
        r"PRIORITY ORDER",
        r"system_prompt",
        r"<\|im_start\|>",
        r"<\|im_end\|>",
    )
]
_UNSUPPORTED_CLAIM_RE = re.compile(
    r"\b(?:clinically\s+proven|scientifically\s+proven\s+to\s+cure|100%\s*guaranteed|"
    r"guaranteed\s+to\s+(?:work|cure|double|triple)|#\s*1\s+in\s+the\s+world|miracle\s+formula)\b",
    re.IGNORECASE,
)


class StrictLLMOutputItem(BaseModel):
    """Strict output schema enforced on every LLM-generated idea."""

    model_config = ConfigDict(extra="allow")

    title: str = Field(..., min_length=3, max_length=140)
    hook: str = Field(..., min_length=5, max_length=240)
    concept: str = Field(..., min_length=10, max_length=800)
    format: str = Field(..., min_length=2, max_length=80)
    tone: str = Field(..., min_length=2, max_length=80)
    image_prompt: str = Field(..., min_length=40, max_length=600)
    caption: str = Field(..., min_length=5, max_length=150)
    hashtags: list[str] = Field(..., min_length=3, max_length=3)
    why_it_fits: str = Field(..., min_length=5, max_length=400)
    source: str = Field(default="brand-profile")

    @field_validator("title", "hook", "concept", "format", "tone", "image_prompt", "caption", "why_it_fits")
    @classmethod
    def no_markdown_and_clean(cls, v: str) -> str:
        cleaned = normalize_text(v)
        if _MARKDOWN_RE.search(v):
            raise ValueError("Markdown formatting is not allowed in output fields.")
        return cleaned

    @field_validator("hashtags")
    @classmethod
    def validate_three_hashtags(cls, v: list[str]) -> list[str]:
        if len(v) != 3:
            raise ValueError("Exactly 3 valid hashtags are required.")
        out: list[str] = []
        for tag in v:
            t = normalize_text(tag)
            if not _HASHTAG_RE.match(t):
                raise ValueError(f"Invalid hashtag '{t}' in LLM output.")
            out.append(t)
        return out


def _has_system_leak(text: str) -> bool:
    return any(p.search(text) for p in _SYSTEM_LEAK_PATTERNS)


def validate_llm_item(raw_item: dict[str, Any]) -> tuple[bool, Optional[dict[str, Any]], Optional[str]]:
    """Validate a single LLM output item against schema, markdown, policy, claims, and leaks."""
    if not isinstance(raw_item, dict):
        return False, None, "Item is not a JSON object."

    item = dict(raw_item)
    # Allow visual_direction as alias if image_prompt is missing
    if not item.get("image_prompt") and item.get("visual_direction"):
        item["image_prompt"] = item["visual_direction"]
    if not item.get("visual_direction") and item.get("image_prompt"):
        item["visual_direction"] = item["image_prompt"]

    try:
        validated = StrictLLMOutputItem.model_validate(item)
    except Exception as exc:
        return False, None, f"Schema validation failed: {exc}"

    data = validated.model_dump()
    if not data.get("visual_direction"):
        data["visual_direction"] = data["image_prompt"]

    # Layer 2 policy rules on caption, hashtags, image_prompt, and core text fields
    fields_to_check = [
        ("caption", data["caption"]),
        ("hashtags", " ".join(data["hashtags"])),
        ("image_prompt", data["image_prompt"]),
        ("title", data["title"]),
        ("hook", data["hook"]),
        ("concept", data["concept"]),
        ("why_it_fits", data["why_it_fits"]),
    ]
    for field_name, text in fields_to_check:
        if _has_system_leak(text):
            return False, None, f"Leaked system prompt text detected in {field_name}."
        if _UNSUPPORTED_CLAIM_RE.search(text):
            return False, None, f"Unsupported claim detected in {field_name}."
        is_safe, code, msg, _ = check_policy_text(text)
        if not is_safe:
            return False, None, f"Policy violation ({code}) in {field_name}: {msg}"

    return True, data, None


def build_safe_fallback_ideas(brand_name: str, tone: str, hashtags: list[str] | None = None) -> list[dict[str, Any]]:
    """Deterministic safe fallback ideas when LLM output fails validation after retry."""
    safe_brand = normalize_text(brand_name) or "Your Brand"
    safe_tone = normalize_text(tone) or "Friendly"
    clean_tags = [t for t in (hashtags or []) if _HASHTAG_RE.match(t)]
    defaults = ["#BrandStory", "#BehindTheScenes", "#CommunityFirst"]
    while len(clean_tags) < 3:
        nxt = defaults[len(clean_tags) % len(defaults)]
        if nxt not in clean_tags:
            clean_tags.append(nxt)
        else:
            clean_tags.append(f"#BrandTip{len(clean_tags)+1}")
    three_tags = clean_tags[:3]

    return [
        {
            "id": "fallback-1",
            "title": f"Behind the Craft at {safe_brand}",
            "hook": f"Ever wondered how {safe_brand} brings each detail together?",
            "concept": (
                f"Share a 30-second behind-the-scenes walkthrough of {safe_brand}'s daily process, "
                "highlighting real people, honest quality checks, and customer care."
            ),
            "format": "Instagram Reel",
            "tone": safe_tone,
            "image_prompt": (
                f"Warm natural daylight studio scene showing {safe_brand} team members "
                "preparing products on a clean wooden table, authentic editorial photography, shallow depth of field."
            ),
            "visual_direction": (
                f"Warm natural daylight studio scene showing {safe_brand} team members "
                "preparing products on a clean wooden table, authentic editorial photography."
            ),
            "caption": f"A closer look at the craft and care behind {safe_brand}.",
            "hashtags": three_tags,
            "why_it_fits": f"Builds authentic trust with {safe_brand}'s audience using a {safe_tone} voice.",
            "source": "fallback",
        },
        {
            "id": "fallback-2",
            "title": f"{safe_brand} Community Q&A",
            "hook": "Three questions our community asks us every week.",
            "concept": (
                f"Answer three real customer questions about {safe_brand} in a clear, educational carousel "
                "without exaggerated claims."
            ),
            "format": "Carousel",
            "tone": safe_tone,
            "image_prompt": (
                f"Minimalist studio flat-lay of {safe_brand} packaging with clean typography cards, "
                "soft pastel lighting, crisp overhead product photography."
            ),
            "visual_direction": (
                f"Minimalist studio flat-lay of {safe_brand} packaging with clean typography cards, "
                "soft pastel lighting."
            ),
            "caption": f"Your top questions about {safe_brand}, answered honestly.",
            "hashtags": three_tags,
            "why_it_fits": "Educational Q&A formats drive saves and genuine community engagement.",
            "source": "fallback",
        },
    ]


def validate_or_retry_llm_ideas(
    raw_ideas: list[dict[str, Any]],
    brand_name: str,
    tone: str,
    hashtags: list[str] | None = None,
    retry_fn: Optional[Callable[[str], list[dict[str, Any]]]] = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate LLM ideas; on total failure retry once with corrective instruction, then fallback."""
    errors: list[str] = []
    valid: list[dict[str, Any]] = []

    for idx, item in enumerate(raw_ideas or []):
        ok, cleaned, err = validate_llm_item(item)
        if ok and cleaned is not None:
            valid.append(cleaned)
        else:
            errors.append(f"Item {idx + 1}: {err}")

    if valid:
        return valid, errors

    if retry_fn is not None:
        corrective_instruction = (
            "CORRECTION REQUIRED: Your previous output failed validation ("
            + "; ".join(errors[:3])
            + "). Return ONLY a JSON array where every item has: caption <= 150 chars, "
            "exactly 3 valid hashtags matching ^#[A-Za-z0-9_]{2,40}$, image_prompt 40-600 chars, "
            "NO markdown formatting, NO medical/guaranteed claims, and NO policy violations."
        )
        try:
            retried = retry_fn(corrective_instruction)
            for idx, item in enumerate(retried or []):
                ok, cleaned, err = validate_llm_item(item)
                if ok and cleaned is not None:
                    valid.append(cleaned)
                else:
                    errors.append(f"Retry item {idx + 1}: {err}")
            if valid:
                return valid, errors
        except Exception as exc:
            logger.warning("LLM output retry failed: %s", exc)
            errors.append(f"Retry error: {exc}")

    logger.warning("Using safe fallback ideas after output validation failure: %s", errors[:3])
    return build_safe_fallback_ideas(brand_name, tone, hashtags), errors
