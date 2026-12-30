"""Layer 1: Pydantic v2 schemas with Unicode NFKC, HTML stripping, and whitespace normalisation."""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Annotated, Any, Optional

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

ALLOWED_TONES: tuple[str, ...] = (
    "Bold",
    "Playful",
    "Professional",
    "Gen-Z",
    "Inclusive",
    "Luxury",
    "Minimal",
    "Friendly",
)

_TONE_SYNONYM_MAP: dict[str, str] = {
    "warm": "Friendly",
    "approachable": "Friendly",
    "helpful": "Friendly",
    "conversational": "Friendly",
    "relatable": "Friendly",
    "authentic": "Friendly",
    "kind": "Friendly",
    "caring": "Friendly",
    "welcoming": "Friendly",
    "educational": "Professional",
    "informative": "Professional",
    "expert": "Professional",
    "authoritative": "Professional",
    "trustworthy": "Professional",
    "credible": "Professional",
    "insightful": "Professional",
    "corporate": "Professional",
    "serious": "Professional",
    "analytical": "Professional",
    "refined": "Luxury",
    "upscale": "Luxury",
    "premium": "Luxury",
    "elegant": "Luxury",
    "sophisticated": "Luxury",
    "exclusive": "Luxury",
    "high-end": "Luxury",
    "minimalist": "Minimal",
    "clean": "Minimal",
    "simple": "Minimal",
    "understated": "Minimal",
    "sleek": "Minimal",
    "modern": "Minimal",
    "calm": "Minimal",
    "fun": "Playful",
    "witty": "Playful",
    "humorous": "Playful",
    "cheeky": "Playful",
    "quirky": "Playful",
    "energetic": "Playful",
    "upbeat": "Playful",
    "creative": "Playful",
    "vibrant": "Playful",
    "edgy": "Bold",
    "confident": "Bold",
    "daring": "Bold",
    "fearless": "Bold",
    "empowering": "Bold",
    "assertive": "Bold",
    "ambitious": "Bold",
    "direct": "Bold",
    "gen z": "Gen-Z",
    "genz": "Gen-Z",
    "youthful": "Gen-Z",
    "trendy": "Gen-Z",
    "memey": "Gen-Z",
    "diverse": "Inclusive",
    "accessible": "Inclusive",
    "community": "Inclusive",
    "empathetic": "Inclusive",
    "supportive": "Inclusive",
    "human": "Inclusive",
}


def map_to_allowed_tones(value: Any, max_tones: int = 3, default: str = "Friendly") -> list[str]:
    """Map free-form tone text/list (e.g. 'Warm & Educational') to canonical ALLOWED_TONES."""
    if isinstance(value, (list, tuple)):
        raw_parts = [normalize_text(x) for x in value if normalize_text(x)]
    elif isinstance(value, str):
        raw_parts = [normalize_text(x) for x in re.split(r"[,&/;+|]|\band\b", value, flags=re.IGNORECASE) if normalize_text(x)]
    else:
        raw_parts = []

    canonical_map = {t.lower(): t for t in ALLOWED_TONES}
    matched: list[str] = []

    for part in raw_parts:
        low = part.lower()
        canon = canonical_map.get(low) or _TONE_SYNONYM_MAP.get(low)
        if not canon:
            # Substring match fallback against synonyms and canonical tones
            for kw, target in {**canonical_map, **_TONE_SYNONYM_MAP}.items():
                if kw in low:
                    canon = target
                    break
        if canon and canon not in matched:
            matched.append(canon)
        if len(matched) >= max_tones:
            break

    if not matched:
        fallback_canon = canonical_map.get(default.lower(), "Friendly")
        return [fallback_canon]
    return matched

ALLOWED_INDUSTRIES: tuple[str, ...] = (
    "Beauty & Skincare",
    "Fashion & Apparel",
    "Food & Beverage",
    "Fitness & Wellness",
    "Tech & Gadgets",
    "Home & Lifestyle",
    "Travel & Hospitality",
    "Education",
    "Healthcare & Pharma",
    "Finance & Fintech",
    "Finance & Retail",
    "Sustainability & Eco",
    "Entertainment & Media",
    "Retail & E-commerce",
    "Other",
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_BRAND_NAME_RE = re.compile(r"^[A-Za-z0-9 &.\-']{2,60}$")
_HASHTAG_RE = re.compile(r"^#[A-Za-z0-9_]{2,40}$")


def normalize_text(value: Any) -> str:
    """Normalize text: Unicode NFKC, strip control/zero-width chars, strip HTML, collapse whitespace."""
    if value is None:
        return ""
    text = str(value)
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _CONTROL_CHAR_RE.sub("", text)
    text = html.unescape(text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def _normalize_str_input(v: Any) -> Any:
    if isinstance(v, str):
        return normalize_text(v)
    return v


CleanStr = Annotated[str, BeforeValidator(_normalize_str_input)]


def _normalize_tone_input(v: Any) -> str:
    """Accept a comma-separated string or list of tones, validate allowlist & max 3."""
    if isinstance(v, str):
        parts = [normalize_text(p) for p in v.split(",") if normalize_text(p)]
    elif isinstance(v, (list, tuple)):
        parts = [normalize_text(p) for p in v if normalize_text(p)]
    else:
        raise ValueError("Tone must be a string or list of up to 3 allowed tones.")

    if not parts:
        raise ValueError(f"Select 1 to 3 tones from: {', '.join(ALLOWED_TONES)}.")
    if len(parts) > 3:
        raise ValueError("Select at most 3 tones.")

    canonical_map = {t.lower(): t for t in ALLOWED_TONES}
    normalized: list[str] = []
    for p in parts:
        canon = canonical_map.get(p.lower())
        if not canon:
            raise ValueError(
                f"Invalid tone '{p}'. Allowed tones: {', '.join(ALLOWED_TONES)}."
            )
        if canon not in normalized:
            normalized.append(canon)
    return ", ".join(normalized)


class BrandConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    brand_id: Optional[CleanStr] = Field(default=None, max_length=80)
    name: CleanStr = Field(..., min_length=2, max_length=60)
    tone: Annotated[str, BeforeValidator(_normalize_tone_input)]
    industry: CleanStr = Field(default="Other")
    audience: CleanStr = Field(..., min_length=5, max_length=200)
    description: CleanStr = Field(..., min_length=20, max_length=800)
    hashtags: list[CleanStr] = Field(default_factory=list, max_length=10)
    competitors: list[CleanStr] = Field(default_factory=list, max_length=8)

    @field_validator("name")
    @classmethod
    def validate_name_chars(cls, v: str) -> str:
        if not _BRAND_NAME_RE.match(v):
            raise ValueError(
                "Brand name must be 2-60 characters using only letters, digits, spaces, &, ., -, or '."
            )
        return v

    @field_validator("industry")
    @classmethod
    def validate_industry(cls, v: str) -> str:
        if not v:
            return "Other"
        canonical_map = {ind.lower(): ind for ind in ALLOWED_INDUSTRIES}
        canon = canonical_map.get(v.lower())
        if not canon:
            raise ValueError(
                f"Invalid industry '{v}'. Allowed: {', '.join(ALLOWED_INDUSTRIES)}."
            )
        return canon

    @field_validator("hashtags", mode="before")
    @classmethod
    def parse_hashtags(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            items = [normalize_text(x) for x in re.split(r"[,;\s]+", v) if normalize_text(x)]
        elif isinstance(v, (list, tuple)):
            items = [normalize_text(x) for x in v if normalize_text(x)]
        else:
            raise ValueError("Hashtags must be a list of strings.")
        if len(items) > 10:
            raise ValueError("At most 10 hashtags are allowed.")
        cleaned: list[str] = []
        for tag in items:
            if not tag.startswith("#"):
                tag = f"#{tag}"
            if not _HASHTAG_RE.match(tag):
                raise ValueError(
                    f"Invalid hashtag '{tag}'. Each hashtag must match ^#[A-Za-z0-9_]{{2,40}}$."
                )
            if tag not in cleaned:
                cleaned.append(tag)
        return cleaned

    @field_validator("competitors", mode="before")
    @classmethod
    def parse_competitors(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            items = [normalize_text(x) for x in re.split(r"[,\n]+", v) if normalize_text(x)]
        elif isinstance(v, (list, tuple)):
            items = [normalize_text(x) for x in v if normalize_text(x)]
        else:
            raise ValueError("Competitors must be a list of strings.")
        if len(items) > 8:
            raise ValueError("At most 8 competitors are allowed.")
        for comp in items:
            if len(comp) > 60:
                raise ValueError("Each competitor name must be at most 60 characters.")
        return items


def _clamp_non_negative_int(v: Any) -> int:
    try:
        return max(0, int(v))
    except Exception:
        return 0


NonNegInt = Annotated[int, BeforeValidator(_clamp_non_negative_int)]


def _trim_dedupe_hashtags(v: Any, max_items: int = 20) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        items = [normalize_text(x) for x in re.split(r"[,;\s]+", v) if normalize_text(x)]
    elif isinstance(v, (list, tuple)):
        items = [normalize_text(x) for x in v if normalize_text(x)]
    else:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        key = raw.lstrip("#").lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(raw[:80])
        if len(out) >= max_items:
            break
    return out


class TrendPostPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    caption: CleanStr = Field(default="", max_length=1200)
    hashtags: Annotated[list[CleanStr], BeforeValidator(_trim_dedupe_hashtags)] = Field(default_factory=list, max_length=20)
    username: CleanStr = Field(default="", max_length=80)
    likes: NonNegInt = Field(default=0, ge=0, le=100_000_000)
    comments: NonNegInt = Field(default=0, ge=0, le=100_000_000)
    shares: NonNegInt = Field(default=0, ge=0, le=100_000_000)
    views: NonNegInt = Field(default=0, ge=0, le=1_000_000_000)
    timestamp: Optional[CleanStr] = Field(default=None, max_length=64)
    post_url: Optional[CleanStr] = Field(default=None, max_length=300)


class OpportunityPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    topic_id: str = Field(default="", max_length=64)
    label: CleanStr = Field(default="", max_length=120)
    momentum: float = Field(default=0.0, ge=0.0, le=1.0)
    fit: float = Field(default=0.0, ge=0.0, le=1.0)
    whitespace: float = Field(default=0.0, ge=0.0, le=1.0)
    opportunity: float = Field(default=0.0, ge=0.0, le=1.0)
    why: CleanStr = Field(default="", max_length=300)
    post_count: int = Field(default=0, ge=0, le=10000)
    example_captions: list[CleanStr] = Field(default_factory=list, max_length=5)


class TrendsPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    data_mode: CleanStr = Field(default="unavailable", max_length=40)
    posts: list[TrendPostPayload] = Field(default_factory=list, max_length=100)
    content_themes: list[Any] = Field(default_factory=list, max_length=25)
    top_hashtags: list[Any] = Field(default_factory=list, max_length=30)
    opportunities: list[OpportunityPayload] = Field(default_factory=list, max_length=15)


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    brand: BrandConfig
    trends: TrendsPayload = Field(default_factory=TrendsPayload)
    exclude_titles: list[CleanStr] = Field(default_factory=list, max_length=25)
    creative_angle: Optional[CleanStr] = Field(default=None, max_length=120)


class IdeaPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: Optional[CleanStr] = Field(default=None, max_length=80)
    title: CleanStr = Field(default="", max_length=160)
    hook: CleanStr = Field(default="", max_length=240)
    concept: CleanStr = Field(default="", max_length=800)
    format: CleanStr = Field(default="", max_length=80)
    tone: CleanStr = Field(default="", max_length=80)
    visual_direction: CleanStr = Field(default="", max_length=600)
    image_prompt: CleanStr = Field(default="", max_length=600)
    caption: CleanStr = Field(default="", max_length=300)
    hashtags: list[CleanStr] = Field(default_factory=list, max_length=10)
    why_it_fits: CleanStr = Field(default="", max_length=400)
    topic_id: Optional[CleanStr] = Field(default=None, max_length=64)
    source: Optional[CleanStr] = Field(default=None, max_length=40)


class VideoRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    idea: IdeaPayload
    brand: BrandConfig


class IntelligenceRequestSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    user_request: CleanStr = Field(..., min_length=15, max_length=2000)
    brand_context: dict[str, Any] = Field(default_factory=dict)
    preferred_channels: list[CleanStr] = Field(default_factory=list, max_length=12)
    constraints: list[CleanStr] = Field(default_factory=list, max_length=20)
    original_user_request: Optional[CleanStr] = Field(default=None, max_length=2000)
    clarification_response: Optional[CleanStr] = Field(default=None, max_length=2000)


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    idea_id: CleanStr = Field(..., min_length=1, max_length=80)
    topic_id: CleanStr = Field(default="general", max_length=64)
    action: CleanStr = Field(...)
    brand_id: Optional[CleanStr] = Field(default=None, max_length=80)
    brand_name: Optional[CleanStr] = Field(default=None, max_length=60)
    momentum: float = Field(default=0.5, ge=0.0, le=1.0)
    fit: float = Field(default=0.5, ge=0.0, le=1.0)
    whitespace: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("action")
    @classmethod
    def validate_action(cls, v: str) -> str:
        low = v.lower()
        if low not in {"approve", "reject"}:
            raise ValueError("action must be 'approve' or 'reject'.")
        return low


class DirectScriptRequest(BaseModel):
    """Minimal request for brands that only want direct long-form script generation."""

    model_config = ConfigDict(extra="ignore")

    brand_id: Optional[CleanStr] = Field(default=None, max_length=80)
    brand_name: CleanStr = Field(..., min_length=2, max_length=60)
    topic_or_brief: CleanStr = Field(..., min_length=10, max_length=1000)
    format: CleanStr = Field(default="Brand Campaign Video", max_length=60)
    tone: Annotated[str, BeforeValidator(_normalize_tone_input)] = Field(default="Professional")
    target_duration: CleanStr = Field(default="3-5 minutes", max_length=40)


class OnboardingExtractRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    brand_id: Optional[CleanStr] = Field(default=None, max_length=80)
    brand_name: CleanStr = Field(..., min_length=2, max_length=60)
    description: CleanStr = Field(..., min_length=15, max_length=2000)


class OnboardingConfirmRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    brand_id: Optional[CleanStr] = Field(default=None, max_length=80)
    brand_name: CleanStr = Field(..., min_length=2, max_length=60)
    industry: CleanStr = Field(default="Other")
    subcategory: CleanStr = Field(default="", max_length=120)
    products: list[CleanStr] = Field(default_factory=list, max_length=10)
    audience: CleanStr = Field(..., min_length=5, max_length=240)
    market: CleanStr = Field(default="Global / Online", max_length=120)
    niche: CleanStr = Field(default="", max_length=160)
    tone: Annotated[str, BeforeValidator(_normalize_tone_input)]
    goals: list[CleanStr] = Field(default_factory=list, max_length=6)
    description: CleanStr = Field(..., min_length=15, max_length=800)
    hashtags: list[CleanStr] = Field(default_factory=list, max_length=10)
    competitors: list[CleanStr] = Field(default_factory=list, max_length=8)
