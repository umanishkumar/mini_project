"""Plain-Python text cleaning and incremental raw -> processed post pipeline (no ML)."""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, Optional

RULES_VERSION = "1.0.0"
MODEL_VERSION = "1.0.0"

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HTML_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]{2,50})")
_MENTION_RE = re.compile(r"@([A-Za-z0-9_.]{2,40})")
_WS_RE = re.compile(r"\s+")


def clean_caption(text: Any) -> str:
    """Clean raw social text using deterministic plain-Python rules."""
    if text is None:
        return ""
    s = str(text)
    s = unicodedata.normalize("NFKC", s)
    s = _ZERO_WIDTH_RE.sub("", s)
    s = _CONTROL_RE.sub("", s)
    s = html.unescape(s)
    s = _HTML_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def strip_urls(text: str) -> str:
    """Remove HTTP/HTTPS URLs from text and collapse whitespace."""
    return _WS_RE.sub(" ", _URL_RE.sub(" ", text or "")).strip()


def compute_post_id(raw_post: dict[str, Any]) -> str:
    """Derive a stable, deterministic post_id for deduplication."""
    for key in ("post_id", "id", "shortCode", "shortcode", "code"):
        val = str(raw_post.get(key) or "").strip()
        if val:
            return f"ig_{val}"

    post_url = str(raw_post.get("post_url") or raw_post.get("url") or "").strip()
    if post_url:
        digest = hashlib.sha256(post_url.encode("utf-8")).hexdigest()[:16]
        return f"ig_url_{digest}"

    username = str(raw_post.get("username") or "unknown").strip().lower()
    published = str(raw_post.get("published_at") or raw_post.get("timestamp") or "").strip()
    caption_prefix = clean_caption(raw_post.get("caption") or "")[:120].lower()
    digest = hashlib.sha256(f"{username}|{published}|{caption_prefix}".encode("utf-8")).hexdigest()[:16]
    return f"ig_hash_{digest}"


def compute_content_hash(raw_post: dict[str, Any]) -> str:
    """Hash core mutable fields so unchanged records are skipped on reprocessing."""
    caption = clean_caption(raw_post.get("caption") or "")
    tags = ",".join(sorted(str(t).lower() for t in (raw_post.get("hashtags") or [])))
    likes = int(max(0, int(raw_post.get("likes") or 0)))
    comments = int(max(0, int(raw_post.get("comments") or 0)))
    shares = int(max(0, int(raw_post.get("shares") or 0)))
    payload = f"{caption}|{tags}|{likes}|{comments}|{shares}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def needs_reprocess(
    raw_post: dict[str, Any],
    existing_processed: Optional[dict[str, Any]],
    rules_version: str = RULES_VERSION,
    model_version: str = MODEL_VERSION,
) -> bool:
    """Return True only if the record is new, changed, or rules/model versions bumped."""
    if not existing_processed:
        return True
    if existing_processed.get("content_hash") != raw_post.get("content_hash"):
        return True
    if existing_processed.get("rules_version") != rules_version:
        return True
    if existing_processed.get("model_version") != model_version:
        return True
    return False


def _opt_nonneg_int(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    try:
        return max(0, int(val))
    except (TypeError, ValueError):
        return None


def preprocess_post(
    raw_post: dict[str, Any],
    brand_id: Optional[str] = None,
    rules_version: str = RULES_VERSION,
    model_version: str = MODEL_VERSION,
) -> dict[str, Any]:
    """Transform a raw post into a clean processed_post record."""
    post_id = raw_post.get("post_id") or compute_post_id(raw_post)
    content_hash = raw_post.get("content_hash") or compute_content_hash(raw_post)
    raw_caption = raw_post.get("caption") or ""
    cleaned_caption = clean_caption(raw_caption)
    clean_body = strip_urls(cleaned_caption)

    raw_tags = raw_post.get("hashtags") or []
    tags_set: list[str] = []
    for t in raw_tags:
        norm = f"#{str(t).lstrip('#').lower()}"
        if len(norm) > 1 and norm not in tags_set:
            tags_set.append(norm)
    for m in _HASHTAG_RE.findall(cleaned_caption):
        norm = f"#{m.lower()}"
        if norm not in tags_set:
            tags_set.append(norm)

    mentions = [f"@{m.lower()}" for m in _MENTION_RE.findall(cleaned_caption)]

    published_at = str(raw_post.get("published_at") or raw_post.get("timestamp") or "").strip() or None
    collected_at = str(raw_post.get("collected_at") or datetime.now(timezone.utc).isoformat())

    likes = _opt_nonneg_int(raw_post.get("likes"))
    comments = _opt_nonneg_int(raw_post.get("comments"))
    shares = _opt_nonneg_int(raw_post.get("shares"))
    views = _opt_nonneg_int(raw_post.get("views"))
    if likes is None and comments is None and shares is None:
        engagement: Optional[int] = None
    else:
        engagement = (likes or 0) + 2 * (comments or 0) + 3 * (shares or 0)

    return {
        "post_id": post_id,
        "brand_id": brand_id or raw_post.get("brand_id") or "default",
        "domain": raw_post.get("domain") or "other",
        "media_type": str(raw_post.get("media_type") or raw_post.get("type") or "UNKNOWN").upper(),
        "username": clean_caption(raw_post.get("username") or "").lstrip("@").lower() or "unknown",
        "caption": cleaned_caption,
        "clean_text": clean_body,
        "hashtags": tags_set,
        "mentions": mentions,
        "likes": likes,
        "comments": comments,
        "shares": shares,
        "views": views,
        "engagement": engagement,
        "post_url": str(raw_post.get("post_url") or raw_post.get("url") or "").strip(),
        "thumbnail": str(raw_post.get("thumbnail") or "").strip(),
        "published_at": published_at,
        "collected_at": collected_at,
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "content_hash": content_hash,
        "source": str(raw_post.get("source") or "apify"),
        "data_origin": str(raw_post.get("data_origin") or "real"),
        "rules_version": rules_version,
        "model_version": model_version,
    }


def preprocess_batch(
    raw_posts: list[dict[str, Any]],
    brand_id: Optional[str] = None,
    store_instance=None,
    rules_version: str = RULES_VERSION,
    model_version: str = MODEL_VERSION,
) -> dict[str, Any]:
    """Process only new, changed, or version-outdated records from raw_posts -> processed_posts."""
    processed_items: list[dict[str, Any]] = []
    skipped_unchanged = 0
    reprocessed = 0

    for raw in raw_posts or []:
        post_id = raw.get("post_id") or compute_post_id(raw)
        content_hash = raw.get("content_hash") or compute_content_hash(raw)
        enriched_raw = dict(raw, post_id=post_id, content_hash=content_hash)

        existing = None
        if store_instance is not None:
            existing = store_instance.find_one(
                "processed_posts",
                {"post_id": post_id, "brand_id": brand_id or raw.get("brand_id") or "default"},
            )

        if not needs_reprocess(enriched_raw, existing, rules_version=rules_version, model_version=model_version):
            skipped_unchanged += 1
            if existing is not None:
                processed_items.append(existing)
            continue

        proc = preprocess_post(
            enriched_raw,
            brand_id=brand_id,
            rules_version=rules_version,
            model_version=model_version,
        )
        if store_instance is not None:
            store_instance.upsert_one(
                "processed_posts",
                {"post_id": post_id, "brand_id": proc["brand_id"]},
                proc,
            )
        processed_items.append(proc)
        reprocessed += 1

    return {
        "processed_posts": processed_items,
        "processed_count": reprocessed,
        "skipped_unchanged": skipped_unchanged,
        "rules_version": rules_version,
        "model_version": model_version,
    }
