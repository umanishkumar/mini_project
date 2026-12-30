"""Plain-Python text cleaning and incremental raw -> processed post pipeline (no ML)."""

from __future__ import annotations

import hashlib
import html
import os
import random
import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, Optional

from quality_checks import append_jsonl, get_audit_sample_path, get_quarantine_path, record_stage_checks

RULES_VERSION = "1.0.0"
MODEL_VERSION = "1.0.0"
MIN_CLEAN_LEN = int(os.environ.get("CLEAN_MIN_LEN", "3") or "3")
MAX_CLEAN_LEN = int(os.environ.get("CLEAN_MAX_LEN", "5000") or "5000")
AUDIT_SAMPLE_RATE = float(os.environ.get("CLEAN_AUDIT_SAMPLE_RATE", "0.02") or "0.02")

_HINDI_TOKENS = {"hai", "hain", "aur", "nahi", "kya", "bhai", "mera", "mere", "liye", "bahut", "wala", "kaise", "mein", "bhi", "se", "ka", "ki", "ke"}


def detect_language(text: str) -> str:
    """Lightweight deterministic language tagger (no external deps)."""
    if not text or not text.strip():
        return "und"
    dev = sum(1 for c in text if "\u0900" <= c <= "\u097f")
    ar = sum(1 for c in text if "\u0600" <= c <= "\u06ff")
    ko = sum(1 for c in text if "\uac00" <= c <= "\ud7af")
    ja = sum(1 for c in text if "\u3040" <= c <= "\u30ff")
    zh = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    bn = sum(1 for c in text if "\u0980" <= c <= "\u09ff")
    latin = sum(1 for c in text if ("a" <= c.lower() <= "z"))
    total_alpha = dev + ar + ko + ja + zh + bn + latin
    if total_alpha == 0:
        return "und"
    if dev / total_alpha > 0.25:
        return "hi"
    if ar / total_alpha > 0.25:
        return "ar"
    if ko / total_alpha > 0.25:
        return "ko"
    if ja / total_alpha > 0.25:
        return "ja"
    if zh / total_alpha > 0.25:
        return "zh"
    if bn / total_alpha > 0.25:
        return "bn"
    words = set(re.findall(r"[a-z]+", text.lower()))
    if len(words & _HINDI_TOKENS) >= 2:
        return "hi-en"
    return "en"


def validate_cleaned_post(proc: dict[str, Any]) -> tuple[bool, Optional[str]]:
    """Stage 2 Check 1: assert non-empty text, length bounds, and language tag."""
    txt = str(proc.get("clean_text") or "").strip()
    if not txt:
        return False, "empty_after_cleaning"
    if len(txt) < MIN_CLEAN_LEN:
        return False, f"too_short ({len(txt)} < {MIN_CLEAN_LEN})"
    if len(txt) > MAX_CLEAN_LEN:
        return False, f"too_long ({len(txt)} > {MAX_CLEAN_LEN})"
    lang = str(proc.get("language") or "").strip()
    if not lang:
        return False, "missing_language_tag"
    return True, None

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
        "language": detect_language(clean_body or cleaned_caption),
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


def _is_idempotent(raw_post: dict[str, Any], first_proc: dict[str, Any], brand_id: Optional[str], rules_version: str, model_version: str) -> bool:
    """Stage 2 Check 2: running cleaner twice on the same post yields identical output."""
    second_input = {
        **raw_post,
        "caption": first_proc.get("caption"),
        "hashtags": first_proc.get("hashtags"),
    }
    second_proc = preprocess_post(
        second_input,
        brand_id=brand_id,
        rules_version=rules_version,
        model_version=model_version,
    )
    for k in ("caption", "clean_text", "language", "hashtags", "mentions"):
        if second_proc.get(k) != first_proc.get(k):
            return False
    return True


def preprocess_batch(
    raw_posts: list[dict[str, Any]],
    brand_id: Optional[str] = None,
    store_instance=None,
    rules_version: str = RULES_VERSION,
    model_version: str = MODEL_VERSION,
    audit_rng: Optional[random.Random] = None,
) -> dict[str, Any]:
    """Process only new, changed, or version-outdated records with Stage 2 Checks 1 & 2."""
    processed_items: list[dict[str, Any]] = []
    skipped_unchanged = 0
    reprocessed = 0
    dropped_count = 0
    dropped_reasons: dict[str, int] = {}
    idempotency_ok = 0
    idempotency_fail = 0
    audit_sampled = 0
    rng = audit_rng or random.Random()
    q_path = get_quarantine_path("stage2_clean")
    audit_path = get_audit_sample_path("stage2_clean")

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

        # Stage 2 Check 1: assertions (non-empty text, length bounds, language tag)
        ok, drop_reason = validate_cleaned_post(proc)
        if not ok:
            dropped_count += 1
            rkey = drop_reason or "unknown"
            dropped_reasons[rkey] = dropped_reasons.get(rkey, 0) + 1
            append_jsonl(
                q_path,
                {
                    "stage": "stage2_clean",
                    "check": "check1",
                    "post_id": post_id,
                    "brand_id": proc["brand_id"],
                    "reason": rkey,
                    "raw_caption": str(raw.get("caption") or "")[:300],
                    "dropped_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            if rng.random() < AUDIT_SAMPLE_RATE:
                audit_sampled += 1
                append_jsonl(audit_path, {"status": "dropped", "reason": rkey, "post_id": post_id, "raw_caption": str(raw.get("caption") or "")[:300]})
            continue

        # Stage 2 Check 2: idempotency check
        if _is_idempotent(enriched_raw, proc, brand_id, rules_version, model_version):
            idempotency_ok += 1
        else:
            idempotency_fail += 1
            append_jsonl(
                q_path,
                {
                    "stage": "stage2_clean",
                    "check": "check2_idempotency",
                    "post_id": post_id,
                    "brand_id": proc["brand_id"],
                    "reason": "non_idempotent_cleaner_output",
                    "dropped_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            continue

        if rng.random() < AUDIT_SAMPLE_RATE:
            audit_sampled += 1
            append_jsonl(audit_path, {"status": "kept", "post_id": post_id, "language": proc["language"], "clean_text": proc["clean_text"][:300]})

        if store_instance is not None:
            store_instance.upsert_one(
                "processed_posts",
                {"post_id": post_id, "brand_id": proc["brand_id"]},
                proc,
            )
        processed_items.append(proc)
        reprocessed += 1

    if reprocessed > 0 or dropped_count > 0 or idempotency_fail > 0:
        record_stage_checks(
            "stage2_clean",
            check1_passed=reprocessed,
            check1_failed=dropped_count,
            check2_passed=idempotency_ok,
            check2_failed=idempotency_fail,
            quarantined=dropped_count + idempotency_fail,
            reasons=list(dropped_reasons.keys()),
        )

    return {
        "processed_posts": processed_items,
        "processed_count": reprocessed,
        "skipped_unchanged": skipped_unchanged,
        "dropped_count": dropped_count,
        "dropped_reasons": dropped_reasons,
        "idempotency_failures": idempotency_fail,
        "audit_sampled": audit_sampled,
        "rules_version": rules_version,
        "model_version": model_version,
    }
