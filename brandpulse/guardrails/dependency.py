"""FastAPI dependency enforcing Layer 1-3 input guardrails and 422/429 responses."""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import HTTPException, Request

from .audit import log_rejection
from .guard_model import guard_model
from .rules import check_text_rules, rate_limiter

logger = logging.getLogger("brandpulse.guardrails.dependency")


def _rejection_response(
    code: str,
    field: str,
    message: str,
    hint: str,
    client_ip: str,
    endpoint: str,
    confidence: float | None = None,
) -> HTTPException:
    log_rejection(
        code=code,
        field=field,
        confidence=confidence,
        client_ip=client_ip,
        endpoint=endpoint,
    )
    return HTTPException(
        status_code=422,
        detail={
            "error": "INPUT_REJECTED",
            "code": code,
            "field": field,
            "message": message,
            "hint": hint,
        },
    )


def _extract_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _iter_text_fields(payload: Any, prefix: str = "") -> list[tuple[str, str, bool]]:
    """Collect (field_path, text_value, check_vowel_ratio) from a JSON body."""
    fields: list[tuple[str, str, bool]] = []
    if isinstance(payload, dict):
        for key, val in payload.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            # Skip URLs/timestamps/ids for vowel-ratio gibberish check
            is_prose = key not in {
                "hashtags", "hashtag", "searched_hashtags", "profile_terms",
                "gap_hashtag", "competitors", "competitors_detected",
                "post_url", "thumbnail", "image_url", "display_url", "video_url",
                "url", "shortcode", "owner_id", "username",
                "timestamp", "id", "topic_id", "brand_id", "idea_id", "script_id",
                "campaign_id", "opportunity_id", "action", "source",
                "data_mode", "tone", "industry", "name", "format", "title",
                "exclude_titles",
            }
            if isinstance(val, str) and val.strip():
                fields.append((path, val, is_prose))
            elif isinstance(val, list):
                for idx, item in enumerate(val[:25]):
                    if isinstance(item, str) and item.strip():
                        fields.append((f"{path}[{idx}]", item, is_prose))
                    elif isinstance(item, dict):
                        fields.extend(_iter_text_fields(item, f"{path}[{idx}]"))
            elif isinstance(val, dict):
                fields.extend(_iter_text_fields(val, path))
    return fields


async def guard_input_dependency(request: Request) -> None:
    """Single-line FastAPI dependency: rate limit + Layer 2 rules + Layer 3 ML guard."""
    client_ip = _extract_client_ip(request)
    endpoint = request.url.path

    allowed, retry_after = rate_limiter.allow(client_ip)
    if not allowed:
        log_rejection("RATE_LIMITED", "request", None, client_ip, endpoint)
        raise HTTPException(
            status_code=429,
            detail={
                "error": "RATE_LIMITED",
                "code": "RATE_LIMITED",
                "field": "request",
                "message": "Too many requests. Please slow down and try again shortly.",
                "hint": f"Wait {retry_after} seconds before retrying.",
            },
            headers={"Retry-After": str(retry_after)},
        )

    body_bytes = await request.body()
    if not body_bytes:
        return

    try:
        payload = json.loads(body_bytes.decode("utf-8"))
    except Exception:
        # Let FastAPI handle malformed JSON cleanly
        return

    # Skip ML classifier on scraped trend posts inside /api/generate (those are already filtered)
    # but ALWAYS run Layer 2 policy rules on everything.
    for field_path, text_val, is_prose in _iter_text_fields(payload):
        if (
            field_path.endswith(("post_url", "timestamp", "thumbnail", "image_url", "display_url", "video_url", "url"))
            or text_val.strip().startswith(("http://", "https://"))
        ):
            continue

        is_user_input = not field_path.startswith(("trends.", "idea."))
        rule_res = check_text_rules(
            text_val,
            field=field_path,
            min_len=1,
            max_len=5000,
            check_gibberish=is_prose and is_user_input,
            check_vowel_ratio=is_prose and is_user_input,
        )
        if not rule_res.passed:
            raise _rejection_response(
                code=rule_res.code or "POLICY_VIOLATION",
                field=field_path,
                message=rule_res.message or "Input rejected by safety rules.",
                hint=rule_res.hint or "Please revise your input.",
                client_ip=client_ip,
                endpoint=endpoint,
            )

        # Layer 3 ML classifier on user-authored free-text fields only;
        # Layer 2 deterministic policy + gibberish rules already ran on every field above.
        is_user_prose = (
            is_prose
            and not field_path.startswith("trends.")
            and not field_path.startswith("idea.")
            and len(text_val.strip()) >= 20
        )
        if is_user_prose:
            ok, code, msg, hint, conf = guard_model.check(text_val, field=field_path)
            if not ok:
                raise _rejection_response(
                    code=code or "POLICY_VIOLATION",
                    field=field_path,
                    message=msg or "Input rejected by guard classifier.",
                    hint=hint or "Please revise your input.",
                    client_ip=client_ip,
                    endpoint=endpoint,
                    confidence=conf,
                )
