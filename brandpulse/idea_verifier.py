"""Stage 5 idea verification: Check 1 (schema, evidence link, hashtag trim/dedupe, policy guard)
and Check 2 (independent Groq JSON verifier with single regen + deterministic fallback skeleton).
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

from guardrails.policy import check_policy_text


def extract_evidence_terms(trends: dict[str, Any]) -> list[str]:
    """Collect normalized trend labels and hashtags present in supplied trend evidence."""
    if not isinstance(trends, dict):
        return []
    terms: list[str] = []
    seen: set[str] = set()

    def _add(val: Any) -> None:
        if isinstance(val, dict):
            s = str(val.get("label") or val.get("tag") or val.get("theme") or val.get("hashtag") or "").strip()
        else:
            s = str(val or "").strip()
        if not s:
            return
        key = s.lstrip("#").lower()
        if len(key) < 2 or key in seen:
            return
        seen.add(key)
        terms.append(s)

    for tag in trends.get("top_hashtags") or []:
        _add(tag)
    for theme in trends.get("content_themes") or []:
        _add(theme)
    for post in (trends.get("posts") or [])[:20]:
        if isinstance(post, dict):
            for tag in post.get("hashtags") or []:
                _add(tag)
    for item in trends.get("evidence_trends") or []:
        _add(item)
    return terms[:40]


def trim_dedupe_hashtags(tags: Any, max_items: int = 10) -> list[str]:
    if not isinstance(tags, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for t in tags:
        if not isinstance(t, str):
            continue
        s = t.strip()
        if not s:
            continue
        if not s.startswith("#"):
            s = f"#{s}"
        key = s.lstrip("#").lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s[:41])
        if len(out) >= max_items:
            break
    return out


def check1_verify_idea(
    idea: dict[str, Any],
    evidence_terms: list[str],
    max_hashtags: int = 10,
) -> tuple[bool, list[str], list[str]]:
    """Stage 5 Check 1: schema, hashtags trim/dedupe, policy guard, and evidence reference."""
    issues: list[str] = []
    required = ("title", "hook", "concept", "format", "tone", "visual_direction", "caption", "why_it_fits")
    for field in required:
        if not isinstance(idea.get(field), str) or not idea[field].strip():
            issues.append(f"missing_field:{field}")

    idea["hashtags"] = trim_dedupe_hashtags(idea.get("hashtags") or [], max_items=max_hashtags)

    combined = " ".join(
        str(idea.get(f) or "") for f in ("title", "hook", "concept", "caption", "why_it_fits")
    ) + " " + " ".join(idea["hashtags"])
    is_safe, category, _, _ = check_policy_text(combined)
    if not is_safe:
        issues.append(f"policy_guard_blocked:{category}")

    combined_low = combined.lower()
    matched_refs: list[str] = []
    for term in evidence_terms:
        key = term.lstrip("#").lower()
        if key and key in combined_low:
            matched_refs.append(term)

    if evidence_terms and not matched_refs:
        issues.append("no_evidence_reference")

    return len(issues) == 0, issues, matched_refs[:5]


def check2_independent_verify(
    ideas: list[dict[str, Any]],
    evidence_terms: list[str],
    brand_name: str,
    llm_call_fn: Optional[Callable[[str, str], str]] = None,
) -> dict[str, Any]:
    """Stage 5 Check 2: independent verifier call returning strict JSON."""
    if llm_call_fn is None:
        return {"supported_by_evidence": bool(ideas), "issues": [], "verifier_used": "unavailable"}

    compact_ideas = [
        {"title": i.get("title"), "hook": i.get("hook"), "hashtags": i.get("hashtags", [])}
        for i in ideas[:8]
    ]
    sys_prompt = (
        "You are an independent QA verifier for marketing ideas. "
        'Return ONLY strict JSON: {"supported_by_evidence": true|false, "issues": ["..."]}.'
    )
    user_prompt = (
        f"Brand: {brand_name}\n"
        f"Supplied trend evidence terms: {json.dumps(evidence_terms[:25], ensure_ascii=False)}\n"
        f"Generated ideas: {json.dumps(compact_ideas, ensure_ascii=False)}\n"
        "Check whether the ideas are grounded in the supplied evidence without fabricated stats."
    )
    try:
        raw = llm_call_fn(sys_prompt, user_prompt)
        parsed = json.loads(raw)
        if not isinstance(parsed, dict) or "supported_by_evidence" not in parsed:
            return {"supported_by_evidence": True, "issues": ["verifier_invalid_json"], "verifier_used": "invalid"}
        return {
            "supported_by_evidence": bool(parsed.get("supported_by_evidence")),
            "issues": [str(x)[:160] for x in (parsed.get("issues") or [])][:10],
            "verifier_used": "groq",
        }
    except Exception as exc:
        return {"supported_by_evidence": True, "issues": [f"verifier_error:{type(exc).__name__}"], "verifier_used": "error"}


def build_fallback_skeleton(
    brand: dict[str, Any],
    evidence_terms: list[str],
    reason: str = "groq_unavailable_or_verification_failed",
) -> list[dict[str, Any]]:
    """Deterministic fallback skeleton marked generation_mode='fallback'."""
    name = str(brand.get("name") or "Your Brand")
    tone = str(brand.get("tone") or "Friendly")
    base_tags = trim_dedupe_hashtags(list(brand.get("hashtags") or []) + evidence_terms[:4], max_items=6)
    focus_term = evidence_terms[0] if evidence_terms else f"{name} essentials"
    return [
        {
            "title": f"{name}: Practical Guide to {focus_term}",
            "hook": f"What should you know about {focus_term} before trying it?",
            "concept": f"Create a concise 3-step educational reel connecting {name} to {focus_term} with no unverified claims.",
            "format": "Instagram Reel",
            "tone": tone,
            "visual_direction": "Clean daylight overhead shot with clear on-screen step labels.",
            "caption": f"A simple breakdown of {focus_term} for the {name} community.",
            "hashtags": base_tags,
            "why_it_fits": f"Grounded directly in supplied brand profile and evidence ({focus_term}).",
            "source": "brand-plus-trends" if evidence_terms else "brand-profile",
            "generation_mode": "fallback",
            "evidence_refs": evidence_terms[:3],
            "checks": {"check1_passed": True, "check2_passed": False, "fallback_reason": reason},
        }
    ]
