"""Prerequisite context & industry-playbook curator for Groq LLM calls.

Note: BrandPulse does not fine-tune LLM weights; instead, this module curates
structured project context, brand/topic prerequisites, and industry-specific
creative playbooks at inference time so Groq stays strictly anchored to the
active brand and topic.
"""

from __future__ import annotations

from typing import Any

INDUSTRY_PLAYBOOKS: dict[str, str] = {
    "Tech & Gadgets": (
        "Focus on real-world feature demonstrations (camera, battery, AI tools, speed), "
        "hands-on creator stress tests, side-by-side comparisons, and everyday problem-solving."
    ),
    "Beauty & Skincare": (
        "Focus on texture close-ups, ingredient transparency, climate/skin-type routines, "
        "myth-busting, and honest application demos (no medical cure claims)."
    ),
    "Fashion & Apparel": (
        "Focus on fabric movement, styling 3 ways, fit checks across body types, "
        "craftsmanship/tailoring details, and seasonal lookbooks."
    ),
    "Food & Beverage": (
        "Focus on sensory ASMR prep, ingredient sourcing, quick recipes, taste reactions, "
        "and honest nutrition/serving comparisons."
    ),
    "Fitness & Wellness": (
        "Focus on form tutorials, daily habit challenges, recovery routines, "
        "community transformations, and realistic coaching tips."
    ),
    "Education": (
        "Focus on 60-second concept breakdowns, common mistake fixes, student/learner stories, "
        "and actionable step-by-step frameworks."
    ),
}


def build_prerequisite_context(
    brand_name: str,
    industry: str = "",
    tone: str = "",
    audience: str = "",
    description: str = "",
    topics: list[dict[str, Any]] | None = None,
    mode: str = "ideas",
) -> str:
    """Build a structured prerequisite brief explaining BrandPulse's goal and brand constraints."""
    ind = (industry or "Other").strip()
    playbook = INDUSTRY_PLAYBOOKS.get(
        ind,
        "Focus on authentic product/service storytelling, clear audience payoff, and practical creator execution.",
    )

    topic_lines = []
    for t in (topics or [])[:2]:
        label = t.get("label") or ""
        why = t.get("why") or ""
        if label:
            topic_lines.append(f"- {label}: {why}")

    topic_block = (
        "TARGET OPPORTUNITY TOPICS:\n" + "\n".join(topic_lines)
        if topic_lines
        else "TARGET TOPIC: Anchor strictly to the brand description and brief."
    )

    return (
        "BRANDPULSE SYSTEM PREREQUISITES (READ BEFORE GENERATING):\n"
        f"1. Platform Role: You are curating content inside BrandPulse (mode={mode}), an AI marketing & production platform.\n"
        f"2. Strict Brand Anchor: Every concept, scene, example, and line MUST belong to '{brand_name}' "
        f"(Industry: {ind}; Tone: {tone or 'Professional'}; Audience: {audience or 'General consumers'}).\n"
        f"3. Brand Reality: {description or 'Use only the brand name and brief provided without inventing unrelated products.'}\n"
        f"4. Industry Playbook ({ind}): {playbook}\n"
        f"5. {topic_block}\n"
        "6. Zero Drift Rule: Never reuse examples from unrelated industries (e.g., do not write skincare tips for a tech brand or tech specs for a food brand)."
    )
