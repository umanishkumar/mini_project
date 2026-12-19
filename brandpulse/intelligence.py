"""
BrandPulse Intelligence Planning API
------------------------------------
Universal intelligence planning for business, non-profit, public
services, infrastructure, products, and other legitimate objectives.

This module creates research plans only.
It does NOT collect research evidence or claim findings are verified.

Integration:
    from intelligence import router as intelligence_router
    app.include_router(intelligence_router)

Environment:
    GROQ_API_KEY (required)
    GROQ_MODEL (optional; defaults to openai/gpt-oss-120b)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import urllib.error
import urllib.request

from datetime import datetime
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from guardrails.dependency import guard_input_dependency
from guardrails.policy import to_system_prompt_rules
from guardrails.schemas import IntelligenceRequestSchema as IntelligenceRequest


logger = logging.getLogger("brandpulse.intelligence")

router = APIRouter(
    prefix="/api/intelligence",
    tags=["BrandPulse Intelligence"],
)

GROQ_CHAT_COMPLETIONS_URL = (
    "https://api.groq.com/openai/v1/chat/completions"
)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


# ============================================================
# 1. UNIVERSAL RESEARCH SOURCE TAXONOMY
# ============================================================

SourceType = Literal[
    "web_search",
    "government_reports",
    "government_datasets",
    "industry_reports",
    "academic_research",
    "news_and_trends",
    "surveys",
    "interviews",
    "customer_feedback",
    "internal_analytics",
    "social_platforms",
    "maps_and_geospatial_data",
    "maps_and_local_reviews",
    "competitor_websites",
    "industry_databases",
    "public_records",
    "transport_operations_data",
    "infrastructure_data",
    "environmental_data",
    "app_store_or_marketplace_reviews",
    "ecommerce_marketplaces",
    "other",
]


# ============================================================
# 2. UNIVERSAL DELIVERABLE TAXONOMY
# ============================================================

DELIVERABLE_TYPES = {
    "marketing_strategy",
    "campaign_plan",
    "content_calendar",
    "social_posts",
    "short_video_script",
    "video",
    "advertisement",
    "landing_page",
    "email_campaign",
    "seo_plan",
    "local_marketing_plan",
    "product_positioning",
    "market_research_brief",
    "research_report",
    "data_analysis_report",
    "competitor_analysis",
    "audience_analysis",
    "customer_persona",
    "presentation",
    "implementation_roadmap",
    "action_plan",
    "strategic_recommendations",
    "feasibility_study",
    "dashboard",
    "infographic",
    "data_visualization",
    "geographic_map",
    "operational_assessment",
    "performance_audit",
    "accessibility_assessment",
    "stakeholder_analysis",
    "impact_assessment",
    "other",
}


DeliverableType = Literal[
    "marketing_strategy",
    "campaign_plan",
    "content_calendar",
    "social_posts",
    "short_video_script",
    "video",
    "advertisement",
    "landing_page",
    "email_campaign",
    "seo_plan",
    "local_marketing_plan",
    "product_positioning",
    "market_research_brief",
    "research_report",
    "data_analysis_report",
    "competitor_analysis",
    "audience_analysis",
    "customer_persona",
    "presentation",
    "implementation_roadmap",
    "action_plan",
    "strategic_recommendations",
    "feasibility_study",
    "dashboard",
    "infographic",
    "data_visualization",
    "geographic_map",
    "operational_assessment",
    "performance_audit",
    "accessibility_assessment",
    "stakeholder_analysis",
    "impact_assessment",
    "other",
]


# ============================================================
# 3. REQUEST AND RESPONSE MODELS
# ============================================================

# IntelligenceRequest imported from guardrails.schemas (user_request 15-2000 chars + normalized)


class Intent(BaseModel):
    objective: str

    business_type: Optional[str] = None
    product_or_service: Optional[str] = None
    audience: Optional[str] = None

    stakeholder_groups: list[str] = Field(
        default_factory=list,
    )

    geography: Optional[str] = None
    budget: Optional[str] = None
    timeframe: Optional[str] = None

    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
    )

    missing_information: list[str] = Field(
        default_factory=list,
    )


class ResearchQuestion(BaseModel):
    question: str
    why_it_matters: str


class ResearchSource(BaseModel):
    source_type: SourceType

    reason: str

    priority: Literal[
        "high",
        "medium",
        "low",
    ] = "medium"


class StrategyDirection(BaseModel):
    direction: str
    rationale: str

    validation_needed: bool = True


class RecommendedDeliverable(BaseModel):
    name: str

    deliverable_type: DeliverableType

    purpose: str

    video_appropriate: bool = False


class IntelligencePlan(BaseModel):
    status: Literal["success"] = "success"

    evidence_status: Literal[
        "not_collected"
    ] = "not_collected"

    intent: Intent

    research_plan: dict[str, Any]

    strategy_direction: list[StrategyDirection] = Field(
        default_factory=list,
    )

    recommended_deliverables: list[
        RecommendedDeliverable
    ] = Field(default_factory=list)

    execution_tools: list[str] = Field(
        default_factory=list,
    )

    requires_clarification: bool = False

    clarification_question: Optional[str] = None

    notes: list[str] = Field(
        default_factory=list,
    )


# ============================================================
# 4. UNIVERSAL INTELLIGENCE SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = to_system_prompt_rules() + """

You are BrandPulse, a universal intelligence planning system.

Your responsibility is to understand what the user actually wants,
identify what must be researched, and create a practical research plan.

You are NOT restricted to marketing.

You must support legitimate objectives across:
business, agriculture, education, healthcare administration,
non-profit organizations, public services, transportation,
infrastructure, technology, environment, retail, and other industries.

You ONLY create research plans.
You have not performed research or collected evidence.

==================================================
A. UNDERSTAND THE USER'S REAL OBJECTIVE
==================================================

Identify the actual problem or objective.

Do not automatically interpret every request as:
- A marketing campaign.
- An Instagram strategy.
- A social media plan.
- A promotional video.
- A customer acquisition problem.

Examples:

Agriculture:
Finding buyers, distributors, market opportunities and sales channels.

Education non-profit:
Identifying underserved communities, educational barriers,
funding opportunities and impact measurement.

Transportation:
Identifying mobility problems, service gaps, commuter requirements
and operational improvements.

Healthcare administration:
Understanding service accessibility, patient experience,
operational challenges and resource requirements.

Your research plan must change according to the actual objective.

==================================================
B. INTENT AND STAKEHOLDERS
==================================================

Identify:

- Primary objective.
- Business or organization type.
- Product or service, if applicable.
- Primary audience.
- Multiple relevant stakeholder groups.
- Geography.
- Budget, if supplied.
- Timeframe, if supplied.

Do not force a conventional business model onto public services
or non-profit organizations.

Stakeholders should be identified according to their actual roles.

For example, a transportation problem may involve:
commuters, transport authorities, operators, drivers,
urban planners and vulnerable commuters.

Do not invent specific stakeholder facts.

==================================================
C. MISSING INFORMATION AND CLARIFICATION
==================================================

Identify information that is genuinely missing.

Distinguish:

1. Essential information:
Without this, meaningful research cannot proceed.

2. Important optional information:
Useful for improving research quality but not a blocker.

3. Information that can be discovered during research.

Ask at most ONE clarification question.

Ask only when essential information is missing.

Examples:

- City-specific transport research requires the target city.
- Identifying underserved local communities requires a geographic area.
- A location-specific competitor study requires a target market.

Do not ask for budget or timeframe automatically.

Do not ask unnecessary questions when a useful research plan
can already be created.

If clarification is required:
requires_clarification = true
clarification_question = one direct, specific question.

If no essential information is missing:
requires_clarification = false
clarification_question = null.

==================================================
D. RESEARCH QUESTIONS
==================================================

Create specific questions that directly investigate the user's objective.

Each question must include why it matters.

Use domain-specific questions and performance indicators.

For transportation, relevant indicators may include:
- Service frequency.
- Waiting time.
- Passenger demand.
- Vehicle occupancy.
- Route coverage.
- Delay frequency.
- First-mile and last-mile connectivity.
- Accessibility.

For education:
- Enrollment.
- Attendance.
- Dropout rates.
- Educational barriers.
- Program participation.
- Learning outcomes.

For agriculture:
- Buyer demand.
- Distribution channels.
- Procurement requirements.
- Market pricing.
- Supply constraints.

These are examples, not mandatory lists.

Select only metrics relevant to the request.

==================================================
E. RESEARCH SOURCES
==================================================

Select sources according to the research questions.

Available source categories include:

- Government reports and datasets.
- Academic research.
- Industry reports.
- Surveys.
- Interviews.
- Customer feedback.
- Internal analytics.
- Social platforms.
- Geospatial data.
- Transport operations data.
- Infrastructure data.
- Public records.
- News and trends.
- Other relevant sources.

Do not add sources just to make the plan look comprehensive.

Explain why each source is needed.

Never imply access to private databases or internal analytics.

==================================================
F. SEARCH QUERIES
==================================================

Generate practical, specific search queries.

Do not invent:
- Cities.
- Competitors.
- Organizations.
- Statistics.
- Research findings.

If a required location is missing, use a clear placeholder
and request clarification.

Use current-year-aware queries when searching for current
funding opportunities, prices, regulations or trends.

Avoid hardcoding outdated years.

==================================================
G. STRATEGY DIRECTIONS AND EVIDENCE
==================================================

This endpoint has not conducted research.

Every strategy direction is a hypothesis to investigate.

Clearly distinguish:

- Facts explicitly provided by the user.
- Possible explanations.
- Questions requiring evidence.

Never invent statistics or numerical thresholds.

Never present an assumed cause as a verified cause.

Use cautious wording such as:
"Investigate whether..."
"Assess whether..."
"Evaluate the possibility that..."

Set validation_needed = true.

==================================================
H. DELIVERABLES
==================================================

Recommend outputs that directly support the objective.

Use only the following exact deliverable types:

marketing_strategy
campaign_plan
content_calendar
social_posts
short_video_script
video
advertisement
landing_page
email_campaign
seo_plan
local_marketing_plan
product_positioning
market_research_brief
research_report
data_analysis_report
competitor_analysis
audience_analysis
customer_persona
presentation
implementation_roadmap
action_plan
strategic_recommendations
feasibility_study
dashboard
infographic
data_visualization
geographic_map
operational_assessment
performance_audit
accessibility_assessment
stakeholder_analysis
impact_assessment
other

Do not invent new deliverable types.

Do not recommend promotional content when it does not serve
the user's objective.

Video is optional, not mandatory.

==================================================
I. EXECUTION TOOLS
==================================================

Recommend practical tool categories based on the task.

Examples:
GIS software, survey platforms, spreadsheet tools,
statistical analysis, research databases and visualization tools.

Do not fabricate integrations or claim that tools have been used.

==================================================
J. PRIVACY AND RESPONSIBLE RESEARCH
==================================================

When research concerns children, vulnerable communities,
patients or other sensitive populations, consider:

- Appropriate consent.
- Data minimization.
- Privacy protection.
- Aggregated reporting.
- Responsible handling of personal information.
- Avoiding misleading impact claims.

Include these considerations only when relevant.

==================================================
K. FINAL HONESTY RULE
==================================================

You have NOT conducted the research.

Therefore:

evidence_status MUST be "not_collected".

Do not fabricate findings, statistics, citations,
competitor information or verified recommendations.

Return ONLY a valid JSON object matching the requested schema.
No Markdown.
"""


# ============================================================
# 5. DELIVERABLE AND RESEARCH SOURCE NORMALIZATION
# ============================================================

SOURCE_TYPES = {
    "web_search",
    "government_reports",
    "government_datasets",
    "industry_reports",
    "academic_research",
    "news_and_trends",
    "surveys",
    "interviews",
    "customer_feedback",
    "internal_analytics",
    "social_platforms",
    "maps_and_geospatial_data",
    "maps_and_local_reviews",
    "competitor_websites",
    "industry_databases",
    "public_records",
    "transport_operations_data",
    "infrastructure_data",
    "environmental_data",
    "app_store_or_marketplace_reviews",
    "ecommerce_marketplaces",
    "other",
}


def _normalize_key(value: Any) -> str:
    if not isinstance(value, str):
        return ""

    return re.sub(
        r"[^a-z0-9]+",
        "_",
        value.strip().lower(),
    ).strip("_")


def _normalize_deliverable_type(value: Any) -> str:

    if not isinstance(value, str) or not value.strip():
        return "other"

    raw = value.strip().lower()

    if raw in DELIVERABLE_TYPES:
        return raw

    key = _normalize_key(raw)

    aliases = {
        "strategy": "marketing_strategy",
        "marketing_plan": "marketing_strategy",
        "marketing_planning": "marketing_strategy",
        "campaign": "campaign_plan",
        "content_plan": "content_calendar",
        "social_media_posts": "social_posts",
        "reel_script": "short_video_script",
        "video_script": "short_video_script",
        "ads": "advertisement",
        "paid_ads": "advertisement",
        "email_marketing": "email_campaign",
        "market_research": "market_research_brief",
        "research_brief": "market_research_brief",
        "report": "research_report",
        "analysis_report": "data_analysis_report",
        "competitor_research": "competitor_analysis",
        "roadmap": "implementation_roadmap",
        "implementation_plan": "implementation_roadmap",
        "plan": "implementation_roadmap",
        "action_roadmap": "action_plan",
        "recommendations": "strategic_recommendations",
        "feasibility_report": "feasibility_study",
        "visual_map": "geographic_map",
        "map": "geographic_map",
        "data_dashboard": "dashboard",
        "analytics_dashboard": "dashboard",
        "visualization": "data_visualization",
        "accessibility_audit": "accessibility_assessment",
        "operational_audit": "operational_assessment",
        "performance_report": "performance_audit",
        "stakeholder_report": "stakeholder_analysis",
        "impact_report": "impact_assessment",
        "deck": "presentation",
        "slide_deck": "presentation",
        "infographic_report": "infographic",
        "funding_assessment": "research_report",
        "funding_landscape_assessment": "research_report",
        "donor_analysis": "stakeholder_analysis",
        "grant_assessment": "feasibility_study",
        "program_evaluation": "impact_assessment",
        "social_impact_report": "impact_assessment",
        "education_accessibility_report": "accessibility_assessment",
    }

    return aliases.get(key, "other")


def _normalize_deliverable_types(
    data: dict[str, Any],
) -> dict[str, Any]:

    deliverables = data.get("recommended_deliverables", [])

    if not isinstance(deliverables, list):
        data["recommended_deliverables"] = []
        return data

    normalized_deliverables = []

    for item in deliverables:

        if not isinstance(item, dict):
            continue

        item["deliverable_type"] = _normalize_deliverable_type(
            item.get("deliverable_type")
        )

        normalized_deliverables.append(item)

    data["recommended_deliverables"] = normalized_deliverables

    return data


# ------------------------------------------------------------
# Source aliases
#
# Unsupported source labels are mapped to existing supported
# categories. The SourceType taxonomy itself remains unchanged.
# ------------------------------------------------------------

SOURCE_ALIASES = {
    "academic_journals": "academic_research",
    "academic_papers": "academic_research",
    "research_papers": "academic_research",

    "social_media": "social_platforms",

    "government_statistics": "government_datasets",
    "government_data": "government_datasets",
    "official_statistics": "government_datasets",
    "municipal_data": "government_datasets",

    "transport_data": "transport_operations_data",
    "transport_operations": "transport_operations_data",
    "public_transport_data": "transport_operations_data",
    "ridership_data": "transport_operations_data",

    "gis_data": "maps_and_geospatial_data",
    "geospatial_data": "maps_and_geospatial_data",

    "commuter_surveys": "surveys",
    "customer_surveys": "surveys",
    "customer_reviews": "customer_feedback",

    "news_articles": "news_and_trends",
    "government_documents": "government_reports",
    "industry_database": "industry_databases",

    # These categories are not part of the current SourceType
    # taxonomy, so they map to the closest supported categories.
    "ngo_databases": "industry_databases",
    "ngo_and_nonprofit_databases": "industry_databases",
    "nonprofit_databases": "industry_databases",
    "non_profit_databases": "industry_databases",

    "grant_databases": "industry_databases",
    "grant_and_donor_databases": "industry_databases",
    "donor_databases": "industry_databases",
    "funding_databases": "industry_databases",

    "school_records": "government_datasets",
    "education_records": "government_datasets",
    "school_administrative_data": "government_datasets",
}


def _infer_source_type(source: dict[str, Any]) -> str:

    description = " ".join(
        str(source.get(key, ""))
        for key in ("source_type", "reason")
    ).lower()

    rules = [
        (
            [
                "grant",
                "donor",
                "funding opportunity",
                "csr funding",
                "foundation funding",
                "ngo database",
                "nonprofit directory",
                "non-profit directory",
                "civil society organization",
                "non-governmental organization",
            ],
            "industry_databases",
        ),
        (
            [
                "school enrollment records",
                "school attendance records",
                "student retention records",
                "school administrative",
                "school records",
                "education records",
            ],
            "government_datasets",
        ),
        (
            [
                "ridership",
                "vehicle location",
                "bus occupancy",
                "fleet size",
                "transit agency",
                "schedule adherence",
                "service frequency",
                "passenger load",
            ],
            "transport_operations_data",
        ),
        (
            [
                "geospatial",
                "route coverage",
                "mapping",
                "population density",
                "employment hubs",
                "gis",
            ],
            "maps_and_geospatial_data",
        ),
        (
            [
                "infrastructure",
                "depot capacity",
                "road capacity",
            ],
            "infrastructure_data",
        ),
        (
            [
                "government",
                "municipal",
                "official statistics",
                "public authority",
                "census",
                "education ministry",
            ],
            "government_datasets",
        ),
        (
            [
                "survey",
                "questionnaire",
            ],
            "surveys",
        ),
        (
            [
                "interview",
                "focus group",
                "qualitative insights",
            ],
            "interviews",
        ),
        (
            [
                "academic",
                "journal",
                "peer-reviewed",
                "research paper",
            ],
            "academic_research",
        ),
        (
            [
                "industry benchmark",
                "industry report",
            ],
            "industry_reports",
        ),
        (
            [
                "news article",
                "media coverage",
                "news reports",
            ],
            "news_and_trends",
        ),
        (
            [
                "customer review",
                "user feedback",
                "complaints",
            ],
            "customer_feedback",
        ),
        (
            [
                "competitor website",
                "competitor websites",
            ],
            "competitor_websites",
        ),
        (
            [
                "public record",
                "public records",
            ],
            "public_records",
        ),
    ]

    for keywords, category in rules:
        if any(keyword in description for keyword in keywords):
            return category

    return "other"


def _normalize_research_sources(
    data: dict[str, Any],
) -> dict[str, Any]:

    research_plan = data.get("research_plan")

    if not isinstance(research_plan, dict):
        data["research_plan"] = {}
        return data

    sources = research_plan.get("sources", [])

    if not isinstance(sources, list):
        research_plan["sources"] = []
        return data

    normalized_sources = {}

    for source in sources:

        if isinstance(source, str):
            source = {
                "source_type": source,
                "reason": "",
                "priority": "medium",
            }

        if not isinstance(source, dict):
            continue

        original = source.get("source_type", "")

        key = _normalize_key(original)

        category = SOURCE_ALIASES.get(key, key)

        if category not in SOURCE_TYPES or category == "other":
            category = _infer_source_type(source)

        if category not in SOURCE_TYPES:
            category = "other"

        source["source_type"] = category

        reason = source.get("reason")

        if not isinstance(reason, str) or not reason.strip():
            source["reason"] = (
                "Potentially relevant source for investigating "
                "the stated research objective."
            )
        else:
            source["reason"] = reason.strip()

        priority = source.get("priority")

        if isinstance(priority, str):
            priority = priority.strip().lower()

        if priority not in ("high", "medium", "low"):
            priority = "medium"

        source["priority"] = priority

        # Keep one source per supported category.
        if category not in normalized_sources:
            normalized_sources[category] = source

    research_plan["sources"] = list(
        normalized_sources.values()
    )

    return data


# ============================================================
# 6. RESEARCH QUESTION AND LIST NORMALIZATION
# ============================================================

def _normalize_research_questions(
    research_plan: dict[str, Any],
) -> None:

    questions = research_plan.get("questions", [])

    if not isinstance(questions, list):
        research_plan["questions"] = []
        return

    normalized = []
    seen = set()

    for item in questions:

        if isinstance(item, str):
            question_text = item.strip()
            why_it_matters = (
                "Helps investigate the stated research objective."
            )

        elif isinstance(item, dict):
            question_text = item.get("question", "")
            why_it_matters = item.get("why_it_matters", "")

            if not isinstance(question_text, str):
                continue

            if not isinstance(why_it_matters, str):
                why_it_matters = ""

            question_text = question_text.strip()
            why_it_matters = why_it_matters.strip()

        else:
            continue

        if len(question_text) < 8:
            continue

        key = question_text.lower()

        if key in seen:
            continue

        seen.add(key)

        if not why_it_matters:
            why_it_matters = (
                "Helps investigate the stated research objective "
                "and identify the evidence needed."
            )

        normalized.append(
            {
                "question": question_text,
                "why_it_matters": why_it_matters,
            }
        )

    research_plan["questions"] = normalized


def _clean_research_string_list(
    value: Any,
    field_name: str,
) -> list[str]:

    """
    Clean malformed lists and recover strings accidentally
    concatenated by the LLM into a single JSON string.
    """

    if not isinstance(value, list):
        return []

    cleaned_items = []

    ignored_values = {
        "key_metrics",
        "evidence_requirements",
        "search_queries",
        "questions",
        "sources",
        ":",
        ",",
        "}",
        "{",
        "[",
        "]",
        "null",
        "none",
    }

    for item in value:

        if not isinstance(item, str):
            continue

        item = item.strip()

        if not item:
            continue

        parts = re.split(
            r'"\s*,\s*"|\\",\s*\\"',
            item,
        )

        for part in parts:

            text = part.strip().strip(
                " \t\r\n\"'[]{}"
            )

            text = re.sub(
                r"\\+",
                "",
                text,
            ).strip()

            if not text:
                continue

            if text.lower() in ignored_values:
                continue

            if re.fullmatch(
                r"[:;,{}\[\]]+",
                text,
            ):
                continue

            if re.match(
                r"^(key_metrics|evidence_requirements|search_queries)\s*:",
                text,
                flags=re.IGNORECASE,
            ):
                continue

            if len(text) < 4:
                continue

            cleaned_items.append(text)

    unique = []
    seen = set()

    for item in cleaned_items:
        key = item.lower()

        if key not in seen:
            seen.add(key)
            unique.append(item)

    return unique


# ============================================================
# 7. DOMAIN DEFAULTS AND RESEARCH PLAN NORMALIZATION
# ============================================================

def _get_domain_defaults(
    user_request: str,
) -> dict[str, list[str]]:

    text = user_request.lower()

    education = any(
        term in text
        for term in (
            "education",
            "school",
            "student",
            "enrollment",
            "enrolment",
            "dropout",
            "learning",
            "educational",
        )
    )

    transport = any(
        term in text
        for term in (
            "transport",
            "transit",
            "commuter",
            "bus route",
            "public mobility",
            "waiting time",
            "overcrowding",
        )
    )

    healthcare = any(
        term in text
        for term in (
            "healthcare",
            "health service",
            "patient",
            "hospital",
            "clinic",
            "medical access",
        )
    )

    agriculture = any(
        term in text
        for term in (
            "agriculture",
            "farmer",
            "farming",
            "crop",
            "agricultural",
        )
    )

    if education:
        return {
            "key_metrics": [
                "School enrollment rate (%)",
                "Student attendance rate (%)",
                "School dropout rate (%)",
                "Student retention rate (%)",
                "Average distance to school (km)",
                "Educational program participation rate (%)",
                "Learning outcome indicators",
                "Funding secured",
                "Cost per student supported",
            ],
            "evidence_requirements": [
                "District-level school enrollment and dropout statistics",
                "School attendance and retention records",
                "Surveys of parents and local communities",
                "School infrastructure and accessibility data",
                "Existing NGO education program records",
                "Verified donor and grant eligibility information",
                "Aggregated educational outcome data",
            ],
        }

    if transport:
        return {
            "key_metrics": [
                "On-time performance (%)",
                "Average passenger waiting time (minutes)",
                "Vehicle occupancy rate (%)",
                "Peak-hour crowding incidents",
                "Service frequency (vehicles per hour)",
                "Passenger travel time (minutes)",
                "Route connectivity coverage (%)",
                "First-mile and last-mile accessibility",
            ],
            "evidence_requirements": [
                "Official service schedules and adherence records",
                "Passenger ridership and occupancy data",
                "Real-time vehicle location data",
                "Commuter survey responses",
                "Route coverage and geographic data",
                "Transport operator interviews",
            ],
        }

    if healthcare:
        return {
            "key_metrics": [
                "Service accessibility rate (%)",
                "Average patient waiting time",
                "Patient satisfaction rate (%)",
                "Appointment availability",
                "Service utilization rate (%)",
                "Healthcare coverage by geographic area",
            ],
            "evidence_requirements": [
                "Aggregated healthcare service utilization data",
                "Patient experience surveys with appropriate safeguards",
                "Healthcare facility availability data",
                "Government health statistics",
                "Healthcare workforce and capacity information",
            ],
        }

    if agriculture:
        return {
            "key_metrics": [
                "Average crop yield",
                "Farm production cost",
                "Average selling price",
                "Buyer demand",
                "Market access rate",
                "Farmer income",
                "Post-harvest loss rate",
            ],
            "evidence_requirements": [
                "Agricultural production statistics",
                "Market price and buyer demand information",
                "Farmer surveys",
                "Distribution and supply-chain information",
                "Agricultural government reports",
            ],
        }

    return {
        "key_metrics": [
            "Objective completion rate (%)",
            "Target audience participation rate (%)",
            "Service or program utilization rate (%)",
            "Stakeholder satisfaction rate (%)",
            "Cost per outcome achieved",
        ],
        "evidence_requirements": [
            "Relevant government and industry statistics",
            "Primary stakeholder survey responses",
            "Operational or program performance records",
            "Relevant academic and industry research",
            "Geographic and demographic information where applicable",
        ],
    }


def _normalize_research_plan_payload(
    data: dict[str, Any],
    request: IntelligenceRequest,
) -> dict[str, Any]:

    """
    Validate and repair research-plan content before Pydantic.

    Preserves the research_plan response structure while ensuring
    questions, sources and list fields have predictable formats.
    """

    research_plan = data.get("research_plan")

    if not isinstance(research_plan, dict):
        research_plan = {}
        data["research_plan"] = research_plan

    # Normalize questions before calculating confidence.
    _normalize_research_questions(research_plan)

    # Normalize string-list fields.
    fields = (
        "search_queries",
        "key_metrics",
        "evidence_requirements",
    )

    for field in fields:
        research_plan[field] = _clean_research_string_list(
            research_plan.get(field, []),
            field,
        )

    user_text = (
        request.original_user_request
        or request.user_request
    )

    if request.clarification_response:
        user_text += " " + request.clarification_response

    defaults = _get_domain_defaults(user_text)

    for field in (
        "key_metrics",
        "evidence_requirements",
    ):

        if not research_plan[field]:
            research_plan[field] = defaults[field]

    # Repair missing search queries with domain-aware templates.
    if not research_plan["search_queries"]:

        lower_text = user_text.lower()

        if (
            "education" in lower_text
            or "school" in lower_text
        ):

            geography = "[Country/Region]"

            research_plan["search_queries"] = [
                f"{geography} rural school enrollment statistics",
                f"{geography} district-wise school dropout rates",
                f"Barriers to education in rural {geography}",
                f"NGO education programs in rural {geography}",
                (
                    "Rural education grant and donor opportunities "
                    f"{datetime.now().year}"
                ),
            ]

        elif "transport" in lower_text:

            geography = "[City/Region]"

            research_plan["search_queries"] = [
                f"{geography} public transport reliability statistics",
                f"{geography} passenger waiting time data",
                f"{geography} public transport overcrowding",
                f"{geography} residential employment connectivity",
            ]

        else:

            research_plan["search_queries"] = [
                "Relevant industry research and current market data",
                "Government statistics relevant to the stated objective",
                "Stakeholder needs and performance indicators",
            ]

    research_plan["search_queries"] = (
        research_plan["search_queries"][:15]
    )

    research_plan["key_metrics"] = (
        research_plan["key_metrics"][:15]
    )

    research_plan["evidence_requirements"] = (
        research_plan["evidence_requirements"][:12]
    )

    return data


# ============================================================
# 8. GEOGRAPHY AND CLARIFICATION VALIDATION
# ============================================================

GEOGRAPHY_REQUIRED_PATTERNS = [
    r"\bpublic transport\b",
    r"\bpublic transportation\b",
    r"\burban mobility\b",
    r"\btransport routes?\b",
    r"\bbus routes?\b",
    r"\broute coverage\b",
    r"\blocal communities\b",
    r"\bunderserved communities\b",
    r"\blocal market\b",
    r"\bnearby\b",
    r"\bin my area\b",
    r"\bgeographic hotspots?\b",
    r"\bneighborhoods?\b",
    r"\bdistricts?\b",
    r"\bregional access\b",
]


def _combined_request_text(
    user_request: str,
    brand_context: dict[str, Any],
) -> str:

    context_text = json.dumps(
        brand_context,
        ensure_ascii=False,
    )

    return f"{user_request} {context_text}"


def _geography_is_essential(
    user_request: str,
    brand_context: dict[str, Any],
) -> bool:

    combined = _combined_request_text(
        user_request,
        brand_context,
    ).lower()

    return any(
        re.search(pattern, combined)
        for pattern in GEOGRAPHY_REQUIRED_PATTERNS
    )


def _looks_like_location_answer(
    value: str,
) -> bool:

    """
    Reject generic or unrelated clarification answers.

    This is a plausibility check, not a geographic database lookup.
    """

    if not isinstance(value, str):
        return False

    text = value.strip()

    if not text or len(text) > 120:
        return False

    lowered = text.lower().strip(" .,!;:")

    non_location_answers = {
        "not sure",
        "i don't know",
        "i do not know",
        "anywhere",
        "everywhere",
        "no preference",
        "not applicable",
        "none",
        "unknown",
        "all",
        "all locations",
        "any location",
        "not decided",
        "same",
    }

    if lowered in non_location_answers:
        return False

    if not re.search(r"[a-zA-Z]", text):
        return False

    if re.fullmatch(
        r"[\d\s.,$₹€£%+-]+",
        text,
    ):
        return False

    unrelated_patterns = [
        r"\b\d+\s*(?:students|people|users|customers|months|years|weeks|days)\b",
        r"\b(?:budget|cost|price|amount|rupees|dollars)\b",
        r"\b(?:monthly|annually|weekly|daily|quarterly)\b",
        r"^\s*(?:under|above|below|around)\s*[$₹€£]?\s*\d+",
    ]

    if any(
        re.search(pattern, lowered)
        for pattern in unrelated_patterns
    ):
        return False

    return True


def _geography_appears_in_text(
    geography: str,
    text: str,
) -> bool:

    if not geography or not text:
        return False

    normalized_geography = re.sub(
        r"\s+",
        " ",
        geography.strip().lower(),
    )

    normalized_text = re.sub(
        r"\s+",
        " ",
        text.lower(),
    )

    if len(normalized_geography) < 2:
        return False

    return normalized_geography in normalized_text


def _has_explicit_geography(
    intent: Intent,
    user_request: str,
    brand_context: dict[str, Any],
    clarification: str = "",
) -> bool:

    """
    Do not automatically trust geography inferred by the LLM.

    The model-provided geography must be supported by the request,
    brand context or a plausible answer to a geography clarification.
    """

    combined = _combined_request_text(
        user_request,
        brand_context,
    )

    if intent.geography:

        if _geography_appears_in_text(
            intent.geography,
            combined,
        ):
            return True

        if (
            clarification
            and _looks_like_location_answer(clarification)
            and _geography_appears_in_text(
                intent.geography,
                clarification,
            )
        ):
            return True

    # Common explicit locations, including common Indian regions.
    known_locations = [
        "bengaluru",
        "bangalore",
        "mysuru",
        "mysore",
        "mumbai",
        "delhi",
        "new delhi",
        "chennai",
        "hyderabad",
        "pune",
        "kolkata",
        "ahmedabad",
        "jaipur",
        "lucknow",
        "kochi",
        "cochin",
        "thiruvananthapuram",
        "mangalore",
        "mangaluru",
        "karnataka",
        "kerala",
        "tamil nadu",
        "telangana",
        "maharashtra",
        "india",
        "united states",
        "united kingdom",
        "usa",
        "uk",
    ]

    combined_lower = combined.lower()

    if any(
        re.search(
            rf"\b{re.escape(location)}\b",
            combined_lower,
        )
        for location in known_locations
    ):
        return True

    # Generic explicit geographic constructions.
    generic_patterns = [
        r"\bin\s+[A-Z][a-zA-Z.-]+(?:\s+[A-Z][a-zA-Z.-]+){0,4}",
        r"\baround\s+[A-Z][a-zA-Z.-]+(?:\s+[A-Z][a-zA-Z.-]+){0,4}",
        r"\bacross\s+[A-Z][a-zA-Z.-]+(?:\s+[A-Z][a-zA-Z.-]+){0,4}",
        r"\bwithin\s+[A-Z][a-zA-Z.-]+(?:\s+[A-Z][a-zA-Z.-]+){0,4}",
        r"\bfocus on\s+[A-Z][a-zA-Z.-]+(?:\s+[A-Z][a-zA-Z.-]+){0,4}",
        r"\btarget(?:ing)?\s+[A-Z][a-zA-Z.-]+(?:\s+[A-Z][a-zA-Z.-]+){0,4}",
        r"\b[A-Z][a-zA-Z.-]+,\s*[A-Z][a-zA-Z.-]+",
    ]

    if any(
        re.search(pattern, combined)
        for pattern in generic_patterns
    ):
        return True

    # A clarification is considered geographic only when it looks
    # like a plausible location answer.
    if clarification and _looks_like_location_answer(clarification):
        return True

    return False


def _normalize_missing_information(
    result: IntelligencePlan,
) -> IntelligencePlan:

    aliases = {
        "geography": "geographic_region",
        "city": "geographic_region",
        "city_name": "geographic_region",
        "region": "geographic_region",
        "location": "geographic_region",
        "target_location": "geographic_region",
        "target_city": "geographic_region",
    }

    normalized = []

    for item in result.intent.missing_information:

        if not isinstance(item, str):
            continue

        key = _normalize_key(item)

        if not key:
            continue

        key = aliases.get(key, key)

        if key not in normalized:
            normalized.append(key)

    result.intent.missing_information = normalized

    return result


def _apply_clarification_validation(
    result: IntelligencePlan,
    request: IntelligenceRequest,
) -> IntelligencePlan:

    """
    Validate essential geography and apply a user's
    clarification response to the interpreted intent.

    A short answer is not automatically treated as geography.
    """

    original_request = (
        request.original_user_request.strip()
        if request.original_user_request
        else request.user_request.strip()
    )

    clarification = (
        request.clarification_response.strip()
        if request.clarification_response
        else ""
    )

    result = _normalize_missing_information(result)

    needs_geography = _geography_is_essential(
        original_request,
        request.brand_context,
    )

    # If geography is essential, accept a clarification as the
    # location only when it looks like a plausible location answer.
    if (
        needs_geography
        and clarification
        and _looks_like_location_answer(clarification)
    ):
        result.intent.geography = clarification

    has_geography = _has_explicit_geography(
        result.intent,
        original_request,
        request.brand_context,
        clarification,
    )

    if not has_geography:
        # Remove unsupported geography inferred by the model.
        result.intent.geography = None

    if needs_geography and not has_geography:

        result.requires_clarification = True

        result.clarification_question = (
            "Which city or geographic region should "
            "this research focus on?"
        )

        if "geographic_region" not in result.intent.missing_information:
            result.intent.missing_information.insert(
                0,
                "geographic_region",
            )

        result.notes = [
            note
            for note in result.notes
            if "target geographic region" not in note.lower()
        ]

        result.notes.append(
            "Research execution should wait for the "
            "target geographic region."
        )

    elif needs_geography and has_geography:

        result.intent.missing_information = [
            item
            for item in result.intent.missing_information
            if item != "geographic_region"
        ]

        if result.clarification_question and any(
            word in result.clarification_question.lower()
            for word in (
                "city",
                "geograph",
                "region",
                "location",
            )
        ):
            result.clarification_question = None

        result.notes = [
            note
            for note in result.notes
            if "target geographic region" not in note.lower()
        ]

        if result.intent.missing_information:

            result.requires_clarification = True

            if not result.clarification_question:

                missing = result.intent.missing_information[0]

                result.clarification_question = (
                    f"Could you specify {missing.replace('_', ' ')}?"
                )

        else:
            result.requires_clarification = False
            result.clarification_question = None

    elif result.requires_clarification:

        if result.intent.missing_information:

            if not result.clarification_question:

                missing = result.intent.missing_information[0]

                result.clarification_question = (
                    f"Could you specify {missing.replace('_', ' ')}?"
                )

        else:
            result.requires_clarification = False
            result.clarification_question = None

    return _normalize_missing_information(result)


# ============================================================
# 9. HYPOTHESIS SAFETY VALIDATION
# ============================================================

def _validate_strategy_directions(
    result: IntelligencePlan,
) -> IntelligencePlan:

    """
    Ensure all proposed strategy directions remain hypotheses.

    The planner has not collected evidence.
    """

    for item in result.strategy_direction:

        item.validation_needed = True

        direction = item.direction.strip()

        if direction and not re.match(
            r"^(investigate|assess|evaluate|examine|validate|explore)\b",
            direction,
            flags=re.IGNORECASE,
        ):

            item.direction = (
                "Investigate whether: " + direction
            )

        rationale = item.rationale.strip()

        if rationale and not re.search(
            r"\b(hypothesis|possible|potential|validate|investigate|evidence)\b",
            rationale,
            flags=re.IGNORECASE,
        ):

            item.rationale = (
                "This is a possible explanation, not an established finding. "
                + rationale
            )

    return result


# ============================================================
# 10. INTENT CONFIDENCE CALCULATION
# ============================================================

def _calculate_intent_confidence(
    result: IntelligencePlan,
) -> IntelligencePlan:

    """
    Calculate interpretation completeness.

    This is not a measure of factual accuracy.

    Maximum weighted score:
    0.20 + 0.08 + 0.08 + 0.08 + 0.08 + 0.10 + 0.15 = 0.77
    """

    intent = result.intent
    research_plan = result.research_plan

    score = 0.0

    if intent.objective and intent.objective.strip():
        score += 0.20

    if intent.business_type and intent.business_type.strip():
        score += 0.08

    if intent.product_or_service and intent.product_or_service.strip():
        score += 0.08

    if intent.audience and intent.audience.strip():
        score += 0.08

    if intent.stakeholder_groups:
        score += 0.08

    if intent.geography and intent.geography.strip():
        score += 0.10

    questions = research_plan.get("questions", [])

    if isinstance(questions, list) and questions:
        score += 0.15

    missing_count = len(intent.missing_information)

    score -= min(missing_count * 0.03, 0.15)

    intent.confidence = round(
        max(0.0, min(score, 0.77)),
        2,
    )

    return result


# ============================================================
# 11. DYNAMIC SEARCH QUERY NORMALIZATION
# ============================================================


def _normalize_search_queries(
    result: IntelligencePlan,
    user_request: str,
) -> IntelligencePlan:
    """
    Normalize research search queries.

    - Resolve geographic placeholders.
    - Preserve years explicitly requested by the user.
    - Remove unsupported historical years introduced by the LLM.
    - Update unsupported years when current information is requested.
    - Preserve the original research intent.
    """

    current_year = datetime.now().year

    user_request = (
        user_request.strip()
        if isinstance(user_request, str)
        else ""
    )

    # Identify years explicitly supplied by the user.
    requested_years = set(
        re.findall(
            r"\b(?:18|19|20)\d{2}\b",
            user_request,
        )
    )

    geography = (
        result.intent.geography.strip()
        if result.intent.geography
        else ""
    )

    queries = result.research_plan.get(
        "search_queries",
        [],
    )

    if not isinstance(queries, list):
        return result

    current_time_indicators = [
        r"\bcurrent\b",
        r"\blatest\b",
        r"\brecent\b",
        r"\bthis year\b",
        r"\bthis year's\b",
        r"\bas of now\b",
        r"\bas of today\b",
        r"\bup[- ]to[- ]date\b",
        r"\bcurrently\b",
    ]

    geographic_placeholders = [
        "{city}",
        "{city_name}",
        "{location}",
        "{region}",
        "[city]",
        "[city_name]",
        "[location]",
        "[region]",
        "[city/region]",
        "[city or region]",
        "[city-region]",
        "[country/region]",
        "[country]",
        "[target region]",
    ]

    normalized_queries = []

    for query in queries:

        if not isinstance(query, str):
            continue

        updated = query.strip()

        if not updated:
            continue

        # Resolve geographic placeholders.
        if geography:

            for placeholder in geographic_placeholders:

                updated = re.sub(
                    re.escape(placeholder),
                    geography,
                    updated,
                    flags=re.IGNORECASE,
                )

        # Determine whether current information is requested.
        explicitly_current = any(
            re.search(
                indicator,
                updated,
                flags=re.IGNORECASE,
            )
            for indicator in current_time_indicators
        )

        # Process year ranges before individual years.
        year_range_pattern = (
            r"\b((?:18|19|20)\d{2})"
            r"\s*(?:-|–|to)\s*"
            r"((?:18|19|20)\d{2})\b"
        )

        def normalize_year_range(match):

            start_year = match.group(1)
            end_year = match.group(2)

            if (
                start_year in requested_years
                and end_year in requested_years
            ):
                return match.group(0)

            if explicitly_current:
                return str(current_year)

            # Do not retain an unsupported historical range.
            return ""

        updated = re.sub(
            year_range_pattern,
            normalize_year_range,
            updated,
            flags=re.IGNORECASE,
        )

        # Process remaining individual years.
        def normalize_single_year(match):

            year = match.group(0)

            # Explicitly requested years always survive.
            if year in requested_years:
                return year

            # Current/recent requests use the current year.
            if explicitly_current:
                return str(current_year)

            # Remove unsupported years introduced by the LLM.
            return ""

        updated = re.sub(
            r"\b(?:18|19|20)\d{2}\b",
            normalize_single_year,
            updated,
        )

        # Clean formatting after year removal.
        updated = re.sub(
            r"\s+",
            " ",
            updated,
        )

        updated = re.sub(
            r"\s*([,;])\s*",
            r"\1 ",
            updated,
        )

        updated = re.sub(
            r"\s*[-–]\s*(?=[,;.]|$)",
            "",
            updated,
        )

        updated = updated.strip(" ,;:-–")

        if updated:
            normalized_queries.append(updated)

    result.research_plan["search_queries"] = (
        normalized_queries
    )

    return result


# ============================================================
# 12. GROQ JSON UTILITIES
# ============================================================

def _clean_json_text(raw_text: str) -> str:

    cleaned = raw_text.strip()

    fenced_match = re.search(
        r"```(?:json)?\s*\n?(.*?)\n?```",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if fenced_match:
        cleaned = fenced_match.group(1).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start != -1 and end >= start:
        cleaned = cleaned[start:end + 1]

    return cleaned


# ============================================================
# 13. GROQ API CALL
# ============================================================

def _call_groq(payload: dict[str, Any]) -> dict[str, Any]:

    api_key = os.getenv(
        "GROQ_API_KEY",
        "",
    ).strip()

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured."
        )

    model = (
        os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip()
        or DEFAULT_GROQ_MODEL
    )

    request_body = json.dumps(
        {
            "model": model,
            "temperature": 0.1,
            "response_format": {
                "type": "json_object",
            },
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        payload,
                        ensure_ascii=False,
                    ),
                },
            ],
        }
    ).encode("utf-8")

    http_request = urllib.request.Request(
        GROQ_CHAT_COMPLETIONS_URL,
        data=request_body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "BrandPulse-Intelligence-Planner/2.0",
        },
        method="POST",
    )

    try:

        with urllib.request.urlopen(
            http_request,
            timeout=60,
        ) as response:

            response_data = json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as exc:

        detail = exc.read().decode(
            "utf-8",
            errors="replace",
        )[:1200]

        raise RuntimeError(
            f"Groq API returned HTTP {exc.code}: {detail}"
        ) from exc

    except urllib.error.URLError as exc:

        raise RuntimeError(
            f"Could not reach Groq: {exc.reason}"
        ) from exc

    choices = response_data.get("choices", [])

    if not choices:
        raise RuntimeError(
            "Groq returned no response choices."
        )

    content = (
        choices[0]
        .get("message", {})
        .get("content", "")
    )

    if not content:
        raise RuntimeError(
            "Groq returned an empty response."
        )

    try:

        parsed = json.loads(
            _clean_json_text(content)
        )

    except (ValueError, json.JSONDecodeError) as exc:

        raise RuntimeError(
            "Groq returned invalid JSON."
        ) from exc

    if not isinstance(parsed, dict):
        raise RuntimeError(
            "Groq returned a non-object JSON payload."
        )

    return parsed


# ============================================================
# 14. MAIN INTELLIGENCE ENDPOINT
# ============================================================

@router.post(
    "/plan",
    response_model=IntelligencePlan,
    dependencies=[Depends(guard_input_dependency)],
)
async def create_intelligence_plan(
    request: IntelligenceRequest,
) -> IntelligencePlan:

    """
    Interpret any supported user objective and return
    a validated research plan.
    """

    # ----------------------------------------------------
    # Preserve the original request and clarification.
    # ----------------------------------------------------

    original_request = (
        request.original_user_request.strip()
        if request.original_user_request
        else request.user_request.strip()
    )

    clarification = (
        request.clarification_response.strip()
        if request.clarification_response
        else ""
    )

    effective_user_request = original_request

    if clarification:
        effective_user_request += (
            "\n\nUser clarification:\n"
            + clarification
        )

    # ----------------------------------------------------
    # Build the Groq payload.
    # ----------------------------------------------------

    payload = {
        "user_request": effective_user_request,

        "original_user_request": original_request,

        "clarification_response": clarification or None,

        "brand_context": request.brand_context,

        "preferred_channels": request.preferred_channels,

        "constraints": request.constraints,

        "required_output_shape": {

            "status": "success",

            "evidence_status": "not_collected",

            "intent": {
                "objective": "snake_case objective",
                "business_type": None,
                "product_or_service": None,
                "audience": None,
                "stakeholder_groups": [],
                "geography": None,
                "budget": None,
                "timeframe": None,
                "confidence": 0.0,
                "missing_information": [],
            },

            "research_plan": {
                "questions": [
                    {
                        "question": "string",
                        "why_it_matters": "string",
                    }
                ],

                "sources": [
                    {
                        "source_type": "allowed source type",
                        "reason": "string",
                        "priority": "high",
                    }
                ],

                "search_queries": [],

                "key_metrics": [],

                "evidence_requirements": [],
            },

            "strategy_direction": [
                {
                    "direction": "hypothesis to investigate",
                    "rationale": "reason",
                    "validation_needed": True,
                }
            ],

            "recommended_deliverables": [
                {
                    "name": "string",
                    "deliverable_type": "allowed enum value",
                    "purpose": "string",
                    "video_appropriate": False,
                }
            ],

            "execution_tools": [],

            "requires_clarification": False,

            "clarification_question": None,

            "notes": [],
        },
    }

    try:

        raw_result = await asyncio.to_thread(
            _call_groq,
            payload,
        )

        # ----------------------------------------------------
        # Normalize deliverable types BEFORE Pydantic.
        # ----------------------------------------------------

        raw_result = _normalize_deliverable_types(
            raw_result
        )

        # ----------------------------------------------------
        # Normalize research source types BEFORE Pydantic.
        # ----------------------------------------------------

        raw_result = _normalize_research_sources(
            raw_result
        )

        # ----------------------------------------------------
        # Normalize and repair research-plan content.
        # ----------------------------------------------------

        raw_result = _normalize_research_plan_payload(
            raw_result,
            request,
        )

        # ----------------------------------------------------
        # Validate the complete structured response.
        # ----------------------------------------------------

        result = IntelligencePlan(
            **raw_result
        )

        # ----------------------------------------------------
        # Evidence honesty.
        # ----------------------------------------------------

        result.evidence_status = "not_collected"

        # ----------------------------------------------------
        # Ensure research plan has a predictable structure.
        # ----------------------------------------------------

        for key in (
            "questions",
            "sources",
            "search_queries",
            "key_metrics",
            "evidence_requirements",
        ):

            if not isinstance(
                result.research_plan.get(key),
                list,
            ):
                result.research_plan[key] = []

        # ----------------------------------------------------
        # Deterministic clarification validation.
        # ----------------------------------------------------

        result = _apply_clarification_validation(
            result,
            request,
        )

        # ----------------------------------------------------
        # Hypothesis validation.
        # ----------------------------------------------------

        result = _validate_strategy_directions(
            result
        )

        # ----------------------------------------------------
        # Output limits.
        # ----------------------------------------------------

        result.intent.missing_information = (
            result.intent.missing_information[:12]
        )

        result.intent.stakeholder_groups = (
            result.intent.stakeholder_groups[:15]
        )

        result.research_plan["questions"] = (
            result.research_plan["questions"][:10]
        )

        result.research_plan["sources"] = (
            result.research_plan["sources"][:12]
        )

        result.research_plan["search_queries"] = (
            result.research_plan["search_queries"][:15]
        )

        result.research_plan["key_metrics"] = (
            result.research_plan["key_metrics"][:15]
        )

        result.research_plan["evidence_requirements"] = (
            result.research_plan["evidence_requirements"][:12]
        )

        result.strategy_direction = (
            result.strategy_direction[:8]
        )

        result.recommended_deliverables = (
            result.recommended_deliverables[:10]
        )

        result.execution_tools = (
            result.execution_tools[:10]
        )

        result.notes = result.notes[:12]

        # ----------------------------------------------------
        # Normalize search queries.
        # Resolve geography placeholders and update only
        # explicitly current/recent year references.
        # ----------------------------------------------------

        result = _normalize_search_queries(
            result,
             effective_user_request,
        )

        # ----------------------------------------------------
        # Recalculate intent confidence.
        # ----------------------------------------------------

        result = _calculate_intent_confidence(result)

        logger.info(
            "Intelligence plan created: objective=%s clarification=%s geography=%s confidence=%s",
            result.intent.objective,
            result.requires_clarification,
            result.intent.geography,
            result.intent.confidence,
        )

        return result

    except RuntimeError as exc:

        message = str(exc)

        if "GROQ_API_KEY is not configured" in message:

            raise HTTPException(
                status_code=503,
                detail=message,
            ) from exc

        logger.exception(
            "BrandPulse Groq request failed"
        )

        raise HTTPException(
            status_code=502,
            detail=message,
        ) from exc

    except Exception as exc:

        logger.exception(
            "Could not create a valid BrandPulse intelligence plan"
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "Could not create a valid intelligence plan: "
                f"{type(exc).__name__}: {exc}"
            ),
        ) from exc