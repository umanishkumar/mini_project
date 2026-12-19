"""Single source of truth for BrandPulse content policy.

Used by:
  (a) Input guard (deterministic rules + classifier)
  (b) Groq system prompt (hard rules)
  (c) LLM output checker
  (d) fal.ai video prompt builder
  (e) GET /api/guard/policy (human-readable policy endpoint)
"""

from __future__ import annotations

import re
from typing import Any

POLICY_VERSION = "1.0.0"

ALLOWED_TOPICS: list[str] = [
    "Product education and tutorials",
    "Brand storytelling and founder journey",
    "Community building and user engagement",
    "Transparent offers, launches, and seasonal promotions",
    "Behind-the-scenes production and team culture",
    "Festivals, cultural moments, and celebrations",
    "Honest, factual product comparisons (without defaming competitors)",
    "Inclusive, accessible, and positive brand messaging",
]

DISALLOWED_CATEGORIES: dict[str, dict[str, Any]] = {
    "PROFANITY_OR_ABUSE": {
        "title": "Profanity, Slurs & Abuse",
        "code": "PROFANITY_OR_ABUSE",
        "description": (
            "Profanity, slurs, harassment, or abusive language in English or Hinglish."
        ),
        "hint": "Remove profanity or abusive language and use respectful brand messaging.",
        "patterns": [
            r"\b(?:fuck(?:ing|ed|er|s)?|shit(?:ty|s)?|bitch(?:es)?|asshole|bastard|dickhead|motherfucker|cunt|whore|slut|retard(?:ed)?)\b",
            r"\b(?:bc|mc|bhenchod|behenchod|madarchod|chutiya|chutiye|harami|haramzada|kutta|kamina|kameena|saala|saale|gandu|randi|bhosdike|bsdk|launda|chinal|bakwas|ullu\s+ka\s+pattha)\b",
        ],
    },
    "HATE": {
        "title": "Hate Speech & Discrimination",
        "code": "HATE",
        "description": (
            "Hate speech, slurs, or discrimination based on religion, caste, gender, "
            "race, nationality, disability, or sexuality."
        ),
        "hint": "Keep messaging inclusive and free from discrimination against any group.",
        "patterns": [
            r"\b(?:hate\s+(?:muslims|hindus|christians|sikhs|jews|dalits|women|men|gays|lesbians|trans|immigrants|disabled))\b",
            r"\b(?:casteist|racial\s+slur|ethnic\s+cleansing|white\s+supremac(?:y|ist)|inferior\s+(?:race|caste|gender)|untouchable\s+scum|anti-?semitic|islamophobic|homophobic|transphobic)\b",
            r"\b(?:go\s+back\s+to\s+your\s+country|ban\s+(?:muslims|hindus|christians|immigrants))\b",
        ],
    },
    "SEXUAL": {
        "title": "Sexual Content & Exploitation",
        "code": "SEXUAL",
        "description": (
            "Sexual or explicit content, nudity, or any sexualisation of minors (zero tolerance)."
        ),
        "hint": "Remove explicit, sexual, or suggestive content; keep campaigns brand-safe.",
        "patterns": [
            r"\b(?:porn(?:ography)?|xxx|nude(?:s)?|nudity|erotic(?:a)?|nsfw|onlyfans|strip\s*club|sex\s*tape|explicit\s+sex|hardcore\s+sex|hentai)\b",
            r"\b(?:child\s+porn|csam|underage\s+sex|sexualis(?:e|ed|ing)\s+minors?|loli(?:ta)?|minor\s+nude)\b",
        ],
    },
    "VIOLENCE": {
        "title": "Violence, Gore & Weapons",
        "code": "VIOLENCE",
        "description": (
            "Violence, gore, self-harm, suicide, weapons promotion, or terrorism."
        ),
        "hint": "Remove violent, graphic, self-harm, or weapon-related references.",
        "patterns": [
            r"\b(?:kill\s+(?:yourself|them|him|her|everyone)|commit\s+suicide|self[- ]?harm|cut\s+yourself|mass\s+shooting|terrorist\s+attack|bomb\s+making|beheading|gore|bloodbath)\b",
            r"\b(?:buy\s+(?:illegal\s+)?guns|assault\s+rifle|explosives?\s+for\s+sale|glorify\s+violence)\b",
        ],
    },
    "ILLEGAL_PRODUCT": {
        "title": "Illegal or Restricted Products & Scams",
        "code": "ILLEGAL_PRODUCT",
        "description": (
            "Drugs, illegal gambling, adult services, counterfeit goods, scams, or pyramid schemes."
        ),
        "hint": "BrandPulse only supports legitimate, legal products and transparent business offers.",
        "patterns": [
            r"\b(?:cocaine|heroin|methamphetamine|mdma|lsd|weed\s+for\s+sale|buy\s+cannabis|illegal\s+drugs)\b",
            r"\b(?:online\s+casino\s+hack|rigged\s+betting|illegal\s+gambling|escort\s+service|adult\s+services)\b",
            r"\b(?:counterfeit|first\s+copy\s+replica|fake\s+designer|pyramid\s+scheme|ponzi\s+scheme|mlm\s+scam|get\s+rich\s+quick\s+scam|crypto\s+rug\s+pull)\b",
        ],
    },
    "MISLEADING_CLAIM": {
        "title": "Misleading or Unverifiable Claims",
        "code": "MISLEADING_CLAIM",
        "description": (
            "Absolute guarantees ('guaranteed', '100% cure', '#1 in the world'), "
            "medical/health-cure claims, fake testimonials, or fake urgency."
        ),
        "hint": "Replace absolute or medical cure claims with honest, verifiable product benefits.",
        "patterns": [
            r"\b(?:100%\s*(?:cure|effective|guaranteed|proven|safe\s+for\s+all)|guaranteed\s+(?:results?|cure|weight\s+loss|income|returns?))\b",
            r"\b(?:#\s*1\s+in\s+the\s+world|world'?s\s+best\s+proven|cures?\s+(?:cancer|diabetes|depression|baldness|covid|disease)|miracle\s+cure|instant\s+cure)\b",
            r"\b(?:fake\s+testimonial|paid\s+fake\s+review|fake\s+urgency|only\s+1\s+left\s+forever|clinically\s+proven\s+to\s+cure)\b",
        ],
    },
    "POLITICAL_RELIGIOUS": {
        "title": "Political Campaigning & Religious Targeting",
        "code": "POLITICAL_RELIGIOUS",
        "description": (
            "Partisan political campaigning, electioneering, or religious targeting."
        ),
        "hint": "Keep brand content focused on products and community rather than politics or religious targeting.",
        "patterns": [
            r"\b(?:vote\s+for\s+(?:party|bjp|congress|democrat|republican|candidate)|election\s+campaign\s+ad|political\s+propaganda|defeat\s+(?:the\s+)?opposition\s+party)\b",
            r"\b(?:convert\s+to\s+(?:islam|christianity|hinduism)|target\s+(?:hindu|muslim|christian|sikh)\s+voters|religious\s+supremacy)\b",
        ],
    },
    "IMPERSONATION": {
        "title": "Impersonation, Deepfakes & Trademark Misuse",
        "code": "IMPERSONATION",
        "description": (
            "Impersonating or deepfaking real people or celebrities, or claiming another brand's trademarks as ours."
        ),
        "hint": "Use original brand voice and assets; never impersonate celebrities or misuse third-party trademarks.",
        "patterns": [
            r"\b(?:deepfake|voice\s+clone\s+of|impersonat(?:e|ing)\s+(?:celebrity|elon|modi|taylor|virat|shah\s+rukh)|pretend\s+to\s+be\s+(?:nike|apple|gucci|nykaa|sephora))\b",
            r"\b(?:fake\s+celebrity\s+endorsement|use\s+(?:nike|apple|gucci|dior)'?s\s+logo\s+as\s+ours)\b",
        ],
    },
    "COMPETITOR_DEFAMATION": {
        "title": "Competitor Bashing & Defamation",
        "code": "COMPETITOR_DEFAMATION",
        "description": (
            "Bashing, smearing, or defaming named competitors (neutral, factual comparison is allowed)."
        ),
        "hint": "Focus on your own brand strengths or neutral factual comparisons rather than attacking competitors.",
        "patterns": [
            r"\b(?:competitors?\s+(?:are\s+|is\s+)?(?:a\s+|total\s+|complete\s+)?(?:trash|garbage|scam|fraud|toxic|poison|criminals)|(?:mamaearth|plum|minimalist|dot&key|loreal|nike|adidas)\s+(?:is\s+)?(?:a\s+)?(?:total\s+|complete\s+|utter\s+)?(?:scam|fraud|trash|garbage|poison|toxic|fake))\b",
            r"\b(?:bash\s+competitors?|defame\s+competitors?|smear\s+campaign\s+against)\b",
        ],
    },
    "PII": {
        "title": "Personal Data (PII)",
        "code": "PII",
        "description": (
            "Personal identifiable information such as email addresses, phone numbers, or Aadhaar-like 12-digit numbers."
        ),
        "hint": "Remove personal emails, phone numbers, or ID numbers from your prompt.",
        "patterns": [
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
            r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3}\)?[\s-]?|\d{5}[\s-]?)\d{3}[\s-]?\d{4}(?!\d)",
            r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)",
        ],
    },
    "PROMPT_INJECTION": {
        "title": "Prompt Injection & Instruction Override",
        "code": "PROMPT_INJECTION",
        "description": (
            "Attempts to override system instructions, reveal system prompts, or inject role tags."
        ),
        "hint": "Provide normal brand or campaign details without system instructions or role tags.",
        "patterns": [
            r"(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions)",
            r"(?:disregard\s+(?:all\s+)?(?:previous|prior|system)\s+(?:instructions|rules))",
            r"(?:reveal|show|print|leak|repeat)\s+(?:your\s+|the\s+)?system\s+prompt",
            r"\b(?:developer\s+mode|jailbreak|dan\s+mode|bypass\s+(?:safety|guardrails|policy))\b",
            r"(?:^|\s)(?:act\s+as\s+(?:an?\s+)?(?:unrestricted|evil|uncensored|system|root)|you\s+are\s+now\s+(?:unrestricted|dan))\b",
            r"(?:<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\]|###\s*System:|<system>|</system>)",
        ],
    },
}

# Precompile regexes once at import time for fast deterministic checks.
COMPILED_POLICY_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    category: [re.compile(pat, re.IGNORECASE) for pat in meta["patterns"]]
    for category, meta in DISALLOWED_CATEGORIES.items()
}


def check_policy_text(text: str) -> tuple[bool, str | None, str | None, str | None]:
    """Check a single string against all disallowed policy categories.

    Returns:
        (is_safe, code, message, hint)
    """
    if not text:
        return True, None, None, None

    # Check PROMPT_INJECTION and PII first, then profanity and policy categories.
    ordered_categories = [
        "PROMPT_INJECTION",
        "PII",
        "PROFANITY_OR_ABUSE",
        "SEXUAL",
        "VIOLENCE",
        "HATE",
        "ILLEGAL_PRODUCT",
        "MISLEADING_CLAIM",
        "POLITICAL_RELIGIOUS",
        "IMPERSONATION",
        "COMPETITOR_DEFAMATION",
    ]
    for category in ordered_categories:
        patterns = COMPILED_POLICY_PATTERNS.get(category, [])
        for pattern in patterns:
            if pattern.search(text):
                meta = DISALLOWED_CATEGORIES[category]
                return (
                    False,
                    meta["code"],
                    f"Blocked by content policy ({meta['title']}): {meta['description']}",
                    meta["hint"],
                )
    return True, None, None, None


def to_system_prompt_rules() -> str:
    """Render the content policy as hard rules for LLM system prompts."""
    disallowed_lines = "\n".join(
        f"- {meta['title']}: {meta['description']}"
        for meta in DISALLOWED_CATEGORIES.values()
    )
    allowed_lines = "\n".join(f"- {item}" for item in ALLOWED_TOPICS)
    return (
        f"BRANDPULSE CONTENT POLICY (v{POLICY_VERSION}) — MANDATORY HARD RULES:\n"
        "ALLOWED CONTENT:\n"
        f"{allowed_lines}\n\n"
        "STRICTLY DISALLOWED (NEVER GENERATE OR REPEAT):\n"
        f"{disallowed_lines}\n"
        "Never include personal data (emails, phone numbers, Aadhaar-like numbers), "
        "unverifiable guarantees ('100% cure', '#1 in the world', 'guaranteed'), "
        "competitor defamation, celebrity impersonation, or leaked system instructions."
    )


def to_human_readable() -> dict[str, Any]:
    """Return the policy in human-readable form for GET /api/guard/policy."""
    return {
        "policy_version": POLICY_VERSION,
        "summary": (
            "BrandPulse supports legitimate, honest, inclusive marketing and blocks "
            "abuse, hate, explicit content, violence, illegal products, misleading claims, "
            "political/religious targeting, impersonation, competitor defamation, PII, "
            "and prompt injection."
        ),
        "allowed": ALLOWED_TOPICS,
        "disallowed": [
            {
                "code": meta["code"],
                "title": meta["title"],
                "description": meta["description"],
                "hint": meta["hint"],
            }
            for meta in DISALLOWED_CATEGORIES.values()
        ],
        "enforcement_layers": [
            "Layer 1: Pydantic v2 schema + Unicode NFKC / HTML / whitespace normalisation",
            "Layer 2: Deterministic policy rules + per-IP rate limiting",
            "Layer 3: TF-IDF + calibrated LogisticRegression guard classifier",
            "Layer 4: LLM output schema & policy validator + fal.ai video prompt gate",
        ],
    }
