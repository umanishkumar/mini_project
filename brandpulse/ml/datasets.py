"""Datasets for Sentiment (English + Hinglish), Content Category, and Content Format across 5 domains."""

from __future__ import annotations

import random
from typing import Any

DOMAINS = (
    "tech_gadgets",
    "beauty_skincare",
    "fashion_apparel",
    "food_beverage",
    "fitness_wellness",
)

SENTIMENT_CLASSES = ("positive", "negative", "neutral")
CATEGORY_CLASSES = ("educational", "promotional", "entertainment", "opinion_review", "personal_story")
FORMAT_CLASSES = (
    "unboxing",
    "tutorial",
    "comparison",
    "demonstration",
    "talking_head_review",
    "reaction",
    "vlog_storytelling",
    "other",
)


def _domain_nouns(domain: str) -> list[str]:
    mapping = {
        "tech_gadgets": ["budget smartphone", "gaming laptop", "wireless earbuds", "AMOLED smartwatch", "mechanical keyboard"],
        "beauty_skincare": ["vitamin C serum", "mineral sunscreen", "haircare oil", "matte lip tint", "barrier moisturizer"],
        "fashion_apparel": ["oversized streetwear tee", "festive cotton kurta", "thrift denim jacket", "handloom saree", "everyday sneakers"],
        "food_beverage": ["sourdough bread", "cold brew coffee", "high-protein paneer bowl", "street chaat", "masala tea blend"],
        "fitness_wellness": ["home yoga mat", "strength training split", "whey protein shake", "resistance bands", "morning mobility flow"],
    }
    return mapping.get(domain, ["everyday product"])


def build_sentiment_dataset(
    n_train: int = 1500,
    n_gold: int = 300,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate disjoint train and gold comment datasets with English and Hinglish examples."""
    rng = random.Random(seed)

    pos_en = [
        "Loved this {item}, works super smoothly in daily use!",
        "Best {item} I bought this year, totally worth every rupee.",
        "Amazing quality and fast results with this {item}.",
        "So helpful! Tried the {item} tip today and it worked.",
        "Clean design and great value on this {item}.",
    ]
    pos_hi = [
        "Bahut badhiya {item} hai, ekdum mast kaam karta hai!",
        "Bhai ye {item} toh kamaal ka nikla, full paisa vasool.",
        "Shandaar {item} review, mujhe bahut pasand aaya.",
        "Ekdum zabardast quality hai is {item} ki, dil khush ho gaya.",
        "Badiya {item} hai yaar, daily use ke liye best.",
    ]
    neg_en = [
        "Disappointed with this {item}, total waste of money.",
        "Terrible battery and cheap build on this {item}.",
        "Does not work as shown, stopped working in two days for {item}.",
        "Overpriced {item} with zero improvement, avoid buying.",
        "Worst {item} experience ever, very poor quality.",
    ]
    neg_hi = [
        "Ekdum bekaar {item} hai, paise barbaad ho gaye.",
        "Bahut ghatiya quality hai is {item} ki, bilkul mat lena.",
        "Bakwas {item}, do din mein hi kharab ho gaya.",
        "Koi faida nahi is {item} ka, sirf hype hai bhai.",
        "Bilkul faltu {item} hai, time aur paisa dono waste.",
    ]
    neu_en = [
        "What is the price of this {item} in India right now?",
        "Does this {item} come with a warranty or replacement?",
        "Where can I find the link for the {item} shown here?",
        "Watching this {item} breakdown before deciding to buy.",
        "Is the {item} available in smaller sizes too?",
    ]
    neu_hi = [
        "Bhai is {item} ka price kitna hai abhi?",
        "Ye {item} kahan se order kar sakte hain online?",
        "Is {item} ka link comment mein de do please.",
        "Kya ye {item} beginners ke liye theek rahega?",
        "Is {item} ki delivery kitne din mein hoti hai?",
    ]

    # Gold uses distinct phrasing templates to avoid overlap with training templates
    gold_pos_en = [
        "Honestly impressed by how reliable this {item} feels every morning.",
        "Big fan of this {item}, exceeded all my expectations.",
    ]
    gold_pos_hi = [
        "Sach mein bahut accha {item} hai, roz use karne mein maza aata hai.",
        "Kafi solid {item} laga mujhe, definitely recommend karunga.",
    ]
    gold_neg_en = [
        "Regret buying this {item}, quality feels flimsy and unreliable.",
        "Nothing special about this {item}, returned it the same week.",
    ]
    gold_neg_hi = [
        "Mujhe toh ye {item} bilkul pasand nahi aaya, kaafi weak performance hai.",
        "Itna mehnga {item} aur result zero, bilkul maza nahi aaya.",
    ]
    gold_neu_en = [
        "Could you share the exact model name of that {item}?",
        "Checking how this {item} compares to last year's version.",
    ]
    gold_neu_hi = [
        "Iska exact model aur price details bata sakte ho kya?",
        "Ye {item} offline store mein bhi milta hai kya?",
    ]

    def _sample_rows(count: int, is_gold: bool) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx in range(count):
            domain = DOMAINS[idx % len(DOMAINS)]
            item = rng.choice(_domain_nouns(domain))
            lang = "hinglish" if idx % 2 == 1 else "english"
            label = SENTIMENT_CLASSES[idx % 3]
            if is_gold:
                pool = {
                    ("positive", "english"): gold_pos_en,
                    ("positive", "hinglish"): gold_pos_hi,
                    ("negative", "english"): gold_neg_en,
                    ("negative", "hinglish"): gold_neg_hi,
                    ("neutral", "english"): gold_neu_en,
                    ("neutral", "hinglish"): gold_neu_hi,
                }[(label, lang)]
            else:
                pool = {
                    ("positive", "english"): pos_en,
                    ("positive", "hinglish"): pos_hi,
                    ("negative", "english"): neg_en,
                    ("negative", "hinglish"): neg_hi,
                    ("neutral", "english"): neu_en,
                    ("neutral", "hinglish"): neu_hi,
                }[(label, lang)]
            text = rng.choice(pool).format(item=item)
            rows.append(
                {
                    "text": f"{text} ({domain.replace('_', ' ')} #{idx})" if not is_gold else text,
                    "label": label,
                    "language": lang,
                    "domain": domain,
                }
            )
        rng.shuffle(rows)
        return rows

    return _sample_rows(n_train, is_gold=False), _sample_rows(n_gold, is_gold=True)


def build_post_datasets(
    n_train: int = 1500,
    n_gold: int = 300,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate disjoint train and gold post datasets for Category (purpose) and Format (presentation)."""
    rng = random.Random(seed)

    cat_train_templates = {
        "educational": [
            "3 step guide to choosing the right {item} for beginners.",
            "How to use {item} properly without common mistakes.",
            "Everything you need to know about {item} explained simply.",
        ],
        "promotional": [
            "Limited festive offer on our new {item} collection, shop now.",
            "Get 20% off your first {item} bundle this weekend only.",
            "Launch day is live: grab the new {item} before stock runs out.",
        ],
        "entertainment": [
            "POV when your friend borrows your {item} and never returns it.",
            "Relatable meme every {item} lover will understand immediately.",
            "Wait for the funny plot twist at the end with this {item}.",
        ],
        "opinion_review": [
            "Honest 30-day review: is this {item} actually worth the hype?",
            "Pros and cons after testing {item} every single day.",
            "My unfiltered verdict on the new {item} vs older models.",
        ],
        "personal_story": [
            "How switching to {item} changed my morning routine over 6 months.",
            "Behind the scenes of why we built our {item} from scratch.",
            "My personal journey learning with {item} after failing twice.",
        ],
    }

    cat_gold_templates = {
        "educational": [
            "Checklist of five rules before buying {item}.",
            "Quick science breakdown: why {item} works better at night.",
            "Avoid these rookie errors when picking {item}.",
        ],
        "promotional": [
            "Flash sale live until midnight: save big on {item}.",
            "Early access code unlocked for our {item} drop.",
            "Restock alert: order your {item} pack today.",
        ],
        "entertainment": [
            "Tag someone who is obsessed with {item} like this.",
            "That awkward moment when {item} disappears from your bag.",
            "Comedy sketch about buying way too much {item}.",
        ],
        "opinion_review": [
            "Does {item} justify the price tag? Full breakdown.",
            "Two thumbs up or skip? Testing {item} for a month.",
            "Rating {item} out of ten after real daily wear.",
        ],
        "personal_story": [
            "From zero confidence to launching our own {item} line.",
            "What nobody tells you about creating {item} in India.",
            "Real talk: why I almost quit working on {item}.",
        ],
    }

    fmt_train_templates = {
        "unboxing": [
            "First look unboxing {item} straight out of the box and accessories check.",
            "What is inside the package? Full {item} unboxing experience.",
        ],
        "tutorial": [
            "Step-by-step tutorial on how to set up and master {item}.",
            "Beginner tutorial: follow these three steps for {item}.",
        ],
        "comparison": [
            "Side-by-side comparison: budget {item} vs flagship {item}.",
            "Comparing two popular {item} options head to head.",
        ],
        "demonstration": [
            "Live real-world demonstration testing {item} performance outdoors.",
            "Close-up demo showing how {item} works in real time.",
        ],
        "talking_head_review": [
            "Sitting down to share my honest talking-head review of {item}.",
            "Direct to camera verdict after two weeks with {item}.",
        ],
        "reaction": [
            "Reacting to viral {item} trends and testing if they are real.",
            "My live reaction trying this trending {item} for the first time.",
        ],
        "vlog_storytelling": [
            "Day in my life vlog featuring {item} from morning to night.",
            "Weekend storytelling vlog bringing {item} along on my trip.",
        ],
        "other": [
            "Quick photo carousel update about {item} availability.",
            "Community announcement and Q&A thread on {item}.",
        ],
    }

    fmt_gold_templates = {
        "unboxing": [
            "Opening the sealed parcel to inspect {item} build quality.",
            "Unwrapping the newly delivered {item} kit on camera.",
        ],
        "tutorial": [
            "Walkthrough lesson covering essential {item} techniques.",
            "Easy instructional clip for getting started with {item}.",
        ],
        "comparison": [
            "Putting affordable {item} against premium {item} in a duel.",
            "Which {item} wins? Detailed versus test.",
        ],
        "demonstration": [
            "Hands-on trial showing {item} results under bright light.",
            "Watch {item} in action during a stress test.",
        ],
        "talking_head_review": [
            "Face-to-camera thoughts after living with {item}.",
            "Spoken commentary and final score for {item}.",
        ],
        "reaction": [
            "First impression gasp seeing this viral {item} hack.",
            "Watch my surprised face trying {item} live.",
        ],
        "vlog_storytelling": [
            "Follow me through a busy Tuesday carrying {item}.",
            "Mini travel diary documenting {item} on the road.",
        ],
        "other": [
            "Pinned poll asking followers about {item} colors.",
            "Static graphic notice regarding {item} shipping.",
        ],
    }

    media_types = {
        "unboxing": "REEL",
        "tutorial": "CAROUSEL",
        "comparison": "REEL",
        "demonstration": "REEL",
        "talking_head_review": "VIDEO",
        "reaction": "REEL",
        "vlog_storytelling": "VIDEO",
        "other": "IMAGE",
    }

    def _build(count: int, is_gold: bool) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        c_map = cat_gold_templates if is_gold else cat_train_templates
        f_map = fmt_gold_templates if is_gold else fmt_train_templates
        for idx in range(count):
            domain = DOMAINS[idx % len(DOMAINS)]
            item = rng.choice(_domain_nouns(domain))
            cat = CATEGORY_CLASSES[idx % len(CATEGORY_CLASSES)]
            fmt = FORMAT_CLASSES[(idx * 3 + (1 if is_gold else 0)) % len(FORMAT_CLASSES)]

            c_tmpl = rng.choice(c_map[cat])
            f_tmpl = rng.choice(f_map[fmt])
            # Combine purpose + presentation cues cleanly
            caption = f"{f_tmpl.format(item=item)} {c_tmpl.format(item=item)}"
            if not is_gold:
                caption = f"{caption} [{domain}]"
            rows.append(
                {
                    "text": caption,
                    "media_type": media_types[fmt],
                    "category": cat,
                    "format": fmt,
                    "domain": domain,
                }
            )
        rng.shuffle(rows)
        return rows

    return _build(n_train, is_gold=False), _build(n_gold, is_gold=True)


def build_warm_start_sentiment_dataset(n: int = 600, seed: int = 99) -> list[dict[str, Any]]:
    """Simulate legacy/warm-start public sentiment data (TweetEval / Hinglish) for ablation (a)."""
    rng = random.Random(seed)
    templates = {
        "positive": [
            "So happy with how today went, awesome vibes!",
            "Great experience overall, really enjoyed it.",
            "Bahut sahi laga mujhe, maza aa gaya!",
        ],
        "negative": [
            "Terrible service, completely ruined my evening.",
            "Worst update ever, nothing works anymore.",
            "Ekdum bekaar experience raha, bilkul pasand nahi aaya.",
        ],
        "neutral": [
            "Just saw the announcement on the news feed.",
            "Does anyone know what time the event starts?",
            "Ye kab release hone wala hai?",
        ],
    }
    rows: list[dict[str, Any]] = []
    for i in range(n):
        lbl = SENTIMENT_CLASSES[i % len(SENTIMENT_CLASSES)]
        rows.append({"text": rng.choice(templates[lbl]), "label": lbl, "source": "warm_start"})
    rng.shuffle(rows)
    return rows


def build_warm_start_category_dataset(n: int = 600, seed: int = 99) -> list[dict[str, Any]]:
    """Simulate legacy/warm-start public topic/purpose data for ablation (a)."""
    rng = random.Random(seed)
    templates = {
        "educational": ["Quick guide on how to improve daily productivity.", "3 tips everyone should learn."],
        "promotional": ["Big weekend sale live now, grab 20% off!", "New launch available on our store."],
        "entertainment": ["When Monday hits harder than expected lol.", "Funny POV from the office today."],
        "opinion_review": ["Honest thoughts after trying this for a week.", "My verdict: pros and cons."],
        "personal_story": ["My journey over the last year and what changed.", "Personal story from behind the scenes."],
    }
    rows: list[dict[str, Any]] = []
    for i in range(n):
        cat = CATEGORY_CLASSES[i % len(CATEGORY_CLASSES)]
        rows.append({"text": rng.choice(templates[cat]), "category": cat, "source": "warm_start"})
    rng.shuffle(rows)
    return rows
