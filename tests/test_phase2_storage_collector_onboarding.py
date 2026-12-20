"""Tests for Phase 2: storage, preprocessing, dedup, collector failures, guard credibility, and 30 onboarding cases."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))

import api  # noqa: E402
from collector import collect_for_brand  # noqa: E402
from guardrails.rules import rate_limiter  # noqa: E402
from guardrails.train_guard_model import HAND_WRITTEN_EVAL_SET, build_guard_dataset  # noqa: E402
from onboarding import ONBOARDING_INDUSTRIES, extract_brand_dna  # noqa: E402
from preprocessing.cleaner import (  # noqa: E402
    MODEL_VERSION,
    RULES_VERSION,
    clean_caption,
    compute_post_id,
    preprocess_batch,
    strip_urls,
)
from storage.store import COLLECTIONS, BrandPulseStore  # noqa: E402

client = TestClient(api.app)


@pytest.fixture(autouse=True)
def _reset_rl():
    rate_limiter.reset()
    yield
    rate_limiter.reset()


# ---------------------------------------------------------------------------
# 1. Storage & Preprocessing Tests
# ---------------------------------------------------------------------------

def test_storage_supports_all_10_collections_and_status(tmp_path: Path):
    st = BrandPulseStore(data_dir=tmp_path, mongodb_uri="")
    assert st.backend_name == "json"
    for col in COLLECTIONS:
        st.insert_one(col, {"brand_id": "brand_test", "sample": True})
    status = st.get_data_status(brand_id="brand_test")
    assert status["backend"] == "json"
    assert all(status["collections"][c] >= 1 for c in COLLECTIONS if c != "users")


def test_preprocessing_cleaning_and_incremental_versioning(tmp_path: Path):
    st = BrandPulseStore(data_dir=tmp_path, mongodb_uri="")
    raw = [
        {
            "id": "101",
            "username": "@AetherSkin",
            "caption": "  <b>Fresh</b>\u200b botanical glow! https://example.com/offer #CleanSkincare  ",
            "hashtags": ["CleanSkincare"],
            "likes": 120,
            "comments": 10,
            "shares": 3,
            "timestamp": "2026-12-10T10:00:00Z",
        }
    ]
    cleaned = clean_caption(raw[0]["caption"])
    assert "<b>" not in cleaned
    assert "\u200b" not in cleaned
    assert "https://example.com" not in strip_urls(cleaned)

    # First run processes 1 record
    res1 = preprocess_batch(raw, brand_id="brand_aether", store_instance=st)
    assert res1["processed_count"] == 1
    assert res1["skipped_unchanged"] == 0

    # Second run with same data and versions skips unchanged record
    res2 = preprocess_batch(raw, brand_id="brand_aether", store_instance=st)
    assert res2["processed_count"] == 0
    assert res2["skipped_unchanged"] == 1

    # Bumping rules_version or model_version triggers reprocessing
    res3 = preprocess_batch(raw, brand_id="brand_aether", store_instance=st, rules_version="1.0.1")
    assert res3["processed_count"] == 1
    res4 = preprocess_batch(raw, brand_id="brand_aether", store_instance=st, rules_version="1.0.1", model_version="2.0.0")
    assert res4["processed_count"] == 1


# ---------------------------------------------------------------------------
# 2. Collector Deduplication & Failure Handling Tests
# ---------------------------------------------------------------------------

def test_collector_dedup_snapshots_and_updates(tmp_path: Path):
    st = BrandPulseStore(data_dir=tmp_path, mongodb_uri="")
    posts_batch_1 = [
        {"shortCode": "ABC123", "username": "creator1", "caption": "Hydration test #Skincare", "likes": 50, "timestamp": "2026-12-12T08:00:00Z"},
        {"shortCode": "XYZ789", "username": "creator2", "caption": "Sunscreen test #SPF", "likes": 80, "timestamp": "2026-12-13T08:00:00Z"},
    ]
    r1 = collect_for_brand("brand_1", "BrandOne", ["#Skincare"], fetch_fn=lambda _: (posts_batch_1, None), store_instance=st)
    assert r1["new_posts"] == 2
    assert r1["snapshots_added"] == 2

    # Same posts again -> deduped, but new snapshots recorded
    r2 = collect_for_brand("brand_1", "BrandOne", ["#Skincare"], fetch_fn=lambda _: (posts_batch_1, None), store_instance=st)
    assert r2["new_posts"] == 0
    assert r2["deduped_skipped"] == 2
    assert st.count("raw_posts", {"brand_id": "brand_1"}) == 2
    assert st.count("snapshots", {"brand_id": "brand_1"}) == 4

    # Updated engagement on ABC123 -> detected as updated_posts
    posts_batch_2 = [
        {"shortCode": "ABC123", "username": "creator1", "caption": "Hydration test #Skincare", "likes": 95, "timestamp": "2026-12-12T08:00:00Z"},
    ]
    r3 = collect_for_brand("brand_1", "BrandOne", ["#Skincare"], fetch_fn=lambda _: (posts_batch_2, None), store_instance=st)
    assert r3["updated_posts"] == 1
    assert compute_post_id(posts_batch_2[0]) == "ig_ABC123"


def test_collector_retries_on_rate_limit_and_handles_exceptions(tmp_path: Path):
    st = BrandPulseStore(data_dir=tmp_path, mongodb_uri="")
    attempts = {"count": 0}

    def flaky_fetch(_tags):
        attempts["count"] += 1
        if attempts["count"] == 1:
            return [], "HTTP 429 rate limit exceeded"
        return [{"shortCode": "OK1", "caption": "Recovered post", "likes": 12}], None

    res = collect_for_brand(
        "brand_flaky",
        "FlakyBrand",
        ["#Test"],
        fetch_fn=flaky_fetch,
        store_instance=st,
        max_retries=2,
        backoff_seconds=0.01,
    )
    assert attempts["count"] == 2
    assert res["status"] == "ok"
    assert res["new_posts"] == 1

    def crashing_fetch(_tags):
        raise RuntimeError("Apify network unreachable")

    res_err = collect_for_brand(
        "brand_crash",
        "CrashBrand",
        ["#Test"],
        fetch_fn=crashing_fetch,
        store_instance=st,
        max_retries=1,
        backoff_seconds=0.01,
    )
    assert res_err["status"] == "error"
    assert "Apify network unreachable" in (res_err["error"] or "")


# ---------------------------------------------------------------------------
# 3. Guard Credibility Tests (No Duplicates + Independent Hand-Written Set)
# ---------------------------------------------------------------------------

def test_guard_dataset_has_no_duplicates_and_independent_eval_set():
    texts, labels = build_guard_dataset(seed=42)
    assert len(texts) == len(labels)
    assert len(texts) == len(set(t.strip().lower() for t in texts))
    assert len(HAND_WRITTEN_EVAL_SET) >= 20


# ---------------------------------------------------------------------------
# 4. Onboarding Extraction Tests (30 Labelled Brand Descriptions)
# ---------------------------------------------------------------------------

LABELLED_ONBOARDING_DESCRIPTIONS: list[tuple[str, str, str]] = [
    ("Aether Skin", "Botanical vitamin C serum and mineral sunscreen SPF 50 for humid climates.", "Beauty & Skincare"),
    ("Kaya Glow", "Ayurvedic hair oil, gentle cleanser, and hydrating moisturizer for sensitive skin.", "Beauty & Skincare"),
    ("Velvet Lip", "Cruelty-free matte lipsticks and clean beauty makeup essentials for Gen-Z.", "Beauty & Skincare"),
    ("Pure Dew", "Niacinamide face serum and barrier repair beauty cream with zero fragrance.", "Beauty & Skincare"),
    ("Samsung", "Flagship smartphone with Nightography camera, smartwatch, and AI earbuds.", "Tech & Gadgets"),
    ("VoltAudio", "Wireless noise-cancelling headphones, fast charger, and portable speaker gadgets.", "Tech & Gadgets"),
    ("CloudDesk", "SaaS productivity software app and AI meeting assistant for remote tech teams.", "Tech & Gadgets"),
    ("PixelCam", "Compact action camera electronics and smart home security gadgets.", "Tech & Gadgets"),
    ("Urban Loom", "Handwoven linen shirts, breathable kurtas, and sustainable denim clothing.", "Fashion & Apparel"),
    ("StrideWear", "Lightweight everyday sneakers, streetwear hoodies, and travel apparel.", "Fashion & Apparel"),
    ("Kala Silk", "Artisan handloom saree and festive ethnic wardrobe crafted by weavers.", "Fashion & Apparel"),
    ("DenimLab", "Recycled cotton jeans, tailored trousers, and minimalist capsule fashion.", "Fashion & Apparel"),
    ("Brew & Bean", "Single-origin Arabica coffee roastery and cold brew beverage bottles.", "Food & Beverage"),
    ("CrustCraft", "Artisan sourdough bakery delivering fresh multigrain bread and granola.", "Food & Beverage"),
    ("ChaiTales", "Organic masala tea blends, herbal green tea, and healthy roasted snacks.", "Food & Beverage"),
    ("NutriBar", "Plant-based protein bar and dark chocolate clean food snacks.", "Food & Beverage"),
    ("PulseFit", "Home yoga mats, resistance bands, and guided strength workout programs.", "Fitness & Wellness"),
    ("RecoverPro", "Whey protein supplement, electrolytes, and athletic sleep recovery wellness.", "Fitness & Wellness"),
    ("ZenFlow", "Daily meditation studio, pilates classes, and mindful wellness coaching.", "Fitness & Wellness"),
    ("RunClub", "Marathon running gear, endurance nutrition, and weekend fitness community.", "Fitness & Wellness"),
    ("SkillBridge", "Live cohort bootcamp teaching data analytics and coding to college students.", "Education"),
    ("ExamPrep", "Online tutoring academy with step-by-step exam mock tests and curriculum.", "Education"),
    ("DesignSchool", "Interactive UX workshop and portfolio mentorship for upskilling learners.", "Education"),
    ("TerraHome", "Handcrafted ceramic planters, bamboo organizers, and cozy home decor.", "Home & Lifestyle"),
    ("ScentedNest", "Soy wax aroma candles, organic cotton bedding, and minimalist living accents.", "Home & Lifestyle"),
    ("KitchenCraft", "Cast-iron cookware, wooden serving boards, and everyday kitchenware.", "Home & Lifestyle"),
    ("FinEase", "Zero-fee UPI budgeting app, mutual fund investing, and personal wealth tools.", "Finance & Retail"),
    ("ShieldPay", "Instant digital insurance, credit score tracking, and small business payment fintech.", "Finance & Retail"),
    ("PetPals", "Custom dog collars, veterinary grooming kits, and pet adoption community.", "Other"),
    ("AstroTours", "Guided stargazing desert expeditions and telescope night-sky camps.", "Other"),
]


def test_onboarding_has_9_categories_including_other():
    assert len(ONBOARDING_INDUSTRIES) == 9
    assert "Other" in ONBOARDING_INDUSTRIES


@pytest.mark.parametrize("brand_name,description,expected_industry", LABELLED_ONBOARDING_DESCRIPTIONS)
def test_onboarding_30_labelled_descriptions(brand_name, description, expected_industry):
    dna = extract_brand_dna(brand_name=brand_name, description=description, llm_fn=None)
    assert dna["industry"] == expected_industry
    assert dna["brand_name"] == brand_name
    assert dna["subcategory"]
    assert dna["products"]
    assert dna["audience"]
    assert dna["market"]
    assert dna["niche"]
    assert dna["tone"]
    assert dna["goals"]


def test_onboarding_and_data_status_endpoints(monkeypatch):
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    r_ext = client.post(
        "/api/onboarding/extract",
        json={
            "brand_name": "Samsung",
            "description": "Flagship smartphone lineup with low-light Nightography camera and wireless earbuds.",
        },
    )
    assert r_ext.status_code == 200
    body = r_ext.json()
    assert len(body["industries"]) == 9
    assert body["dna"]["industry"] == "Tech & Gadgets"

    r_status = client.get("/api/data/status")
    assert r_status.status_code == 200
    st = r_status.json()
    assert st["backend"] in {"json", "mongodb"}
    assert "collections" in st
    assert "scheduler" in st
