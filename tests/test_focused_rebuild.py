"""Tests for the focused rebuild: Section 4 fixes + Stage 1-5 Check 1 & Check 2."""

from __future__ import annotations

import csv
import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))
sys.path.insert(0, str(ROOT / "scripts"))


VALID_BRAND = {
    "name": "ChaiLab",
    "tone": "Friendly",
    "industry": "Food & Beverage",
    "audience": "College students and chai lovers in India",
    "description": "Small-batch spiced chai concentrate brewed fresh for busy mornings.",
    "hashtags": ["#ChaiLab", "#MasalaChai"],
    "competitors": [],
}


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("BRANDPULSE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    monkeypatch.setenv("PAUSED_FEATURES_ENABLED", "false")
    empty_gold = tmp_path / "gold"
    empty_gold.mkdir()
    monkeypatch.setenv("BRANDPULSE_GOLD_DIR", str(empty_gold))
    yield tmp_path


# ---------------------------------------------------------------------------
# Section 4.1: 27 hashtags on /api/generate does not return 422
# ---------------------------------------------------------------------------

def test_generate_trims_and_dedupes_27_hashtags(isolated_env):
    import api

    tags_27 = [f"#chai{i}" for i in range(25)] + ["#CHAI0", "#chai1"]
    assert len(tags_27) == 27

    mock_ideas = json.dumps([
        {
            "title": "Quick morning chai",
            "hook": "Tired of bland tea bags?",
            "concept": "3-step spiced chai concentrate pour over ice using #chai0.",
            "format": "Instagram Reel",
            "tone": "Friendly",
            "visual_direction": "Slow pour over ice in morning sunlight.",
            "caption": "Fresh masala chai in 30 seconds #chai0",
            "hashtags": ["#chai0", "#CHAI0", "#chai1", "#chailab", "#t1", "#t2", "#t3", "#t4", "#t5", "#t6", "#t7", "#t8"],
            "why_it_fits": "Fits busy students searching #chai0.",
            "source": "brand-plus-trends",
        }
    ])

    def fake_groq(system_prompt, user_prompt):
        if "QA verifier" in system_prompt:
            return json.dumps({"supported_by_evidence": True, "issues": []})
        return mock_ideas

    client = TestClient(api.app)
    with patch.object(api, "_call_groq", side_effect=fake_groq):
        resp = client.post(
            "/api/generate",
            json={
                "brand": VALID_BRAND,
                "trends": {
                    "data_mode": "limited",
                    "posts": [{"caption": "Spiced iced chai recipe", "hashtags": tags_27}],
                    "top_hashtags": ["#chai0"],
                },
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["ideas"]) == 1
    assert len(body["ideas"][0]["hashtags"]) <= 10
    assert len({h.lower() for h in body["ideas"][0]["hashtags"]}) == len(body["ideas"][0]["hashtags"])


# ---------------------------------------------------------------------------
# Section 4.2: Onboarding tone mapping -> full flow extract -> confirm -> save -> reopen
# ---------------------------------------------------------------------------

def test_onboarding_maps_unknown_tone_and_full_flow(isolated_env, monkeypatch):
    import api
    import onboarding
    from guardrails.schemas import ALLOWED_TONES

    monkeypatch.setattr(api, "BRAND_FILE", str(isolated_env / "brand_config.json"))

    dna = onboarding.extract_brand_dna(
        "ChaiLab",
        "Artisanal masala chai concentrate for busy mornings and students.",
        llm_fn=lambda s, u: json.dumps({
            "brand_name": "ChaiLab",
            "industry": "Food & Beverage",
            "tone": "Warm & Educational",
            "audience": "College students and young professionals",
            "hashtags": ["#ChaiLab"],
            "competitors": [],
        }),
    )
    for part in [t.strip() for t in dna["tone"].split(",")]:
        assert part in ALLOWED_TONES

    client = TestClient(api.app)
    r_ext = client.post("/api/onboarding/extract", json={"brand_name": "ChaiLab", "description": VALID_BRAND["description"]})
    assert r_ext.status_code == 200
    extracted = r_ext.json()["dna"]
    assert "allowed_tones" in r_ext.json()

    r_conf = client.post("/api/onboarding/confirm", json={
        "brand_name": "ChaiLab",
        "industry": extracted["industry"],
        "audience": extracted["audience"],
        "tone": "Warm & Educational",
        "description": VALID_BRAND["description"],
        "hashtags": ["#ChaiLab"],
        "competitors": [],
    })
    assert r_conf.status_code == 200
    confirmed_tone = r_conf.json()["profile"]["tone"]
    for part in [t.strip() for t in confirmed_tone.split(",")]:
        assert part in ALLOWED_TONES

    r_save = client.post("/api/brand", json={**VALID_BRAND, "tone": confirmed_tone})
    assert r_save.status_code == 200
    r_get = client.get("/api/brand")
    assert r_get.status_code == 200
    assert r_get.json()["tone"] == confirmed_tone


# ---------------------------------------------------------------------------
# Section 4.3: Login lockout per (account + IP) + larger IP ceiling + signup never blocked
# ---------------------------------------------------------------------------

def test_login_lockout_per_account_ip_and_signup_unblocked(isolated_env, monkeypatch):
    import api
    import auth

    monkeypatch.setenv("AUTH_LOCKOUT_ACCOUNT_IP_MAX", "3")
    monkeypatch.setenv("AUTH_LOCKOUT_IP_MAX", "6")
    auth.reset_auth_rate_limits()

    client = TestClient(api.app)
    # 3 failed logins on account A -> 4th is 429
    for _ in range(3):
        assert client.post("/api/auth/login", json={"email_or_username": "alice@example.com", "password": "wrong"}).status_code == 401
    assert client.post("/api/auth/login", json={"email_or_username": "alice@example.com", "password": "wrong"}).status_code == 429

    # Account B from same IP is NOT blocked yet (only 3/6 IP failures used)
    r_bob = client.post("/api/auth/login", json={"email_or_username": "bob@example.com", "password": "wrong"})
    assert r_bob.status_code == 401

    # Signup is NEVER blocked even after failures
    r_signup = client.post("/api/auth/signup", json={"email_or_username": "carol@example.com", "password": "Password1", "brand_name": "Carol Co"})
    assert r_signup.status_code == 200

    # Hitting larger IP ceiling (6 failures total across accounts) triggers 429 for new login
    client.post("/api/auth/login", json={"email_or_username": "dave@example.com", "password": "wrong"})
    client.post("/api/auth/login", json={"email_or_username": "eve@example.com", "password": "wrong"})
    assert client.post("/api/auth/login", json={"email_or_username": "frank@example.com", "password": "wrong"}).status_code == 429


# ---------------------------------------------------------------------------
# Section 4.5: Budget ledger namespaced by Apify user_id + get_trends budget check
# ---------------------------------------------------------------------------

def test_budget_ledger_namespaced_by_apify_user_id(isolated_env):
    import budget

    budget._USER_ID_CACHE.clear()

    def make_http(uid, spent):
        def fake_get(url, headers=None, timeout=10):
            resp = MagicMock()
            resp.ok = True
            resp.status_code = 200
            if url.endswith("/users/me"):
                resp.json.return_value = {"data": {"id": uid, "username": uid}}
            else:
                resp.json.return_value = {"data": {"current": {"monthlyUsageUsd": spent}, "monthlyUsageCycle": {"endAt": "2027-01-15T00:00:00Z"}}}
            return resp
        return fake_get

    b1 = budget.check_run_budget("tech_gadgets", token="tok_secret_1", http_get=make_http("acct_one", 1.5))
    assert b1["allowed"] is True
    budget.record_apify_run("tech_gadgets", items_returned=10, usage_total_usd=0.05, apify_user_id="acct_one")
    p1 = budget.get_ledger_path("acct_one")
    assert p1.exists()
    assert "tok_secret_1" not in p1.read_text(encoding="utf-8")

    # Switching account creates fresh separate ledger
    b2 = budget.check_run_budget("tech_gadgets", token="tok_secret_2", http_get=make_http("acct_two", 0.0))
    assert b2["allowed"] is True
    p2 = budget.get_ledger_path("acct_two")
    assert p2.exists() and p1 != p2
    assert json.loads(p2.read_text(encoding="utf-8"))["runs"] == []


def test_get_trends_blocks_when_budget_exhausted(isolated_env):
    import api
    import budget

    client = TestClient(api.app)
    with patch.object(budget, "check_run_budget", return_value={"allowed": False, "reason": "BUDGET EXHAUSTED"}):
        with patch.object(api, "_fetch_apify") as mock_fetch:
            resp = client.post("/api/trends", json=VALID_BRAND)
            mock_fetch.assert_not_called()
    assert resp.status_code == 200
    assert resp.json()["data_mode"] == "unavailable"
    assert "BUDGET EXHAUSTED" in resp.json().get("apify_error", "")


# ---------------------------------------------------------------------------
# Section 4.6: Weak gold set evaluation rules
# ---------------------------------------------------------------------------

def test_retrain_gold_ignores_empty_and_excludes_small_classes(isolated_env):
    import retrain

    gold_file = isolated_env / "gold" / "real_posts.csv"
    with gold_file.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "caption", "category", "format"])
        w.writeheader()
        for i in range(12):
            w.writerow({"id": f"e{i}", "caption": f"learn tip {i}", "category": "educational", "format": "tutorial"})
        for i in range(10):
            w.writerow({"id": f"p{i}", "caption": f"buy now {i}", "category": "promotional", "format": "other"})
        # Rare class < 10 rows
        for i in range(3):
            w.writerow({"id": f"r{i}", "caption": f"my story {i}", "category": "personal_story", "format": "unboxing"})
        # Empty label ignored
        w.writerow({"id": "empty1", "caption": "no label here", "category": "", "format": ""})

    xs, ys, stats = retrain._load_real_gold_with_stats("category", real_gold_path=gold_file)
    assert len(xs) == 25
    assert stats["empty_labels_ignored"] == 1

    class DummyPipe:
        def predict(self, texts):
            return ["educational"] * len(texts)

    ev = retrain._eval_pipeline(DummyPipe(), xs, ys, ("educational", "promotional", "personal_story"), min_class_rows=10)
    assert "educational" in ev["included_classes"]
    assert "promotional" in ev["included_classes"]
    assert "personal_story" in ev["excluded_classes"]
    assert ev["per_class"]["personal_story"]["f1"] is None
    assert "too few rows (n=3)" in ev["per_class"]["personal_story"]["status"]


# ---------------------------------------------------------------------------
# Stage 1 Collect: Check 1 quarantine + Check 2 batch sanity
# ---------------------------------------------------------------------------

def test_stage1_check1_quarantines_invalid_and_check2_flags_suspicious(isolated_env):
    from collector import collect_for_brand
    from quality_checks import get_quarantine_path
    from storage.store import BrandPulseStore

    st = BrandPulseStore(data_dir=isolated_env / "store")
    future_ts = (datetime.now(timezone.utc) + timedelta(days=5)).isoformat()
    past_ts = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()

    mixed_batch = [
        {"id": "ok1", "post_url": "https://instagram.com/p/ok1", "timestamp": past_ts, "caption": "Great #chai recipe", "hashtags": ["#chai"], "likes": 10},
        {"id": "", "post_url": "", "timestamp": past_ts, "caption": "Missing id", "hashtags": ["#chai"]},
        {"id": "bad_url", "post_url": "ftp://bad", "timestamp": past_ts, "caption": "Bad url", "hashtags": ["#chai"]},
        {"id": "future", "post_url": "https://instagram.com/p/f1", "timestamp": future_ts, "caption": "From future", "hashtags": ["#chai"]},
        {"id": "neg_likes", "post_url": "https://instagram.com/p/n1", "timestamp": past_ts, "caption": "Negative likes", "hashtags": ["#chai"], "likes": -5},
        {"id": "bad_cap", "post_url": "https://instagram.com/p/c1", "timestamp": past_ts, "caption": 12345, "hashtags": ["#chai"]},
    ]
    res = collect_for_brand(
        "b1", "ChaiLab", ["#chai"],
        fetch_fn=lambda _: (mixed_batch, None),
        store_instance=st,
        require_url=True,
    )
    assert res["valid_items"] == 1
    assert res["quarantined_count"] == 5
    q_path = get_quarantine_path("stage1_collect")
    assert q_path.exists()
    q_lines = [json.loads(l) for l in q_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(q_lines) == 5

    # Check 2: unrelated hashtag match share < 0.25 flags suspicious and blocks downstream
    unrelated = [
        {"id": f"u{i}", "post_url": f"https://instagram.com/p/u{i}", "timestamp": past_ts, "caption": "Random car photo", "hashtags": ["#cars"], "likes": 5}
        for i in range(4)
    ]
    res_susp = collect_for_brand(
        "b1", "ChaiLab", ["#chai"],
        fetch_fn=lambda _: (unrelated, None),
        store_instance=st,
        require_url=True,
    )
    assert res_susp["suspicious_run"] is True
    assert res_susp["status"] == "flagged_suspicious"
    assert res_susp["new_posts"] == 0


# ---------------------------------------------------------------------------
# Stage 2 Clean: Check 1 assertions + Check 2 idempotency & audit sample
# ---------------------------------------------------------------------------

def test_stage2_clean_assertions_idempotency_and_audit(isolated_env, monkeypatch):
    from preprocessing.cleaner import preprocess_batch
    from quality_checks import get_audit_sample_path, get_quarantine_path
    from storage.store import BrandPulseStore

    monkeypatch.setattr("preprocessing.cleaner.AUDIT_SAMPLE_RATE", 1.0)
    st = BrandPulseStore(data_dir=isolated_env / "store")
    raw = [
        {"id": "k1", "caption": "How to brew masala chai at home! https://example.com", "hashtags": ["#chai"]},
        {"id": "empty1", "caption": "https://only-url.com", "hashtags": []},
        {"id": "short1", "caption": "hi", "hashtags": []},
    ]
    res = preprocess_batch(raw, brand_id="b1", store_instance=st, audit_rng=random.Random(1))
    assert res["processed_count"] == 1
    assert res["dropped_count"] == 2
    assert res["idempotency_failures"] == 0
    assert res["processed_posts"][0]["language"] == "en"
    assert get_quarantine_path("stage2_clean").exists()
    assert get_audit_sample_path("stage2_clean").exists()


# ---------------------------------------------------------------------------
# Stage 3 Classify: safe_predict Check 1 & Check 2 (fallback, uncertain, 5% sample)
# ---------------------------------------------------------------------------

def test_stage3_safe_predict_fallback_uncertain_and_disagreement(isolated_env):
    from ml.safe_predict import get_safe_predict_summary, safe_predict

    class LowConfPipe:
        classes_ = np.array(["educational", "promotional", "entertainment"])
        def predict_proba(self, texts):
            return np.array([[0.45, 0.40, 0.15]])

    class HighConfPipe:
        classes_ = np.array(["educational", "promotional", "entertainment"])
        def predict_proba(self, texts):
            return np.array([[0.90, 0.05, 0.05]])

    # Low conf -> Groq fallback succeeds
    r1 = safe_predict("category", "buy our chai pack", LowConfPipe(), groq_fn=lambda t, x, a: "promotional")
    assert r1["label_source"] == "llm_fallback"
    assert r1["label"] == "promotional"
    assert r1["uncertain"] is False

    # Close margin -> Groq down -> keeps ML label with uncertain=True
    r2 = safe_predict("category", "maybe a tip or ad", LowConfPipe(), groq_fn=lambda t, x, a: None)
    assert r2["label_source"] == "ml_low_confidence"
    assert r2["label"] == "educational"
    assert r2["uncertain"] is True

    # Confident prediction sampled for disagreement (100% rate in test)
    r3 = safe_predict("category", "step by step guide", HighConfPipe(), sample_rate=1.0, groq_fn=lambda t, x, a: "entertainment")
    assert r3["label_source"] == "ml"
    assert r3["sampled_for_disagreement"] is True
    assert r3["disagreed"] is True

    stats = get_safe_predict_summary()["category"]
    assert stats["warning"] is True  # fallback rate > 30% and disagreement > 30%
    assert stats["disagreement_rate_pct"] == 100.0


# ---------------------------------------------------------------------------
# Stage 4 Trends: min evidence, confirmed vs emerging, no captions as sentiment
# ---------------------------------------------------------------------------

def test_stage4_trends_evidence_confirmation_and_no_caption_sentiment(isolated_env):
    from ml.trends import compute_topic_trends

    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    posts = []
    for i in range(6):
        posts.append({
            "post_id": f"p{i}",
            "caption": "Morning chai brewing tutorial",
            "hashtags": ["#chaitips"],
            "username": f"author_{i % 4}",
            "post_url": f"https://instagram.com/p/p{i}",
            "likes": 50,
            "published_at": (now - timedelta(days=i % 3)).isoformat(),
        })
    # Add 2 posts for rare tag (should NOT appear in hashtag_trends)
    for i in range(2):
        posts.append({
            "post_id": f"r{i}",
            "caption": "Rare tag post",
            "hashtags": ["#raretag"],
            "username": f"rare_{i}",
            "likes": 10,
            "published_at": (now - timedelta(hours=2)).isoformat(),
        })

    res = compute_topic_trends(posts=posts, comments=[], domain_or_brand="food_beverage", window="7d", now=now)
    assert res["check1_recompute_ok"] is True
    ht_labels = [h["label"] for h in res["hashtag_trends"]]
    assert "#chaitips" in ht_labels
    assert "#raretag" not in ht_labels
    chai_trend = next(h for h in res["hashtag_trends"] if h["label"] == "#chaitips")
    assert chai_trend["confirmed_status"] == "confirmed"  # spans 3 days
    assert chai_trend["evidence"]["distinct_authors"] >= 3
    assert len(chai_trend["evidence"]["example_urls"]) == 3
    # No real comments -> sentiment must be unavailable, NEVER captions
    for t in res["topics"]:
        assert t["sentiment"] == "unavailable"
        assert "no real comments" in t["sentiment_note"]


# ---------------------------------------------------------------------------
# Stage 5 Ideas: Check 2 fails twice -> deterministic fallback skeleton
# ---------------------------------------------------------------------------

def test_stage5_ideas_fallback_on_double_verifier_failure(isolated_env):
    import api

    bad_verifier_calls = {"n": 0}

    def fake_groq(system_prompt, user_prompt):
        if "QA verifier" in system_prompt:
            bad_verifier_calls["n"] += 1
            return json.dumps({"supported_by_evidence": False, "issues": ["fabricated stat"]})
        return json.dumps([
            {
                "title": "Idea",
                "hook": "Hook #chaitips",
                "concept": "Concept #chaitips",
                "format": "Reel",
                "tone": "Friendly",
                "visual_direction": "Close up shot",
                "caption": "Caption #chaitips",
                "hashtags": ["#chaitips"],
                "why_it_fits": "Fits #chaitips",
                "source": "brand-plus-trends",
            }
        ])

    client = TestClient(api.app)
    with patch.object(api, "_call_groq", side_effect=fake_groq):
        resp = client.post(
            "/api/generate",
            json={
                "brand": VALID_BRAND,
                "trends": {"data_mode": "limited", "top_hashtags": ["#chaitips"], "posts": []},
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert bad_verifier_calls["n"] == 2
    assert body["generation_mode"] == "fallback"
    assert body["ideas"][0]["generation_mode"] == "fallback"


# ---------------------------------------------------------------------------
# Full mocked E2E 5-stage story + paused routes hidden from OpenAPI
# ---------------------------------------------------------------------------

def test_paused_routes_hidden_when_flag_false():
    import api

    paths = set(api.app.openapi()["paths"].keys())
    assert "/api/competitors/discover" not in paths
    assert "/api/intelligence/plan" not in paths
    assert "/api/model/weights" not in paths
    assert "/api/brand" in paths
    assert "/api/trends" in paths
    assert "/api/generate" in paths
    assert "/api/admin/pipeline/overview" in paths
