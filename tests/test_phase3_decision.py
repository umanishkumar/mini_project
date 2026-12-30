"""Phase 3 Decision Layer Tests: Opportunity Signals, Preference Lifecycle, Recommendations, Offline Replay."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))

import api  # noqa: E402
from ml.critic import critique_ideas  # noqa: E402
from ml.evaluation import compute_ndcg_at_k, evaluate_offline_replay  # noqa: E402
from ml.opportunity import score_opportunities  # noqa: E402
from ml.preferences import (  # noqa: E402
    get_preferences,
    record_preference_signal,
    reset_preferences,
    update_preferences,
)

client = TestClient(api.app)


@pytest.fixture(autouse=True)
def _disable_auth_for_legacy_phase3_tests(monkeypatch):
    monkeypatch.setenv("AUTH_REQUIRED", "false")


def test_opportunity_score_includes_sentiment_interest_preference_and_explanations():
    topics = [
        {
            "topic_id": "t1",
            "label": "Sunscreen & Barrier Care",
            "keywords": ["sunscreen", "spf", "barrier"],
            "post_count": 10,
            "competitor_share": 0.2,
            "brand_share": 0.0,
            "sentiment": "positive",
            "sentiment_score": 0.7,
            "centroid_text": "mineral sunscreen spf 50 barrier care",
            "posts": [
                {"caption": "mineral sunscreen test", "likes": 100, "comments": 35, "shares": 12},
                {"caption": "spf 50 barrier review", "likes": 120, "comments": 40, "shares": 15},
            ],
        }
    ]
    brand = {
        "name": "Aether Skin",
        "industry": "Beauty & Skincare",
        "tone": "Bold",
        "audience": "Gen-Z",
        "description": "Botanical mineral sunscreen and barrier serum.",
        "hashtags": ["#sunscreen"],
    }
    pref_profile = {"preferences": {"topics": {"value": ["sunscreen"], "status": "confirmed"}}}
    res = score_opportunities(topics, brand, preference_profile=pref_profile)
    opp = res["opportunities"][0]
    assert 0.0 <= opp["opportunity"] <= 1.0
    assert 0.0 <= opp["sentiment_signal"] <= 1.0
    assert 0.0 <= opp["audience_interest"] <= 1.0
    assert opp["preference_signal"] > 0.5
    assert "score_explanations" in opp
    for k in ("momentum", "fit", "whitespace", "sentiment", "audience_interest", "preference_signal", "opportunity"):
        assert k in opp["score_explanations"]


@pytest.mark.skip(reason="paused feature")
def test_preference_profile_lifecycle_and_endpoints(tmp_path: Path):
    pf = tmp_path / "prefs.json"
    bid = "brand_pref_test"

    # 1. Single signal NEVER becomes permanent -> stays temporary
    p1 = record_preference_signal(bid, "approve", {"tone": "Playful", "topics": ["sunscreen"]}, pref_file=pf)
    assert p1["preferences"]["tone"]["status"] == "temporary"
    assert p1["preferences"]["topics"]["status"] == "temporary"

    # 2. Authorised performance -> inferred
    p_inf = record_preference_signal(bid, "authorised_performance", {"length": "30s"}, pref_file=pf)
    assert p_inf["preferences"]["length"]["status"] == "inferred"

    # 3. Repeated consistent signals (3x) -> promoted to repeated
    record_preference_signal(bid, "save", {"tone": "Playful"}, pref_file=pf)
    p3 = record_preference_signal(bid, "repeated_topic_selection", {"tone": "Playful"}, pref_file=pf)
    assert p3["preferences"]["tone"]["status"] == "repeated"

    # 4. Explicit user confirmation -> confirmed
    p_conf = update_preferences(bid, {"humour": "Light witty"}, confirm=True, pref_file=pf)
    assert p_conf["preferences"]["humour"]["status"] == "confirmed"

    # 5. Reset restores clean defaults
    p_reset = reset_preferences(bid, pref_file=pf)
    assert p_reset["preferences"]["tone"]["value"] == ""
    assert p_reset["preferences"]["tone"]["status"] == "temporary"

    # API endpoints
    assert client.get(f"/api/preferences/{bid}").status_code == 200
    r_sig = client.post(
        f"/api/preferences/{bid}/signal",
        json={"signal_type": "approve", "updates": {"formats": ["tutorial"]}, "confirm": False},
    )
    assert r_sig.status_code == 200
    assert r_sig.json()["preferences"]["formats"]["status"] == "temporary"

    r_edit = client.put(f"/api/preferences/{bid}", json={"preferences": {"tone": "Bold"}, "confirm": True})
    assert r_edit.status_code == 200
    assert r_edit.json()["preferences"]["tone"]["status"] == "confirmed"

    r_rst = client.post(f"/api/preferences/{bid}/reset")
    assert r_rst.status_code == 200
    assert r_rst.json()["preferences"]["tone"]["value"] == ""


def test_recommendations_include_all_required_fields_and_mmr():
    ideas = [
        {
            "title": "SPF Daylight Test",
            "hook": "Does mineral sunscreen leave zero white cast?",
            "concept": "Side-by-side daylight test on skin.",
            "caption": "Zero white cast mineral sunscreen.",
            "hashtags": ["#sunscreen"],
            "viral_score": 95,
        }
    ]
    brand = {"name": "Aether Skin", "audience": "Urban skincare buyers", "description": "Mineral sunscreen.", "hashtags": ["#sunscreen"]}
    out = critique_ideas(ideas, brand, competitor_captions=[])
    assert len(out) == 1
    rec = out[0]
    assert "viral_score" not in rec
    for field in ("supporting_trend", "why_it_fits", "format", "audience", "hook", "objective"):
        assert rec.get(field)


@pytest.mark.skip(reason="paused feature")
def test_offline_replay_evaluation_and_ndcg():
    assert compute_ndcg_at_k([1, 1, 0, 0, 0], k=5) == 1.0
    res = evaluate_offline_replay(k=5, seed=42)
    assert res["simulated_users_marked"] is True
    assert res["users_evaluated"] >= 4
    assert res["ndcg_at_5_after"] >= res["ndcg_at_5_before"]
    assert res["approval_rate_after"] >= res["approval_rate_before"]

    r_api = client.get("/api/evaluation/replay?k=5")
    assert r_api.status_code == 200
    assert r_api.json()["simulated_users_marked"] is True
