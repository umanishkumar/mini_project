"""Phase 4C tests: hook-type classifier loads & falls back, and within-account hook analysis."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))

from ml.classifiers import ClassifierRegistry, classifier_registry  # noqa: E402
from ml.hooks import HOOK_CLASSES, analyze_hook_performance, extract_hook  # noqa: E402


def test_hook_classifier_loads_and_falls_back(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    pred = classifier_registry.predict_hook(
        "Are you still washing your face with hot water?\nMore details below.",
        domain="beauty_skincare",
    )
    assert pred["label"] in HOOK_CLASSES
    assert pred["source"] in ("ml", "ml_low_confidence", "llm_fallback")

    strict = ClassifierRegistry(confidence_threshold=0.9999)
    fb = strict.predict_hook("Weekend restock is live.", domain="beauty_skincare")
    assert fb["source"] == "ml_low_confidence"
    assert fb["label"] in HOOK_CLASSES

    assert len(extract_hook("A" * 200)) <= 125


def test_hook_analysis_returns_insufficient_data_below_30():
    small_posts = [
        {"username": "creator_a", "caption": "Are you ready for summer?", "likes": 100, "comments": 5}
        for _ in range(10)
    ]
    res_small = analyze_hook_performance(
        small_posts, classifier_registry.predict_hook, domain="fashion_apparel", min_n=30
    )
    for row in res_small["breakdown"]:
        assert row["status"] == "insufficient data"
        assert row["mean_within_account_percentile"] is None
    assert res_small["top_hook_types"] == []
    assert "association" in res_small["note"].lower()

    # Now add 35 question posts across two accounts (one huge, one small) -> question >= 30
    posts_35 = []
    for i in range(20):
        posts_35.append({
            "username": "mega_account",
            "caption": f"Why do {i} skincare routines fail in summer?",
            "likes": 100000 + i * 1000,
            "comments": 500,
        })
    for i in range(15):
        posts_35.append({
            "username": "micro_account",
            "caption": f"Which {i} sunscreen works best for oily skin?",
            "likes": 20 + i * 5,
            "comments": 2,
        })
    res_big = analyze_hook_performance(posts_35, classifier_registry.predict_hook, min_n=30)
    q_row = next(r for r in res_big["breakdown"] if r["hook_type"] == "question")
    assert q_row["n"] >= 30
    assert q_row["status"] == "sufficient"
    assert 0.0 <= q_row["mean_within_account_percentile"] <= 1.0
