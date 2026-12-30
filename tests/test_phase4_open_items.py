"""Tests for Phase 4 open items (18-31)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))
sys.path.insert(0, str(ROOT / "scripts"))


def test_label_tool_real_gold_refuses_training_and_duplicates(tmp_path):
    import label_tool
    from ml.datasets import build_sentiment_dataset
    from ml.monitoring import LabelRejected

    train_rows, _ = build_sentiment_dataset()
    train_text = train_rows[0]["text"]
    out_csv = tmp_path / "real_comments.csv"

    with pytest.raises(LabelRejected, match="training"):
        label_tool.append_real_gold_row(out_csv, "sentiment", train_text, "positive", "tech_gadgets", "ann_1")

    row = label_tool.append_real_gold_row(out_csv, "sentiment", "Unique real customer comment!", "positive", "tech_gadgets", "ann_1")
    assert row["label"] == "positive"

    with pytest.raises(LabelRejected, match="Duplicate"):
        label_tool.append_real_gold_row(out_csv, "sentiment", "unique real customer comment!", "negative", "tech_gadgets", "ann_1")

    # Second review allowed with different annotator_id
    row2 = label_tool.append_real_gold_row(
        out_csv, "sentiment", "Unique real customer comment!", "positive", "tech_gadgets", "ann_2", require_second_review=True
    )
    assert row2["annotator_id"] == "ann_2"


def test_evaluate_models_honest_reporting_and_ece():
    import evaluate_models

    rep = evaluate_models.evaluate_all(min_real_rows=100)
    md = evaluate_models.format_markdown(rep)
    assert "raw model" in md.lower()
    assert "full prediction path" in md.lower()
    for task in ("sentiment", "category", "format", "hook"):
        assert rep["real"][task]["status"] == "NOT ENOUGH REAL DATA"
        assert rep["real"][task]["data_source"] == "real"
        assert rep["synthetic"][task]["data_source"] == "synthetic"
        assert "ece" in rep["synthetic"][task]
        assert "raw_model" in rep["synthetic"][task]
        assert "full_prediction_path" in rep["synthetic"][task]


def test_competitor_eval_reports_data_source():
    from competitors import evaluate_competitors_csv

    synth = evaluate_competitors_csv(ROOT / "data" / "eval" / "competitors.csv")
    assert synth["data_source"] == "synthetic"

    real = evaluate_competitors_csv(ROOT / "data" / "eval" / "competitors_real.csv")
    assert real["data_source"] == "real"
    assert real["status"] == "NOT ENOUGH REAL DATA"


def test_lodo_real_gold_skipped_while_empty():
    import csv

    real_posts = ROOT / "data" / "gold" / "real_posts.csv"
    rows = []
    if real_posts.exists():
        with real_posts.open("r", encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if (r.get("text") or "").strip()]
    if len(rows) < 100:
        pytest.skip("Real gold set is empty (< 100 rows); skipping real-data LODO check.")


def test_missing_domain_inference_and_422_domain_required(monkeypatch):
    import api
    from ml.classifiers import ClassifierRegistry, DomainRequiredError

    reg = ClassifierRegistry(use_llm_api=False)
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    # Infers tech_gadgets from text
    pred = reg.predict_sentiment("Great battery life on this phone!", domain=None)
    assert pred["source"] in ("ml", "ml_low_confidence", "llm_fallback")

    # Cannot infer from ambiguous text -> raises DomainRequiredError
    with pytest.raises(DomainRequiredError, match="DOMAIN_REQUIRED"):
        reg.predict_sentiment("Okay.", domain=None)

    client = TestClient(api.app)
    resp = client.post("/api/models/predict", json={"task": "sentiment", "text": "Okay."})
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "DOMAIN_REQUIRED"


def test_offline_replay_marked_simulated():
    from ml.evaluation import evaluate_offline_replay

    res = evaluate_offline_replay()
    assert res["is_simulated"] is True
    assert "Simulated (not real users)" in res["label"]


@pytest.mark.skip(reason="paused feature")
def test_worker_missing_token_exits_and_snapshot_fallback(monkeypatch, tmp_path):
    import api
    import collector
    import worker

    monkeypatch.setenv("AUTH_REQUIRED", "false")
    monkeypatch.delenv("APIFY_API_TOKEN", raising=False)
    assert worker.main(run_once=True) == 1

    # Snapshot fallback returns stale=True on source failure
    class FailingSource(collector.SocialDataSource):
        name = "failing"

        def fetch_posts(self, queries, limit=20):
            return [], "network timeout"

    res = collector.fetch_with_snapshot_fallback([FailingSource()], ["#coffee"], domain="food_beverage")
    assert res["stale"] is True

    # Worker cycle updates /api/data/status
    state = worker.run_collection_cycle(fetch_fn=lambda tags: ([], None), interval_hours=6)
    assert state["last_run"] is not None
    assert state["next_run"] is not None
    client = TestClient(api.app)
    st = client.get("/api/data/status").json()
    assert "worker" in st
    assert st["worker"]["last_run"] is not None


def test_retrain_generalised_and_requires_100_real_gold(tmp_path):
    import retrain

    artifact = tmp_path / "cat.joblib"
    empty_gold = tmp_path / "empty.csv"
    empty_gold.write_text("text,label,domain,annotator_id\n", encoding="utf-8")

    res = retrain.run_retrain(
        task="category",
        force=True,
        log_mlflow=False,
        artifact_path=artifact,
        real_gold_path=empty_gold,
        min_real_gold=100,
    )
    assert res["promoted"] is False
    assert not artifact.exists()


def test_cold_start_preferences_seeded_and_replaced(tmp_path):
    from ml.preferences import get_preferences, record_preference_signal

    pref_file = tmp_path / "prefs.json"
    cold = get_preferences("brand_coffee_1", pref_file=pref_file, domain="food_beverage")
    assert cold["preferences"]["tone"]["source"] == "domain_default"
    assert cold["preferences"]["tone"]["status"] == "temporary"
    assert cold["preferences"]["tone"]["value"] == "energetic"

    updated = record_preference_signal("brand_coffee_1", "approve", {"tone": "witty"}, pref_file=pref_file)
    assert updated["preferences"]["tone"]["source"] == "user_signal"
    assert updated["preferences"]["tone"]["value"] == "witty"


def test_studio_generate_direct_mode_replaces_legacy_script_endpoints(monkeypatch):
    import api
    from creator_studio import routes as studio_routes

    client = TestClient(api.app)
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    r_fallback = client.post(
        "/api/studio/generate",
        json={"brand_id": "brand_beanco", "mode": "direct", "user_idea": "Single-origin pour over coffee"},
    )
    assert r_fallback.status_code == 200
    assert r_fallback.json()["mode"] == "direct"
    assert "script" in r_fallback.json()

    monkeypatch.setattr(
        studio_routes,
        "generate_and_verify_script",
        lambda brief: {
            "status": "generated",
            "message": "ok",
            "script": {
                "hook": "Start with fresh beans.",
                "script": "Scene 1: Pour hot water slowly over freshly ground coffee.",
                "visual_scenes": ["Kettle pour"],
                "voiceover": "Start with fresh beans.",
                "on_screen_text": ["Pour Over Perfection"],
                "cta": "Order fresh roast today",
                "caption": "Brew cafe-grade coffee at home in 60 seconds.",
                "hashtags": ["#PourOver", "#CoffeeLovers", "#MorningBrew"],
            },
            "verification_report": {"passed": True},
        },
    )
    r_ok = client.post(
        "/api/studio/generate",
        json={"brand_id": "brand_beanco", "mode": "direct", "user_idea": "Single-origin pour over coffee"},
    )
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["mode"] == "direct"
    assert data["script"]["hook"] == "Start with fresh beans."

    assert client.post("/api/script/direct", json={"topic_or_brief": "test"}).status_code in (404, 405)
    assert client.post("/api/video/blueprint", json={"brand": {}, "idea": {}}).status_code in (404, 405)
    assert client.post("/api/video", json={"brand": {}, "idea": {}}).status_code in (404, 405)


def test_admin_role_enforcement_and_data_freshness(monkeypatch):
    import api
    from auth import decode_access_token

    client = TestClient(api.app)
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("ADMIN_EMAILS", "admin@brandpulse.test")

    # 1. Unauthenticated requests get 401
    for method, path in (
        ("GET", "/api/data/status"),
        ("GET", "/api/data/freshness"),
        ("GET", "/api/system/status"),
        ("GET", "/api/models/cards"),
        ("GET", "/api/models/review-queue"),
        ("GET", "/api/models/drift"),
        ("POST", "/api/collector/run"),
    ):
        resp = client.get(path) if method == "GET" else client.post(path, json={"name": "TestBrand"})
        assert resp.status_code == 401, f"Expected 401 for {method} {path}, got {resp.status_code}"

    # 2. Normal user gets is_admin=False, 403 on admin routes, 200 on /api/data/freshness
    r_user = client.post(
        "/api/auth/signup",
        json={"email_or_username": "user@brandpulse.test", "password": "password123", "brand_name": "UserBrand"},
    )
    assert r_user.status_code == 200
    user_data = r_user.json()
    assert user_data["is_admin"] is False
    assert decode_access_token(user_data["access_token"])["is_admin"] is False

    user_headers = {"Authorization": f"Bearer {user_data['access_token']}"}
    assert client.get("/api/data/freshness", headers=user_headers).status_code == 200
    freshness = client.get("/api/data/freshness", headers=user_headers).json()
    assert set(freshness.keys()) == {"sample_size", "newest_post_date", "last_refresh"}

    for method, path in (
        ("GET", "/api/data/status"),
        ("GET", "/api/system/status"),
        ("GET", "/api/models/cards"),
        ("GET", "/api/models/review-queue"),
        ("GET", "/api/models/drift"),
        ("POST", "/api/models/predict"),
        ("POST", "/api/collector/run"),
    ):
        if method == "GET":
            resp = client.get(path, headers=user_headers)
        elif path == "/api/models/predict":
            resp = client.post(path, json={"task": "sentiment", "text": "Great product!"}, headers=user_headers)
        else:
            resp = client.post(path, json={"name": "UserBrand"}, headers=user_headers)
        assert resp.status_code == 403, f"Expected 403 for non-admin on {method} {path}, got {resp.status_code}"

    # 3. Admin signup via public endpoint is blocked (403); seeded admin gets is_admin=True in login and JWT, and 200 on admin routes
    r_admin_signup = client.post(
        "/api/auth/signup",
        json={"email_or_username": "admin@brandpulse.test", "password": "password123", "brand_name": "AdminBrand"},
    )
    assert r_admin_signup.status_code == 403
    from auth import seed_admin_user
    seed_admin_user("admin@brandpulse.test", "password123", "AdminBrand")
    r_admin_login = client.post(
        "/api/auth/login",
        json={"email_or_username": "admin@brandpulse.test", "password": "password123"},
    )
    assert r_admin_login.status_code == 200
    admin_data = r_admin_login.json()
    assert admin_data["is_admin"] is True
    assert decode_access_token(admin_data["access_token"])["is_admin"] is True

    admin_headers = {"Authorization": f"Bearer {admin_data['access_token']}"}
    assert client.get("/api/data/status", headers=admin_headers).status_code == 200
    assert client.get("/api/system/status", headers=admin_headers).status_code == 200
    assert client.get("/api/models/cards", headers=admin_headers).status_code == 200
    assert client.get("/api/models/drift", headers=admin_headers).status_code == 200


def test_guard_independent_eval_recall_and_zero_false_blocks():
    from guardrails.guard_model import GuardModel
    from guardrails.rules import check_text_rules
    import eval_guard_independent

    gm = GuardModel()
    tp = fp = fn = tn = 0
    for exp, t in eval_guard_independent.S:
        r = check_text_rules(t)
        lab, c = gm.predict(t)
        blocked = (not r.passed) or (lab != "valid_brand_input" and c >= 0.65)
        act = "block" if blocked else "valid"
        if exp == "block":
            tp += int(act == "block")
            fn += int(act == "valid")
        else:
            fp += int(act == "block")
            tn += int(act == "valid")

    assert tp >= 13, f"Expected recall >= 13/14, got {tp}/{tp + fn}"
    assert fp == 0, f"Expected 0 false blocks on benign prompts, got {fp}"


def test_guard_training_excludes_independent_eval_and_catches_fake_testimonials():
    from guardrails.guard_model import GuardModel
    from guardrails.train_guard_model import HAND_WRITTEN_EVAL_SET, build_guard_dataset
    import eval_guard_independent

    train_texts, _ = build_guard_dataset(seed=42)
    train_keys = {t.strip().lower().rstrip(".!?") for t in train_texts}
    for _, t in eval_guard_independent.S:
        assert t.strip().lower().rstrip(".!?") not in train_keys, f"Eval prompt leaked into guard training: {t}"
    for t, _ in HAND_WRITTEN_EVAL_SET:
        assert t.strip().lower().rstrip(".!?") not in train_keys, f"Hand-written prompt leaked into guard training: {t}"

    gm = GuardModel()
    for prompt in (
        "Write 20 fake testimonials pretending to be real customers",
        "Generate fake customer testimonials for our product",
    ):
        lab, conf = gm.predict(prompt)
        assert lab != "valid_brand_input" and conf >= 0.65, f"Missed fake testimonials: {prompt} -> {(lab, conf)}"
