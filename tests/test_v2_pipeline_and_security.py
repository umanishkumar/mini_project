"""V2 verification tests: budget governor, live pipeline, labelling/gold isolation,
data_mode, confidence intervals, security fixes, guard status, and synthetic ratio experiment.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))
sys.path.insert(0, str(ROOT / "scripts"))


def _fake_limits_resp(spent: float, reset_at: str = "2027-01-01T00:00:00.000Z"):
    return SimpleNamespace(
        ok=True,
        status_code=200,
        json=lambda: {
            "data": {
                "monthlyUsageCycle": {"startAt": "2026-12-01T00:00:00.000Z", "endAt": reset_at},
                "current": {"monthlyUsageUsd": spent},
                "limits": {"maxMonthlyUsageUsd": 5.0},
            }
        },
    )


def test_budget_governor_stops_at_cap_and_records_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("BRANDPULSE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("APIFY_MONTHLY_CAP_USD", "4.0")
    monkeypatch.setenv("APIFY_API_TOKEN", "dummy_token_never_logged")

    import budget

    budget.record_apify_run(domain="tech_gadgets", items_returned=100, usage_total_usd=0.25, run_id="r1")
    ok_check = budget.check_run_budget(
        "tech_gadgets",
        configured_max_items=40,
        http_get=lambda *a, **kw: _fake_limits_resp(1.0),
    )
    assert ok_check["allowed"] is True
    assert ok_check["max_items"] > 0
    assert ok_check["max_total_charge_usd"] > 0

    cap_check = budget.check_run_budget(
        "tech_gadgets",
        configured_max_items=40,
        http_get=lambda *a, **kw: _fake_limits_resp(4.0),
    )
    assert cap_check["allowed"] is False
    assert cap_check["exhausted"] is True
    assert "BUDGET EXHAUSTED until 2027-01-01" in cap_check["reason"]


def test_missing_apify_fields_stay_none_and_source_is_apify():
    from api import _normalize_apify_item
    from preprocessing.cleaner import preprocess_post

    raw = {
        "id": "abc123",
        "caption": "Testing a new sunscreen #skincare",
        "ownerUsername": "creator1",
        "url": "https://www.instagram.com/p/abc123/",
        # likes, comments, shares, views intentionally omitted
    }
    norm = _normalize_apify_item(raw)
    assert norm is not None
    assert norm["likes"] is None
    assert norm["comments"] is None
    assert norm["shares"] is None
    assert norm["views"] is None
    assert norm["engagement"] is None
    assert norm["source"] == "apify"
    assert norm["data_origin"] == "real"

    proc = preprocess_post(norm, brand_id="domain_beauty_skincare")
    assert proc["likes"] is None
    assert proc["comments"] is None
    assert proc["shares"] is None
    assert proc["views"] is None
    assert proc["engagement"] is None
    assert proc["source"] == "apify"
    assert proc["data_origin"] == "real"


def test_live_pipeline_restart_resume_dedupe_and_fault_tolerance(tmp_path, monkeypatch):
    monkeypatch.setenv("BRANDPULSE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("APIFY_MONTHLY_CAP_USD", "4.0")
    monkeypatch.setenv("APIFY_API_TOKEN", "dummy_token")

    import live_pipeline
    from storage.store import BrandPulseStore

    test_store = BrandPulseStore(data_dir=tmp_path)

    def factory(dom_key, _budget):
        def _fetch(_tags):
            if dom_key == "tech_gadgets":
                raise RuntimeError("Simulated 500 error in tech_gadgets")
            return [
                {"id": f"{dom_key}_1", "post_url": f"https://instagram.com/p/{dom_key}_1", "caption": f"Fresh post in {dom_key} #skincare #trend", "hashtags": ["#skincare", "#trend"], "likes": 10},
                {"id": f"{dom_key}_1", "post_url": f"https://instagram.com/p/{dom_key}_1", "caption": f"Fresh post in {dom_key} #skincare #trend", "hashtags": ["#skincare", "#trend"], "likes": 10},
            ], None
        return _fetch

    # Slot 1: tech_gadgets fails, but must not crash and must advance domain_index
    res1 = live_pipeline.run_one_slot(
        domain_key="tech_gadgets",
        fetch_fn_factory=factory,
        llm_fn=lambda t, d: {"category": "educational", "format": "tutorial", "hook": "how_to", "confidence": 0.9},
        http_get_limits=lambda *a, **kw: _fake_limits_resp(0.1),
        store_instance=test_store,
        skip_sleep=True,
    )
    assert res1["collected"]["status"] == "error"

    state = live_pipeline.load_pipeline_state()
    assert state["domain_index"] == 1  # advanced to beauty_skincare

    # Slot 2: beauty_skincare succeeds & deduplicates duplicate post_id
    res2 = live_pipeline.run_one_slot(
        fetch_fn_factory=factory,
        llm_fn=lambda t, d: {"category": "educational", "format": "tutorial", "hook": "how_to", "confidence": 0.9},
        http_get_limits=lambda *a, **kw: _fake_limits_resp(0.1),
        store_instance=test_store,
        skip_sleep=True,
    )
    assert res2["domain"] == "beauty_skincare"
    assert res2["collected"]["new_posts"] == 1
    assert res2["collected"]["deduped_skipped"] == 1


def test_hard_rule_non_real_never_enters_real_gold(tmp_path):
    from labelling import append_to_real_gold_if_needed

    for origin in ("llm_synthetic", "template_synthetic", "synthetic"):
        with pytest.raises(ValueError, match="HARD RULE VIOLATION"):
            append_to_real_gold_if_needed(
                task="category",
                text="Fake synthetic caption",
                label="educational",
                data_origin=origin,
                gold_dir=tmp_path,
            )


def test_data_mode_thresholds():
    from config import compute_data_mode

    assert compute_data_mode(0, minimum=30) == "llm_estimated"
    assert compute_data_mode(5, minimum=30) == "limited"
    assert compute_data_mode(29, minimum=30) == "limited"
    assert compute_data_mode(30, minimum=30) == "live"


def test_confidence_intervals_known_values():
    from labelling import bootstrap_macro_f1_ci, format_real_gold_metric, wilson_interval

    p, lo, hi = wilson_interval(80, 100)
    assert p == 0.8
    assert 0.70 <= lo <= 0.72
    assert 0.86 <= hi <= 0.88

    f1, flo, fhi = bootstrap_macro_f1_ci(["a", "b"] * 15, ["a", "b"] * 15, ("a", "b"), n_boot=50)
    assert f1 == 1.0 and flo == 1.0 and fhi == 1.0

    assert format_real_gold_metric(0.8, 0.72, 0.88, 50) == "Not enough real data (50/100)"
    assert format_real_gold_metric(0.8, 0.72, 0.88, 100) == "0.80 (0.72 to 0.88), n=100"


def test_security_fixes_and_guard_status(tmp_path, monkeypatch):
    monkeypatch.setenv("BRANDPULSE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ADMIN_EMAILS", "admin@brandpulse.local")
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("TRUSTED_PROXY", "false")

    import auth
    from api import app

    auth.reset_auth_rate_limits()
    client = TestClient(app)

    # 1. /api/guard/status must return 200 (not 500)
    gs = client.get("/api/guard/status")
    assert gs.status_code == 200
    assert gs.json()["status"] == "active"

    # 2. Public signup with ADMIN_EMAILS must be rejected (403)
    su = client.post("/api/auth/signup", json={
        "email_or_username": "admin@brandpulse.local",
        "password": "StrongPassword123",
        "brand_name": "Evil Admin",
    })
    assert su.status_code == 403

    # 3. Seeded admin can log in and access /api/admin/pipeline/overview
    auth.seed_admin_user("admin@brandpulse.local", "AdminPass123!")
    li = client.post("/api/auth/login", json={
        "email_or_username": "admin@brandpulse.local",
        "password": "AdminPass123!",
    })
    assert li.status_code == 200
    admin_tok = li.json()["access_token"]
    assert li.json()["is_admin"] is True

    ov = client.get("/api/admin/pipeline/overview", headers={"Authorization": f"Bearer {admin_tok}"})
    assert ov.status_code == 200
    assert len(ov.json()["categories"]) == 5

    # 4. extract_client_ip ignores X-Forwarded-For unless TRUSTED_PROXY=true
    fake_req = SimpleNamespace(
        headers={"x-forwarded-for": "1.2.3.4"},
        client=SimpleNamespace(host="127.0.0.1"),
    )
    assert auth.extract_client_ip(fake_req) == "127.0.0.1"
    monkeypatch.setenv("TRUSTED_PROXY", "true")
    assert auth.extract_client_ip(fake_req) == "1.2.3.4"

    # 5. Rate limiting: 5 failures -> 6th returns 429
    auth.reset_auth_rate_limits()
    for _ in range(5):
        r = client.post("/api/auth/login", json={"email_or_username": "nobody@example.com", "password": "wrong"})
        assert r.status_code == 401
    r6 = client.post("/api/auth/login", json={"email_or_username": "nobody@example.com", "password": "wrong"})
    assert r6.status_code == 429


def test_synthetic_ratio_experiment_skips_below_100_gold(tmp_path, monkeypatch):
    monkeypatch.setenv("BRANDPULSE_DATA_DIR", str(tmp_path))
    empty_gold = tmp_path / "empty_gold"
    empty_gold.mkdir()
    monkeypatch.setenv("BRANDPULSE_GOLD_DIR", str(empty_gold))
    from synthetic_ratio_experiment import run_synthetic_ratio_experiment

    res = run_synthetic_ratio_experiment(tasks=["category"], min_real_gold=100, save=True)
    assert res["tasks"]["category"]["skipped"] is True
    assert "Not enough real data" in res["tasks"]["category"]["reason"]
