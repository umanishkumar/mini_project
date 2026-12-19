"""Phase 4B tests: serve-then-refresh returns cached data when Apify fails, and demo_check."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))
sys.path.insert(0, str(ROOT / "scripts"))

from collector import get_refresh_status, serve_then_refresh  # noqa: E402
from demo_check import run_demo_check  # noqa: E402
from storage.store import BrandPulseStore  # noqa: E402


def test_serve_then_refresh_returns_cached_data_when_apify_fails(tmp_path):
    tmp_store = BrandPulseStore(data_dir=tmp_path)
    tmp_store.upsert_one(
        "processed_posts",
        {"post_id": "cached_1", "brand_id": "brand_tech_1"},
        {
            "post_id": "cached_1",
            "brand_id": "brand_tech_1",
            "domain": "tech_gadgets",
            "clean_text": "Cached smartphone battery test post",
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "likes": 120,
            "comments": 10,
        },
    )

    def failing_apify(_hashtags):
        return [], "Apify credits exhausted (402)"

    res = serve_then_refresh(
        brand_id="brand_tech_1",
        brand_name="TechOne",
        domain="tech_gadgets",
        hashtags=["#smartphonereview"],
        fetch_fn=failing_apify,
        store_instance=tmp_store,
        run_async=False,
    )
    assert res["cached_post_count"] == 1
    assert res["posts"][0]["post_id"] == "cached_1"
    status = get_refresh_status("brand_tech_1")
    assert status["status"] == "cache_only"
    assert "402" in (status["message"] or "")


def test_demo_check_runs_cleanly():
    ready, reasons, summary = run_demo_check()
    assert summary["status"] in ("READY", "NOT READY")
    assert isinstance(ready, bool)
    assert isinstance(reasons, list)
    assert "counts_per_domain" in summary
