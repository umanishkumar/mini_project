"""Phase 4B: Cost check, live trace for tech_gadgets, dedup proof, failure tests, and docs/LIVE_PIPELINE_PROOF.md."""

from __future__ import annotations

import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))

# Load .env safely without printing keys
env_path = ROOT / ".env"
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

import api as bp_api  # noqa: E402
from collector import collect_for_brand  # noqa: E402
from domains import load_domains  # noqa: E402
from ml.classifiers import classifier_registry  # noqa: E402
from ml.topics import cluster_topics  # noqa: E402
from ml.trends import compute_topic_trends  # noqa: E402
from preprocessing.cleaner import clean_caption, preprocess_batch  # noqa: E402
from storage.store import BrandPulseStore, store  # noqa: E402


def check_apify_account() -> dict:
    token = os.environ.get("APIFY_API_TOKEN", "").strip()
    if not token:
        return {"ok": False, "error": "APIFY_API_TOKEN not set"}
    try:
        r = requests.get(
            "https://api.apify.com/v2/users/me",
            headers={"Authorization": f"Bearer {token}"},
            timeout=10,
        )
        if not r.ok:
            return {"ok": False, "status": r.status_code, "error": f"HTTP {r.status_code}"}
        data = r.json().get("data", {})
        plan = data.get("plan", {})
        return {
            "ok": True,
            "username": data.get("username"),
            "plan": plan.get("id"),
            "monthly_usage_usd": plan.get("monthlyUsageCycle", {}).get("usageUsd"),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_failure_tests() -> list[dict]:
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_store = BrandPulseStore(data_dir=Path(tmp))

        # 1. Bad Apify token
        def bad_token_fetch(_hashtags):
            return [], "Apify HTTP 401: Invalid token [REDACTED]"

        r1 = collect_for_brand("b_fail", "FailBrand", ["#TechIndia"], fetch_fn=bad_token_fetch, store_instance=tmp_store)
        results.append({
            "case": "bad_apify_token",
            "status": r1["status"],
            "fetched": r1["fetched"],
            "error": r1["error"],
            "passed": r1["status"] == "error" and r1["fetched"] == 0,
        })

        # 2. No internet / ConnectionError
        def offline_fetch(_hashtags):
            raise ConnectionError("Network unreachable")

        r2 = collect_for_brand("b_fail", "FailBrand", ["#TechIndia"], fetch_fn=offline_fetch, store_instance=tmp_store, max_retries=0)
        results.append({
            "case": "no_internet",
            "status": r2["status"],
            "fetched": r2["fetched"],
            "error": r2["error"],
            "passed": r2["status"] == "error" and "Network unreachable" in (r2["error"] or ""),
        })

        # 3. Missing fields + 4. Emoji-only caption
        edge_posts = [
            {"id": "edge_missing_1"},  # missing caption, likes, comments, timestamp, ownerUsername
            {"id": "edge_emoji_1", "caption": "🔥🔥🔥💯😍", "likes": 12},
        ]
        r3 = collect_for_brand(
            "b_edge",
            "EdgeBrand",
            ["#TechIndia"],
            fetch_fn=lambda _h: (edge_posts, None),
            store_instance=tmp_store,
        )
        proc = tmp_store.find("processed_posts", {"brand_id": "b_edge"})
        results.append({
            "case": "missing_fields_and_emoji_only",
            "status": r3["status"],
            "new_posts": r3["new_posts"],
            "processed_count": len(proc),
            "cleaned_captions": [p.get("clean_text", "") for p in proc],
            "passed": r3["status"] == "ok" and r3["new_posts"] == 2 and len(proc) == 2,
        })
    return results


def main() -> None:
    domains = load_domains()
    tech_cfg = domains.get("tech_gadgets", {})
    seed_tags = (tech_cfg.get("seed_hashtags") or ["#TechIndia", "#GadgetReview"])[:2]

    acct = check_apify_account()
    failure_results = run_failure_tests()

    live_status = "BLOCKED"
    live_error = acct.get("error")
    trace_counts = {}
    sample_records = []
    dedup_run1 = {}
    dedup_run2 = {}

    if acct.get("ok"):
        try:
            raw_posts, err = bp_api._fetch_apify(seed_tags)
            if err and not raw_posts:
                live_error = err
            elif raw_posts:
                live_status = "VERIFIED"
                # Tag domain
                for p in raw_posts:
                    p["domain"] = "tech_gadgets"

                # Run collector twice on main store (or isolated tech_gadgets brand_id) to prove dedup
                dedup_run1 = collect_for_brand(
                    brand_id="domain_tech_gadgets",
                    brand_name="Tech & Gadgets Pool",
                    hashtags=seed_tags,
                    fetch_fn=lambda _h: (raw_posts, None),
                    store_instance=store,
                )
                dedup_run2 = collect_for_brand(
                    brand_id="domain_tech_gadgets",
                    brand_name="Tech & Gadgets Pool",
                    hashtags=seed_tags,
                    fetch_fn=lambda _h: (raw_posts, None),
                    store_instance=store,
                )

                proc_posts = store.find("processed_posts", {"brand_id": "domain_tech_gadgets"})
                # Extract comments from top 20 most-commented posts if present
                top_commented = sorted(raw_posts, key=lambda x: int(x.get("commentsCount") or x.get("comments") or 0), reverse=True)[:20]
                comment_rows = []
                for p in top_commented:
                    pid = p.get("shortCode") or p.get("id") or ""
                    for c in (p.get("latestComments") or [])[:10]:
                        txt = c.get("text") if isinstance(c, dict) else str(c)
                        if txt and txt.strip():
                            pred = classifier_registry.predict_sentiment(txt, domain="tech_gadgets")
                            c_doc = {
                                "post_id": pid,
                                "brand_id": "domain_tech_gadgets",
                                "domain": "tech_gadgets",
                                "text": txt[:400],
                                "sentiment": pred["label"],
                                "confidence": pred["confidence"],
                                "source": pred["source"],
                            }
                            store.insert_one("comments", c_doc)
                            comment_rows.append(c_doc)

                # Classify processed posts
                classified = []
                for p in proc_posts:
                    cat = classifier_registry.predict_category(p.get("clean_text", ""), domain="tech_gadgets")
                    fmt = classifier_registry.predict_format(p.get("clean_text", ""), media_type=p.get("media_type", "UNKNOWN"), domain="tech_gadgets")
                    classified.append({"post_id": p["post_id"], "category": cat["label"], "format": fmt["label"]})

                topics_res = cluster_topics(proc_posts, brand_name="Tech & Gadgets Pool", seed=42)
                trends_res = compute_topic_trends(proc_posts, comment_rows, window="7d")

                trace_counts = {
                    "raw_fetched": len(raw_posts),
                    "dedup_run1_new": dedup_run1["new_posts"],
                    "dedup_run2_skipped": dedup_run2["deduped_skipped"],
                    "processed_posts": len(proc_posts),
                    "classified_posts": len(classified),
                    "comments_extracted": len(comment_rows),
                    "topics_found": len(topics_res.get("topics", [])),
                    "trend_windows_topics": len(trends_res.get("topics", [])),
                }

                # Pick up to 3 illustrative raw vs processed examples
                for p in raw_posts[:3]:
                    cap = str(p.get("caption") or "")
                    sample_records.append({
                        "raw_caption": cap[:180],
                        "cleaned_caption": clean_caption(cap)[:180],
                        "likes": p.get("likesCount", p.get("likes", 0)),
                        "comments": p.get("commentsCount", p.get("comments", 0)),
                    })
        except Exception as exc:
            live_error = f"{type(exc).__name__}: {exc}"

    lines = [
        "# Live Pipeline Proof (Phase 4B)",
        "",
        f"_Generated by `scripts/live_trace.py` at {datetime.now(timezone.utc).isoformat()}_",
        "",
        "## 1. Apify Account & Cost Check",
        f"- Status: **{'OK' if acct.get('ok') else 'UNAVAILABLE'}**",
        f"- Details: `{ {k: v for k, v in acct.items() if k != 'token'} }`",
        "",
        "## 2. Live Trace (`tech_gadgets`, seeds: " + ", ".join(seed_tags) + ")",
        f"- Live Run Status: **{live_status}**" + (f" (`{live_error}`)" if live_error else ""),
        "",
    ]

    if trace_counts:
        lines.extend([
            "### Stage Counts",
            "| Stage | Count |",
            "|---|---:|",
        ])
        for k, v in trace_counts.items():
            lines.append(f"| `{k}` | {v} |")
        lines.extend([
            "",
            "### Idempotent Deduplication Proof (Two Consecutive Runs)",
            f"- Run 1: `new_posts={dedup_run1.get('new_posts')}`, `deduped_skipped={dedup_run1.get('deduped_skipped')}`, `snapshots_added={dedup_run1.get('snapshots_added')}`",
            f"- Run 2: `new_posts={dedup_run2.get('new_posts')}`, `deduped_skipped={dedup_run2.get('deduped_skipped')}`, `snapshots_added={dedup_run2.get('snapshots_added')}`",
            "",
            "### 3 Raw vs Processed Sample Records",
        ])
        for idx, rec in enumerate(sample_records, 1):
            lines.append(f"{idx}. **Raw:** `{rec['raw_caption']}` -> **Cleaned:** `{rec['cleaned_caption']}` (likes={rec['likes']}, comments={rec['comments']})")
    else:
        lines.append("- **UNVERIFIED/PENDING**: Live Apify scraping could not complete in this environment; no synthetic data was substituted.")

    lines.extend([
        "",
        "## 3. Failure & Edge-Case Tests",
        "| Case | Status | Passed | Details |",
        "|---|---|---|---|",
    ])
    for fr in failure_results:
        lines.append(f"| `{fr['case']}` | `{fr['status']}` | **{fr['passed']}** | `{fr.get('error') or fr.get('cleaned_captions')}` |")

    out_path = ROOT / "docs" / "LIVE_PIPELINE_PROOF.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path} (live_status={live_status})")


if __name__ == "__main__":
    main()
