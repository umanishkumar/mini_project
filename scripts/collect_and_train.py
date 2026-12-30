"""One-shot BrandPulse pipeline: (optional) Apify collect -> label/segregate -> train ML models.

Usage:
    python scripts/collect_and_train.py            # Label existing Apify posts & train models together
    python scripts/collect_and_train.py --collect  # Collect Apify (2m/domain, 10m max) -> label -> train
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import sklearn
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))

from domains import infer_domain_from_text, load_domains  # noqa: E402
from ml.classifiers import (  # noqa: E402
    CATEGORY_MODEL_PATH,
    FORMAT_MODEL_PATH,
    SENTIMENT_MODEL_PATH,
    ClassifierRegistry,
    _build_text_pipeline,
    train_all_domain_classifiers,
)
from ml.datasets import build_post_datasets  # noqa: E402

CONTENT_CATEGORIES = ("educational", "promotional", "entertainment", "opinion_review", "personal_story")
CONTENT_FORMATS = ("unboxing", "tutorial", "comparison", "demonstration", "talking_head_review", "reaction", "vlog_storytelling", "other")
from ml.hooks import (  # noqa: E402
    HOOK_MODEL_PATH,
    build_hook_datasets,
    extract_hook,
    train_hook_classifier,
)
HOOK_TYPES = ("question", "bold_claim", "story", "how_to", "list_number", "curiosity_teaser", "challenge_pov", "other")
from storage.store import store  # noqa: E402


def _resolve_post_domain(post: dict[str, Any], valid_domains: set[str]) -> str:
    bid = str(post.get("brand_id") or "")
    if bid.startswith("domain_"):
        cand = bid[len("domain_") :]
        if cand in valid_domains:
            return cand
    existing = str(post.get("domain") or "").strip().lower()
    if existing in valid_domains:
        return existing
    text = str(post.get("caption") or post.get("text") or "")
    tags = " ".join(str(t) for t in (post.get("hashtags") or []))
    inferred = infer_domain_from_text(f"{text} {tags}".strip())
    return inferred if inferred in valid_domains else "other"


def label_collected_posts() -> dict[str, Any]:
    """Label domain, category, format, and hook_type on all collected Apify posts in store."""
    valid_domains = set(load_domains().keys())
    reg = ClassifierRegistry(use_llm_api=False)

    raw_posts = store.find("raw_posts", limit=0)
    proc_posts = store.find("processed_posts", limit=0)

    for rp in raw_posts:
        dom = _resolve_post_domain(rp, valid_domains)
        if rp.get("domain") != dom and rp.get("post_id"):
            store.upsert_one("raw_posts", {"post_id": rp["post_id"]}, {**rp, "domain": dom})

    domain_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    format_counts: Counter[str] = Counter()
    hook_counts: Counter[str] = Counter()

    now_iso = datetime.now(timezone.utc).isoformat()
    labelled_posts: list[dict[str, Any]] = []

    for p in proc_posts:
        text = str(p.get("caption") or p.get("text") or "").strip()
        dom = _resolve_post_domain(p, valid_domains)
        media_type = str(p.get("media_type") or "UNKNOWN")

        if text:
            cat = p.get("category") or reg.predict_category(text, domain=dom).get("label") or "other"
            fmt = p.get("format") or reg.predict_format(text, media_type=media_type, domain=dom).get("label") or "other"
            hk = p.get("hook_type") or reg.predict_hook(text, domain=dom).get("label") or "other"
        else:
            cat = p.get("category") or "other"
            fmt = p.get("format") or "other"
            hk = p.get("hook_type") or "other"

        updated = {
            **p,
            "domain": dom,
            "category": cat,
            "format": fmt,
            "hook_type": hk,
            "labelled_at": now_iso,
        }
        if p.get("post_id"):
            store.upsert_one("processed_posts", {"post_id": p["post_id"]}, updated)
        labelled_posts.append(updated)

        domain_counts[dom] += 1
        category_counts[cat] += 1
        format_counts[fmt] += 1
        hook_counts[hk] += 1

    return {
        "total_posts": len(labelled_posts),
        "domains": dict(domain_counts),
        "categories": dict(category_counts),
        "formats": dict(format_counts),
        "hooks": dict(hook_counts),
    }


def train_with_apify_data(seed: int = 42) -> dict[str, Any]:
    """Train category, format, hook, and sentiment models combining base + labelled Apify posts."""
    proc_posts = store.find("processed_posts", limit=0)

    # First ensure base sentiment/category/format/hook models exist
    base_summary = train_all_domain_classifiers(seed=seed, log_mlflow=False)
    hook_summary = train_hook_classifier(seed=seed, log_mlflow=False)

    apify_cat_x: list[str] = []
    apify_cat_y: list[str] = []
    apify_fmt_x: list[str] = []
    apify_fmt_y: list[str] = []
    apify_hook_x: list[str] = []
    apify_hook_y: list[str] = []

    for p in proc_posts:
        txt = str(p.get("caption") or p.get("text") or "").strip()
        if not txt:
            continue
        cat = str(p.get("category") or "").strip().lower()
        fmt = str(p.get("format") or "").strip().lower()
        hk = str(p.get("hook_type") or "").strip().lower()
        media = str(p.get("media_type") or "UNKNOWN")

        if cat in CONTENT_CATEGORIES:
            apify_cat_x.append(txt)
            apify_cat_y.append(cat)
        if fmt in CONTENT_FORMATS:
            apify_fmt_x.append(f"{txt} [MEDIA:{media}]")
            apify_fmt_y.append(fmt)
        if hk in HOOK_TYPES:
            apify_hook_x.append(extract_hook(txt))
            apify_hook_y.append(hk)

    post_train, post_gold = build_post_datasets()
    hook_train, hook_gold = build_hook_datasets()

    results: dict[str, Any] = {
        "sentiment": {
            "train_size": base_summary["sentiment"]["train_size"],
            "gold_size": base_summary["sentiment"]["gold_size"],
            "accuracy": base_summary["sentiment"]["accuracy"],
            "macro_f1": base_summary["sentiment"]["macro_f1"],
            "apify_posts_used": 0,
        }
    }

    now_iso = datetime.now(timezone.utc).isoformat()

    # 1. Category model (base + labelled Apify posts)
    cat_train_x = [r["text"] for r in post_train] + apify_cat_x
    cat_train_y = [r["category"] for r in post_train] + apify_cat_y
    cat_gold_x = [r["text"] for r in post_gold]
    cat_gold_y = [r["category"] for r in post_gold]
    cat_pipe = _build_text_pipeline(seed=seed)
    cat_pipe.fit(cat_train_x, cat_train_y)
    cat_preds = list(cat_pipe.predict(cat_gold_x))
    cat_acc = round(float(accuracy_score(cat_gold_y, cat_preds)), 4)
    cat_f1 = round(float(f1_score(cat_gold_y, cat_preds, average="macro", zero_division=0)), 4)
    cat_bundle = joblib.load(CATEGORY_MODEL_PATH)
    cat_meta = dict(cat_bundle.get("metadata") or {})
    cat_meta.update({
        "train_size": len(cat_train_x),
        "gold_size": len(cat_gold_x),
        "apify_posts_used": len(apify_cat_x),
        "accuracy": cat_acc,
        "macro_f1": cat_f1,
        "trained_at": now_iso,
        "sklearn_version": sklearn.__version__,
    })
    joblib.dump({"pipeline": cat_pipe, "metadata": cat_meta}, CATEGORY_MODEL_PATH)
    results["category"] = {k: cat_meta[k] for k in ("train_size", "gold_size", "apify_posts_used", "accuracy", "macro_f1")}

    # 2. Format model (base + labelled Apify posts)
    fmt_train_x = [f"{r['text']} [MEDIA:{r.get('media_type', 'UNKNOWN')}]" for r in post_train] + apify_fmt_x
    fmt_train_y = [r["format"] for r in post_train] + apify_fmt_y
    fmt_gold_x = [f"{r['text']} [MEDIA:{r.get('media_type', 'UNKNOWN')}]" for r in post_gold]
    fmt_gold_y = [r["format"] for r in post_gold]
    fmt_pipe = _build_text_pipeline(seed=seed)
    fmt_pipe.fit(fmt_train_x, fmt_train_y)
    fmt_preds = list(fmt_pipe.predict(fmt_gold_x))
    fmt_acc = round(float(accuracy_score(fmt_gold_y, fmt_preds)), 4)
    fmt_f1 = round(float(f1_score(fmt_gold_y, fmt_preds, average="macro", zero_division=0)), 4)
    fmt_bundle = joblib.load(FORMAT_MODEL_PATH)
    fmt_meta = dict(fmt_bundle.get("metadata") or {})
    fmt_meta.update({
        "train_size": len(fmt_train_x),
        "gold_size": len(fmt_gold_x),
        "apify_posts_used": len(apify_fmt_x),
        "accuracy": fmt_acc,
        "macro_f1": fmt_f1,
        "trained_at": now_iso,
        "sklearn_version": sklearn.__version__,
    })
    joblib.dump({"pipeline": fmt_pipe, "metadata": fmt_meta}, FORMAT_MODEL_PATH)
    results["format"] = {k: fmt_meta[k] for k in ("train_size", "gold_size", "apify_posts_used", "accuracy", "macro_f1")}

    # 3. Hook model (base + labelled Apify posts)
    hk_train_x = [r["text"] for r in hook_train] + apify_hook_x
    hk_train_y = [r["label"] for r in hook_train] + apify_hook_y
    hk_gold_x = [r["text"] for r in hook_gold]
    hk_gold_y = [r["label"] for r in hook_gold]
    hk_pipe = _build_text_pipeline(seed=seed)
    hk_pipe.fit(hk_train_x, hk_train_y)
    hk_preds = list(hk_pipe.predict(hk_gold_x))
    hk_acc = round(float(accuracy_score(hk_gold_y, hk_preds)), 4)
    hk_f1 = round(float(f1_score(hk_gold_y, hk_preds, average="macro", zero_division=0)), 4)
    hk_bundle = joblib.load(HOOK_MODEL_PATH)
    hk_meta = dict(hk_bundle.get("metadata") or {})
    hk_meta.update({
        "train_size": len(hk_train_x),
        "gold_size": len(hk_gold_x),
        "apify_posts_used": len(apify_hook_x),
        "accuracy": hk_acc,
        "macro_f1": hk_f1,
        "trained_at": now_iso,
        "sklearn_version": sklearn.__version__,
    })
    joblib.dump({"pipeline": hk_pipe, "metadata": hk_meta}, HOOK_MODEL_PATH)
    results["hook"] = {k: hk_meta[k] for k in ("train_size", "gold_size", "apify_posts_used", "accuracy", "macro_f1")}

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="One-shot BrandPulse Apify Collect -> Label -> Train")
    parser.add_argument("--collect", action="store_true", help="Run Apify collection across 5 domains first (120s/domain, 10m max)")
    args = parser.parse_args()

    t0 = time.time()
    collect_res = None
    if args.collect:
        import worker

        collect_res = worker.run_collection_cycle()

    label_summary = label_collected_posts()
    train_summary = train_with_apify_data(seed=42)

    print(json.dumps({
        "elapsed_sec": round(time.time() - t0, 2),
        "collected": collect_res,
        "labelled": label_summary,
        "trained": train_summary,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
