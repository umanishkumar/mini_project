"""Labelling bridge: rate-limited cached Groq auto-labeller, review queue routing,
stratified real-gold routing, and 95% confidence intervals (Wilson & bootstrap).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import requests
from sklearn.metrics import f1_score

from config import GROQ_API_BASE, GROQ_API_KEY, GROQ_MODEL
from ml.datasets import CATEGORY_CLASSES, FORMAT_CLASSES, SENTIMENT_CLASSES
from ml.hooks import HOOK_CLASSES
from ml.monitoring import (
    GOLD_DIR,
    REVIEW_QUEUE_LOG,
    VERIFIED_NEW_LOG,
    _normalize_text,
    _predictions_path,
    _review_queue_path,
    allowed_labels,
    get_gold_dir,
    log_prediction,
    resolve_review_item,
)

_PKG_DIR = Path(__file__).resolve().parent
_ROOT = _PKG_DIR.parent
_LOCK = threading.Lock()
_LAST_GROQ_CALL_TS = 0.0

PSEUDO_CONFIDENCE_THRESHOLD = 0.80
MIN_REAL_GOLD_ROWS = 100


def _cache_path() -> Path:
    env_dir = os.environ.get("BRANDPULSE_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / "labels" / "llm_label_cache.json"
    return _ROOT / "data" / "labels" / "llm_label_cache.json"


def _load_cache() -> dict[str, Any]:
    path = _cache_path()
    if not path.exists():
        return {}
    try:
        with _LOCK:
            data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_cache(cache: dict[str, Any]) -> None:
    path = _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        path.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def _cache_key(task: str, text: str) -> str:
    norm = _normalize_text(text)
    return hashlib.sha256(f"{task.strip().lower()}|{norm}".encode("utf-8")).hexdigest()[:24]


def _call_groq_label(
    text: str,
    domain: str = "other",
    http_post: Optional[Callable[..., Any]] = None,
) -> Optional[dict[str, Any]]:
    """Call Groq LLM to label category, format, hook, and confidence with rate limiting."""
    global _LAST_GROQ_CALL_TS
    api_key = (os.environ.get("GROQ_API_KEY") or GROQ_API_KEY or "").strip()
    if not api_key:
        return None

    min_interval = float(os.environ.get("GROQ_LABEL_MIN_INTERVAL_SEC", "2.0") or "2.0")
    elapsed = time.time() - _LAST_GROQ_CALL_TS
    if elapsed < min_interval:
        time.sleep(min_interval - elapsed)

    prompt = (
        f"Classify this Instagram post (domain={domain}). Return ONLY valid JSON with keys: "
        f"category (one of {list(CATEGORY_CLASSES)}), "
        f"format (one of {list(FORMAT_CLASSES)}), "
        f"hook (one of {list(HOOK_CLASSES)}), "
        f"confidence (float 0.0 to 1.0).\n\n"
        f"Post caption: {text[:600]}"
    )

    poster = http_post or requests.post
    try:
        _LAST_GROQ_CALL_TS = time.time()
        resp = poster(
            GROQ_API_BASE,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": GROQ_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 200,
                "response_format": {"type": "json_object"},
            },
            timeout=20,
        )
        if not getattr(resp, "ok", False):
            return None
        body = resp.json()
        content = body["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            return None
        return parsed
    except Exception:
        return None


def auto_label_posts(
    posts: list[dict[str, Any]],
    domain: str = "other",
    max_per_slot: Optional[int] = None,
    llm_fn: Optional[Callable[[str, str], Optional[dict[str, Any]]]] = None,
    store_instance=None,
) -> dict[str, Any]:
    """Auto-label unlabelled real posts via cached Groq LLM; route low-conf/sampled to review queue."""
    limit = max_per_slot if max_per_slot is not None else int(os.environ.get("GROQ_LABEL_MAX_PER_SLOT", "10") or "10")
    cache = _load_cache()
    cache_dirty = False

    pseudo_labelled = 0
    queued_for_review = 0
    cache_hits = 0
    llm_calls = 0
    skipped = 0

    for post in posts:
        if post.get("data_origin", "real") != "real":
            skipped += 1
            continue
        if post.get("labelled_source") in ("human_verified", "llm_pseudo"):
            continue
        text = str(post.get("caption") or post.get("clean_text") or "").strip()
        if not text:
            skipped += 1
            continue

        ck = _cache_key("all", text)
        result = cache.get(ck)
        if result is not None:
            cache_hits += 1
        else:
            if llm_calls >= limit:
                continue
            caller = llm_fn or (lambda t, d: _call_groq_label(t, domain=d))
            result = caller(text, domain)
            llm_calls += 1
            if result:
                cache[ck] = result
                cache_dirty = True

        if not result:
            # Enqueue for human review if LLM failed/unavailable
            log_prediction(
                task="category",
                text=text,
                domain=domain,
                label="educational",
                confidence=0.0,
                source="unlabelled",
                model_version="groq_llm_1.0",
                threshold=PSEUDO_CONFIDENCE_THRESHOLD,
            )
            queued_for_review += 1
            continue

        conf = float(result.get("confidence") or 0.0)
        cat = str(result.get("category") or "").strip().lower()
        fmt = str(result.get("format") or "").strip().lower()
        hk = str(result.get("hook") or "").strip().lower()

        if cat not in CATEGORY_CLASSES:
            cat = "educational"
        if fmt not in FORMAT_CLASSES:
            fmt = "other"
        if hk not in HOOK_CLASSES:
            hk = "other"

        now_iso = datetime.now(timezone.utc).isoformat()
        if conf >= PSEUDO_CONFIDENCE_THRESHOLD:
            # High-confidence pseudo-label -> log prediction for retrain.py 20% cap
            for task_name, lbl in (("category", cat), ("format", fmt), ("hook", hk)):
                log_prediction(
                    task=task_name,
                    text=text,
                    domain=domain,
                    label=lbl,
                    confidence=conf,
                    source="llm",
                    model_version="groq_llm_1.0",
                    threshold=PSEUDO_CONFIDENCE_THRESHOLD,
                )
            updated = {
                **post,
                "category": cat,
                "format": fmt,
                "hook_type": hk,
                "llm_confidence": round(conf, 4),
                "labelled_source": "llm_pseudo",
                "labelled_at": now_iso,
            }
            pseudo_labelled += 1
        else:
            # Low confidence -> human review queue
            log_prediction(
                task="category",
                text=text,
                domain=domain,
                label=cat,
                confidence=conf,
                source="llm",
                model_version="groq_llm_1.0",
                threshold=PSEUDO_CONFIDENCE_THRESHOLD,
            )
            updated = {
                **post,
                "category": cat,
                "format": fmt,
                "hook_type": hk,
                "llm_confidence": round(conf, 4),
                "labelled_source": "needs_review",
                "labelled_at": now_iso,
            }
            queued_for_review += 1

        if store_instance is not None and post.get("post_id"):
            store_instance.upsert_one(
                "processed_posts",
                {"post_id": post["post_id"], "brand_id": post.get("brand_id", "default")},
                updated,
            )

    if cache_dirty:
        _save_cache(cache)

    return {
        "pseudo_labelled": pseudo_labelled,
        "queued_for_review": queued_for_review,
        "cache_hits": cache_hits,
        "llm_calls": llm_calls,
        "skipped": skipped,
    }


def _gold_csv_for_task(task: str, gold_dir: Path = GOLD_DIR) -> Path:
    resolved_dir = get_gold_dir(gold_dir)
    t = task.strip().lower()
    if t == "sentiment":
        return resolved_dir / "real_comments.csv"
    if t == "hook":
        return resolved_dir / "real_hooks.csv"
    return resolved_dir / "real_posts.csv"


def count_real_gold_rows(task: str, gold_dir: Path = GOLD_DIR) -> int:
    path = _gold_csv_for_task(task, gold_dir=gold_dir)
    if not path.exists():
        return 0
    classes = allowed_labels(task) or set()
    t = task.strip().lower()
    count = 0
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            txt = (row.get("text") or row.get("caption") or row.get("hook") or "").strip()
            if t == "hook":
                raw_lbl = row.get("hook_type") or row.get("label") or ""
            else:
                raw_lbl = row.get("label") or row.get(t) or ""
            lbl = raw_lbl.strip().lower()
            if txt and lbl in classes:
                count += 1
    return count


def append_to_real_gold_if_needed(
    task: str,
    text: str,
    label: str,
    domain: str = "other",
    data_origin: str = "real",
    annotator_1: str = "admin",
    annotator_2: str = "",
    gold_dir: Path = GOLD_DIR,
    target_rows: int = MIN_REAL_GOLD_ROWS,
) -> bool:
    """Stratified-sample real verified rows into real gold CSV until target_rows is reached.

    HARD RULE: Never writes rows with data_origin != 'real'.
    """
    if data_origin != "real":
        raise ValueError("HARD RULE VIOLATION: non-real data_origin cannot be added to real gold set.")

    t = task.strip().lower()
    classes = allowed_labels(t)
    if not classes or label.strip().lower() not in classes:
        return False

    path = _gold_csv_for_task(t, gold_dir=gold_dir)
    path.parent.mkdir(parents=True, exist_ok=True)

    existing_rows: list[dict[str, str]] = []
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as f:
            existing_rows = list(csv.DictReader(f))

    if len(existing_rows) >= target_rows:
        return False

    norm = _normalize_text(text)
    for r in existing_rows:
        existing_txt = r.get("caption") or r.get("text") or r.get("hook") or ""
        if _normalize_text(existing_txt) == norm:
            return False

    # Stratified guard: don't let one class exceed 2x the average target per class
    per_class_cap = max(5, int((target_rows / max(1, len(classes))) * 1.5))
    lbl_col = t if t in ("category", "format") else "label"
    cls_counts = Counter((r.get(lbl_col) or r.get("label") or "").strip().lower() for r in existing_rows)
    if cls_counts.get(label.strip().lower(), 0) >= per_class_cap:
        return False

    if t in ("category", "format"):
        fieldnames = ["id", "domain", "caption", "category", "format", "media_type", "annotator_1", "annotator_2"]
        new_row = {
            "id": f"real_{len(existing_rows) + 1}",
            "domain": domain,
            "caption": text,
            "category": label if t == "category" else "",
            "format": label if t == "format" else "",
            "media_type": "UNKNOWN",
            "annotator_1": annotator_1,
            "annotator_2": annotator_2,
        }
    elif t == "hook":
        fieldnames = ["id", "domain", "hook", "label", "annotator_1", "annotator_2"]
        new_row = {
            "id": f"real_{len(existing_rows) + 1}",
            "domain": domain,
            "hook": text,
            "label": label,
            "annotator_1": annotator_1,
            "annotator_2": annotator_2,
        }
    else:
        fieldnames = ["id", "domain", "text", "label", "annotator_1", "annotator_2"]
        new_row = {
            "id": f"real_{len(existing_rows) + 1}",
            "domain": domain,
            "text": text,
            "label": label,
            "annotator_1": annotator_1,
            "annotator_2": annotator_2,
        }

    write_header = not path.exists() or path.stat().st_size == 0
    with _LOCK:
        with path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(new_row)
    return True


def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    """Return (proportion, low, high) 95% Wilson score interval for accuracy."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(p, 4), round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def bootstrap_macro_f1_ci(
    y_true: list[str],
    y_pred: list[str],
    class_order: tuple[str, ...],
    n_boot: int = 200,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (macro_f1, ci_low, ci_high) 95% bootstrap confidence interval."""
    n = len(y_true)
    if n <= 0:
        return 0.0, 0.0, 0.0
    point = float(f1_score(y_true, y_pred, labels=list(class_order), average="macro", zero_division=0))
    rng = random.Random(seed)
    scores: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        bt = [y_true[i] for i in idxs]
        bp = [y_pred[i] for i in idxs]
        scores.append(float(f1_score(bt, bp, labels=list(class_order), average="macro", zero_division=0)))
    scores.sort()
    low = scores[max(0, int(0.025 * len(scores)))]
    high = scores[min(len(scores) - 1, int(0.975 * len(scores)))]
    return round(point, 4), round(low, 4), round(high, 4)


def format_real_gold_metric(score: Optional[float], ci_low: Optional[float], ci_high: Optional[float], n: int) -> str:
    if n < MIN_REAL_GOLD_ROWS or score is None:
        return f"Not enough real data ({n}/{MIN_REAL_GOLD_ROWS})"
    return f"{score:.2f} ({ci_low:.2f} to {ci_high:.2f}), n={n}"
