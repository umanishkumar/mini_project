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


# =============================================================================
# PART A: BATCH LLM-CONSENSUS LABELLING PIPELINE & GROQ BUDGET GOVERNOR
# =============================================================================

_GROQ_WINDOW_CALLS: list[tuple[float, int]] = []  # (timestamp, estimated_tokens)
_GROQ_BUDGET_LOCK = threading.Lock()
_EXHAUSTED_MODELS_UNTIL: dict[str, float] = {}


def _labels_dir() -> Path:
    env_dir = os.environ.get("BRANDPULSE_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / "labels"
    return _ROOT / "data" / "labels"


def get_consensus_path() -> Path:
    return _labels_dir() / "llm_consensus.jsonl"


def get_consensus_dropped_path() -> Path:
    return _labels_dir() / "llm_consensus_dropped.jsonl"


def get_consensus_cache_path() -> Path:
    return _labels_dir() / "llm_consensus_cache.json"


def get_groq_budget_path() -> Path:
    return _labels_dir() / "groq_budget_ledger.json"


def get_groq_limits() -> dict[str, int]:
    """Read Groq free-tier limits from env (defaults: RPM=10, RPD=100, TPM=8000, TPD=200000)."""
    def _int_env(name: str, default: int) -> int:
        raw = os.environ.get(name, str(default)).strip()
        try:
            return max(1, int(raw))
        except ValueError:
            return default

    return {
        "rpm": _int_env("GROQ_RPM", _int_env("GROQ_FREE_RPM", 10)),
        "rpd": _int_env("GROQ_RPD", _int_env("GROQ_FREE_RPD", 100)),
        "tpm": _int_env("GROQ_TPM", _int_env("GROQ_FREE_TPM", 8000)),
        "tpd": _int_env("GROQ_TPD", _int_env("GROQ_FREE_TPD", 200000)),
    }


def _today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def load_groq_budget_ledger(today: Optional[str] = None) -> dict[str, Any]:
    """Load persisted daily Groq usage ledger; automatically resets on a new UTC day."""
    limits = get_groq_limits()
    cur_day = today or _today_utc()
    path = get_groq_budget_path()
    default = {
        "date": cur_day,
        "requests_used": 0,
        "tokens_used": 0,
        "rpd_limit": limits["rpd"],
        "tpd_limit": limits["tpd"],
        "rpm_limit": limits["rpm"],
        "tpm_limit": limits["tpm"],
        "exhausted_today": False,
        "last_call_at": None,
    }
    if not path.exists():
        return default
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("date") != cur_day:
            return default
        data["rpd_limit"] = limits["rpd"]
        data["tpd_limit"] = limits["tpd"]
        data["rpm_limit"] = limits["rpm"]
        data["tpm_limit"] = limits["tpm"]
        data["exhausted_today"] = (
            int(data.get("requests_used", 0)) >= limits["rpd"]
            or int(data.get("tokens_used", 0)) >= limits["tpd"]
        )
        return data
    except Exception:
        return default


def _save_groq_budget_ledger(data: dict[str, Any]) -> None:
    path = get_groq_budget_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _GROQ_BUDGET_LOCK:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _estimate_tokens(text: str) -> int:
    # Conservative approximation (~4 chars per token + overhead)
    return max(1, int(len(text or "") / 3.8) + 64)


def _is_groq_unlimited() -> bool:
    raw = os.environ.get("GROQ_UNLIMITED", "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    # If caller explicitly set GROQ_RPD or GROQ_TPD (e.g. in tests), honor those limits.
    if os.environ.get("GROQ_RPD", "").strip() or os.environ.get("GROQ_TPD", "").strip():
        return False
    return True


def check_and_pace_groq_budget(
    estimated_tokens: int,
    sleep_fn: Callable[[float], None] = time.sleep,
    now_fn: Callable[[], float] = time.time,
    today: Optional[str] = None,
) -> tuple[bool, Optional[str]]:
    """Enforce daily RPD/TPD and per-minute RPM/TPM pacing when limits are enabled.

    When GROQ_UNLIMITED=true (or no explicit GROQ_RPD/GROQ_TPD cap is set),
    calls proceed without local blocking and rely on HTTP 429 backoff if needed.
    """
    global _GROQ_WINDOW_CALLS
    if _is_groq_unlimited():
        return True, None

    limits = get_groq_limits()
    ledger = load_groq_budget_ledger(today=today)

    if int(ledger.get("requests_used", 0)) + 1 > limits["rpd"]:
        ledger["exhausted_today"] = True
        _save_groq_budget_ledger(ledger)
        return False, "daily_rpd_exhausted"

    if int(ledger.get("tokens_used", 0)) + estimated_tokens > limits["tpd"]:
        ledger["exhausted_today"] = True
        _save_groq_budget_ledger(ledger)
        return False, "daily_tpd_exhausted"

    now = now_fn()
    with _GROQ_BUDGET_LOCK:
        _GROQ_WINDOW_CALLS = [(ts, tok) for ts, tok in _GROQ_WINDOW_CALLS if now - ts < 60.0]
        min_interval = 60.0 / max(1, limits["rpm"])
        if _GROQ_WINDOW_CALLS:
            last_ts = _GROQ_WINDOW_CALLS[-1][0]
            elapsed = now - last_ts
            if elapsed < min_interval:
                sleep_fn(min_interval - elapsed)
                now = now_fn()
                _GROQ_WINDOW_CALLS = [(ts, tok) for ts, tok in _GROQ_WINDOW_CALLS if now - ts < 60.0]

        used_rpm = len(_GROQ_WINDOW_CALLS)
        used_tpm = sum(tok for _, tok in _GROQ_WINDOW_CALLS)
        while _GROQ_WINDOW_CALLS and (used_rpm >= limits["rpm"] or (used_tpm + estimated_tokens) > limits["tpm"]):
            oldest_ts = _GROQ_WINDOW_CALLS[0][0]
            wait_sec = max(1.0, 60.5 - (now - oldest_ts))
            sleep_fn(min(wait_sec, 62.0))
            now = now_fn()
            _GROQ_WINDOW_CALLS = [(ts, tok) for ts, tok in _GROQ_WINDOW_CALLS if now - ts < 60.0]
            used_rpm = len(_GROQ_WINDOW_CALLS)
            used_tpm = sum(tok for _, tok in _GROQ_WINDOW_CALLS)

        _GROQ_WINDOW_CALLS.append((now, estimated_tokens))

    return True, None


def _record_groq_usage(tokens_used: int, today: Optional[str] = None) -> dict[str, Any]:
    ledger = load_groq_budget_ledger(today=today)
    ledger["requests_used"] = int(ledger.get("requests_used", 0)) + 1
    ledger["tokens_used"] = int(ledger.get("tokens_used", 0)) + int(max(1, tokens_used))
    ledger["last_call_at"] = datetime.now(timezone.utc).isoformat()
    ledger["exhausted_today"] = (
        ledger["requests_used"] >= ledger["rpd_limit"]
        or ledger["tokens_used"] >= ledger["tpd_limit"]
    )
    _save_groq_budget_ledger(ledger)
    return ledger


def _norm_ws(text: str) -> str:
    return " ".join(str(text or "").lower().split())


def is_evidence_quote_valid(quote: Any, caption: str, min_len: int = 3) -> bool:
    """Return True iff quote is a non-empty normalized substring of caption."""
    q = _norm_ws(str(quote or ""))
    c = _norm_ws(str(caption or ""))
    if not q or len(q) < min_len or not c:
        return False
    return q in c


def _build_batch_prompt(posts: list[dict[str, Any]], pass_num: int) -> str:
    from labels_config import get_task_classes

    cat_classes = list(get_task_classes("category"))
    fmt_classes = list(get_task_classes("format"))
    hk_classes = list(get_task_classes("hook"))

    items_block = []
    for p in posts:
        pid = str(p.get("post_id") or p.get("id") or "")
        cap = str(p.get("caption") or p.get("clean_text") or "")[:600]
        dom = str(p.get("domain") or "other")
        items_block.append({"post_id": pid, "domain": dom, "caption": cap})

    if pass_num == 1:
        intro = (
            "You are labelling a batch of real Instagram posts for content strategy. "
            "For EVERY post, assign category (purpose), format (presentation style), and hook (opening line tactic). "
            "Copy evidence_quote VERBATIM as an exact substring from that post's caption (never paraphrase or invent)."
        )
    else:
        intro = (
            "Independent verification pass: carefully audit each Instagram caption below and classify its "
            "primary purpose (category), delivery style (format), and first-line attention tactic (hook). "
            "Select the single best label from each allowed list and quote an EXACT verbatim phrase from the caption in evidence_quote."
        )

    schema_note = (
        f"Allowed category: {cat_classes}\n"
        f"Allowed format: {fmt_classes}\n"
        f"Allowed hook: {hk_classes}\n\n"
        "Return ONLY strict JSON object with key \"items\" containing one object per post:\n"
        "{\n"
        '  "items": [\n'
        "    {\n"
        '      "post_id": "<exact post_id>",\n'
        '      "category": {"label": "<allowed>", "confidence": 0.0-1.0, "evidence_quote": "<verbatim substring>", "explanation": "<max 8 words>"},\n'
        '      "format": {"label": "<allowed>", "confidence": 0.0-1.0, "evidence_quote": "<verbatim substring>", "explanation": "<max 8 words>"},\n'
        '      "hook": {"label": "<allowed>", "confidence": 0.0-1.0, "evidence_quote": "<verbatim substring>", "explanation": "<max 8 words>"}\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        f"Posts JSON:\n{json.dumps(items_block, ensure_ascii=False)}"
    )
    return f"{intro}\n\n{schema_note}"


def _call_groq_batch(
    posts: list[dict[str, Any]],
    pass_num: int,
    model: str,
    http_post: Optional[Callable[..., Any]] = None,
    max_retries: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
    today: Optional[str] = None,
) -> tuple[Optional[list[dict[str, Any]]], Optional[str]]:
    """Call Groq for a batch of posts with RPM/TPM/RPD/TPD pacing and 429 exponential backoff."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key and http_post is None:
        return None, "missing_groq_api_key"

    prompt = _build_batch_prompt(posts, pass_num=pass_num)
    est_tokens = _estimate_tokens(prompt) + len(posts) * 180

    ok, budget_err = check_and_pace_groq_budget(est_tokens, sleep_fn=sleep_fn, today=today)
    if not ok:
        return None, budget_err

    poster = http_post or requests.post
    fallback_models = [
        m.strip()
        for m in os.environ.get("LABELLER_FALLBACK_MODELS", "openai/gpt-oss-20b").split(",")
        if m.strip() and m.strip() != model
    ]
    now_ts = time.time()
    models_to_try = [
        m for m in ([model] + fallback_models)
        if _EXHAUSTED_MODELS_UNTIL.get(m, 0.0) <= now_ts
    ] or ([model] + fallback_models)

    for active_model in models_to_try:
        use_json_format = True
        for attempt in range(max_retries + 1):
            try:
                req_payload: dict[str, Any] = {
                    "model": active_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0 if pass_num == 1 else 0.1,
                    "max_tokens": min(4000, max(1200, len(posts) * 350)),
                }
                if use_json_format:
                    req_payload["response_format"] = {"type": "json_object"}
                resp = poster(
                    GROQ_API_BASE,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=req_payload,
                    timeout=30,
                )
                status = int(getattr(resp, "status_code", 200 if getattr(resp, "ok", False) else 500))
                if status == 400 and use_json_format and attempt < max_retries:
                    use_json_format = False
                    continue
                if status == 429 or status >= 500:
                    headers = getattr(resp, "headers", None) or {}
                    rem_req = headers.get("x-ratelimit-remaining-requests") if isinstance(headers, dict) else None
                    # If daily quota for this model is 0, cache cooldown and immediately try next fallback model
                    if status == 429 and str(rem_req) == "0":
                        _EXHAUSTED_MODELS_UNTIL[active_model] = time.time() + 300.0
                        if active_model != models_to_try[-1]:
                            break
                    if attempt < max_retries:
                        retry_after = None
                        if isinstance(headers, dict):
                            ra = headers.get("retry-after") or headers.get("Retry-After")
                            if ra:
                                try:
                                    retry_after = float(ra)
                                except ValueError:
                                    retry_after = None
                        delay = min(retry_after if retry_after is not None else (2.0 * (2 ** attempt)), 10.0)
                        sleep_fn(delay)
                        continue
                    if active_model != models_to_try[-1]:
                        break
                    return None, f"http_{status}"
                if not getattr(resp, "ok", False):
                    return None, f"http_{status}"

                body = resp.json()
                usage = body.get("usage") if isinstance(body, dict) else None
                actual_tokens = int(usage.get("total_tokens") or est_tokens) if isinstance(usage, dict) else est_tokens
                _record_groq_usage(actual_tokens, today=today)

                content = str(body["choices"][0]["message"]["content"] or "").strip()
                if content.startswith("```"):
                    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE | re.DOTALL).strip()
                parsed = json.loads(content)
                items = parsed.get("items") if isinstance(parsed, dict) else parsed
                if not isinstance(items, list):
                    return None, "invalid_json_items"
                return items, None
            except Exception as exc:
                if attempt < max_retries:
                    sleep_fn(min(2.0 * (2 ** attempt), 10.0))
                    continue
                if active_model != models_to_try[-1]:
                    break
                return None, f"request_error:{type(exc).__name__}"
    return None, "max_retries_exceeded"


def _parse_task_entry(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {"label": "", "confidence": 0.0, "evidence_quote": "", "explanation": ""}
    try:
        conf = float(raw.get("confidence") or 0.0)
    except (TypeError, ValueError):
        conf = 0.0
    conf = max(0.0, min(1.0, conf))
    return {
        "label": str(raw.get("label") or "").strip().lower(),
        "confidence": conf,
        "evidence_quote": str(raw.get("evidence_quote") or "").strip(),
        "explanation": str(raw.get("explanation") or "").strip()[:240],
    }


def _append_jsonl_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_consensus_cache() -> dict[str, Any]:
    path = get_consensus_cache_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_consensus_cache(cache: dict[str, Any]) -> None:
    path = get_consensus_cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_protected_eval_texts() -> set[str]:
    """Load normalized gold & audit texts so they are never sent to Groq or written to training."""
    protected: set[str] = set()
    gold_dir = get_gold_dir()
    audit_env = os.environ.get("BRANDPULSE_AUDIT_DIR", "").strip()
    audit_dir = Path(audit_env) if audit_env else (_ROOT / "data" / "audit")

    for d in (gold_dir, audit_dir):
        if not d.exists():
            continue
        for fp in sorted(d.glob("*.csv")):
            try:
                with fp.open("r", encoding="utf-8", newline="") as f:
                    for row in csv.DictReader(f):
                        for col in ("text", "caption", "hook"):
                            val = row.get(col)
                            if val and val.strip():
                                protected.add(_norm_ws(val))
            except Exception:
                continue
    return protected


def _load_existing_consensus_by_hash() -> dict[str, set[str]]:
    """Map (task|norm_text) -> set of existing labels for duplicate/contradiction detection."""
    out: dict[str, set[str]] = {}
    path = get_consensus_path()
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            k = f"{str(r.get('task') or '').lower()}|{_norm_ws(str(r.get('text') or ''))}"
            lbl = str(r.get("label") or "").strip().lower()
            if lbl:
                out.setdefault(k, set()).add(lbl)
        except Exception:
            continue
    return out


def label_posts_consensus_batch(
    posts: list[dict[str, Any]],
    tasks: tuple[str, ...] = ("category", "format", "hook"),
    batch_size: Optional[int] = None,
    min_confidence: Optional[float] = None,
    pass1_fn: Optional[Callable[[list[dict[str, Any]]], tuple[Optional[list[dict[str, Any]]], Optional[str]]]] = None,
    pass2_fn: Optional[Callable[[list[dict[str, Any]]], tuple[Optional[list[dict[str, Any]]], Optional[str]]]] = None,
    http_post: Optional[Callable[..., Any]] = None,
    store_instance=None,
    sleep_fn: Callable[[float], None] = time.sleep,
    today: Optional[str] = None,
) -> dict[str, Any]:
    """Run 2-pass batch LLM-consensus labelling (default 10 posts/call) with strict quality filter.

    Keeps a (post, task) row ONLY when:
      1. data_origin == 'real'
      2. Both passes return a valid allowed label from config/labels.yaml
      3. Both passes agree on the label
      4. Both passes have confidence >= min_confidence (default 0.80)
      5. evidence_quote is a verbatim normalized substring of the caption
      6. No contradictory duplicate label already exists for the same text
    """
    from labels_config import get_labels_version, get_task_classes

    b_size = max(1, int(batch_size or os.environ.get("GROQ_LABEL_BATCH_SIZE", "5") or "5"))
    conf_th = float(
        min_confidence
        if min_confidence is not None
        else (os.environ.get("CONSENSUS_MIN_CONFIDENCE", "0.80") or "0.80")
    )
    model_1 = os.environ.get("LABELLER_MODEL_1", GROQ_MODEL).strip() or GROQ_MODEL
    model_2 = os.environ.get("LABELLER_MODEL_2", model_1).strip() or model_1
    labels_ver = get_labels_version()
    allowed_map = {t: set(get_task_classes(t)) for t in tasks}

    cache = _load_consensus_cache()
    cache_dirty = False
    existing_labels = _load_existing_consensus_by_hash()
    protected_texts = _load_protected_eval_texts()

    kept_count = 0
    dropped_count = 0
    cache_hits = 0
    stopped_reason: Optional[str] = None
    dropped_reasons: Counter[str] = Counter()
    task_kept: Counter[str] = Counter()
    task_total: Counter[str] = Counter()
    domain_kept: Counter[str] = Counter()
    domain_total: Counter[str] = Counter()
    now_iso = datetime.now(timezone.utc).isoformat()

    # Optional ML comparison (never fails if model missing)
    ml_reg = None
    try:
        from ml.classifiers import classifier_registry
        ml_reg = classifier_registry
    except Exception:
        ml_reg = None

    # Filter real non-empty posts and check cache first
    uncached: list[dict[str, Any]] = []
    cached_pairs: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []

    for p in posts or []:
        if not isinstance(p, dict):
            continue
        pid = str(p.get("post_id") or p.get("id") or "")
        dom = str(p.get("domain") or "other").strip().lower() or "other"
        origin = str(p.get("data_origin") or "real").strip().lower()
        caption = str(p.get("caption") or p.get("clean_text") or "").strip()

        if origin != "real":
            for t in tasks:
                dropped_count += 1
                dropped_reasons["non_real_origin"] += 1
                task_total[t] += 1
                domain_total[dom] += 1
                _append_jsonl_row(
                    get_consensus_dropped_path(),
                    {"post_id": pid, "task": t, "domain": dom, "reject_reason": "non_real_origin", "quality_bucket": "invalid", "dropped_at": now_iso},
                )
            continue

        if not caption:
            for t in tasks:
                dropped_count += 1
                dropped_reasons["empty_caption"] += 1
                task_total[t] += 1
                domain_total[dom] += 1
                _append_jsonl_row(
                    get_consensus_dropped_path(),
                    {"post_id": pid, "task": t, "domain": dom, "reject_reason": "empty_caption", "quality_bucket": "invalid", "dropped_at": now_iso},
                )
            continue

        if _norm_ws(caption) in protected_texts:
            # Never send gold/audit rows to consensus training pool
            for t in tasks:
                dropped_count += 1
                dropped_reasons["protected_eval_row"] += 1
                task_total[t] += 1
                domain_total[dom] += 1
            continue

        ch = hashlib.sha256(f"{labels_ver}|{model_1}|{model_2}|{_norm_ws(caption)}".encode("utf-8")).hexdigest()[:24]
        cached_item = cache.get(ch)
        if isinstance(cached_item, dict) and "p1" in cached_item and "p2" in cached_item:
            cache_hits += 1
            cached_pairs.append((p, cached_item["p1"], cached_item["p2"]))
        else:
            uncached.append({**p, "_cache_key": ch})

    def _evaluate_pair(post: dict[str, Any], p1_item: dict[str, Any], p2_item: dict[str, Any]) -> None:
        nonlocal kept_count, dropped_count
        pid = str(post.get("post_id") or post.get("id") or "")
        dom = str(post.get("domain") or "other").strip().lower() or "other"
        caption = str(post.get("caption") or post.get("clean_text") or "").strip()
        ts_val = post.get("published_at") or post.get("timestamp") or post.get("collected_at") or now_iso
        updated_fields: dict[str, Any] = {}

        for t in tasks:
            task_total[t] += 1
            domain_total[dom] += 1
            e1 = _parse_task_entry(p1_item.get(t))
            e2 = _parse_task_entry(p2_item.get(t))
            allowed = allowed_map[t]

            reject_reason: Optional[str] = None
            quality_bucket = "high_quality"

            if not e1["label"] or not e2["label"]:
                reject_reason = "missing_from_batch"
                quality_bucket = "uncertain"
            elif e1["label"] not in allowed or e2["label"] not in allowed:
                reject_reason = "invalid_label"
                quality_bucket = "invalid"
            elif e1["label"] != e2["label"]:
                reject_reason = "disagreement"
                quality_bucket = "uncertain"
            elif min(e1["confidence"], e2["confidence"]) < conf_th:
                reject_reason = "low_confidence"
                quality_bucket = "uncertain"
            elif not e1["evidence_quote"]:
                reject_reason = "missing_quote"
                quality_bucket = "invalid"
            elif not is_evidence_quote_valid(e1["evidence_quote"], caption):
                reject_reason = "fake_evidence_quote"
                quality_bucket = "invalid"
            else:
                dup_key = f"{t}|{_norm_ws(caption)}"
                prev_set = existing_labels.get(dup_key) or set()
                if prev_set and e1["label"] not in prev_set:
                    reject_reason = "contradictory_duplicate"
                    quality_bucket = "invalid"

            if reject_reason:
                dropped_count += 1
                dropped_reasons[reject_reason] += 1
                _append_jsonl_row(
                    get_consensus_dropped_path(),
                    {
                        "post_id": pid,
                        "task": t,
                        "domain": dom,
                        "text": caption[:500],
                        "pass1_label": e1["label"],
                        "pass2_label": e2["label"],
                        "pass1_confidence": round(e1["confidence"], 4),
                        "pass2_confidence": round(e2["confidence"], 4),
                        "evidence_quote": e1["evidence_quote"][:240],
                        "reject_reason": reject_reason,
                        "quality_bucket": quality_bucket,
                        "model_1": model_1,
                        "model_2": model_2,
                        "dropped_at": now_iso,
                    },
                )
                continue

            # Optional ML comparison (advisory only)
            ml_label = None
            ml_agrees = None
            if ml_reg is not None:
                try:
                    if t == "category":
                        ml_label = ml_reg.predict_category(caption, domain=dom).get("label")
                    elif t == "format":
                        ml_label = ml_reg.predict_format(caption, media_type=str(post.get("media_type") or "UNKNOWN"), domain=dom).get("label")
                    elif t == "hook":
                        ml_label = ml_reg.predict_hook(caption, domain=dom).get("label")
                    if ml_label:
                        ml_agrees = (str(ml_label).lower() == e1["label"])
                except Exception:
                    ml_label = None

            row = {
                "post_id": pid,
                "task": t,
                "domain": dom,
                "text": caption[:800],
                "label": e1["label"],
                "pass1_label": e1["label"],
                "pass2_label": e2["label"],
                "pass1_confidence": round(e1["confidence"], 4),
                "pass2_confidence": round(e2["confidence"], 4),
                "confidence": round(min(e1["confidence"], e2["confidence"]), 4),
                "evidence_quote": e1["evidence_quote"][:240],
                "explanation": e1["explanation"] or e2["explanation"],
                "label_source": "llm_consensus",
                "quality_bucket": "high_quality",
                "data_origin": "real",
                "model_1": model_1,
                "model_2": model_2,
                "model_version": f"{model_1}+{model_2}",
                "labels_version": labels_ver,
                "ml_label": ml_label,
                "ml_agrees": ml_agrees,
                "published_at": str(ts_val),
                "labelled_at": now_iso,
            }
            _append_jsonl_row(get_consensus_path(), row)
            existing_labels.setdefault(f"{t}|{_norm_ws(caption)}", set()).add(e1["label"])
            kept_count += 1
            task_kept[t] += 1
            domain_kept[dom] += 1
            updated_fields[t if t != "hook" else "hook_type"] = e1["label"]

        if store_instance is not None and pid and updated_fields:
            store_instance.upsert_one(
                "processed_posts",
                {"post_id": pid, "brand_id": post.get("brand_id", "default")},
                {
                    **post,
                    **updated_fields,
                    "labelled_source": "llm_consensus",
                    "labelled_at": now_iso,
                },
            )

    # First evaluate cached entries
    for post, p1_item, p2_item in cached_pairs:
        _evaluate_pair(post, p1_item, p2_item)

    # Then call Groq in batches of batch_size (default 10)
    for start in range(0, len(uncached), b_size):
        batch = uncached[start : start + b_size]
        c1 = pass1_fn or (lambda b: _call_groq_batch(b, pass_num=1, model=model_1, http_post=http_post, sleep_fn=sleep_fn, today=today))
        p1_items, err1 = c1(batch)
        if err1:
            stopped_reason = err1
            break

        c2 = pass2_fn or (lambda b: _call_groq_batch(b, pass_num=2, model=model_2, http_post=http_post, sleep_fn=sleep_fn, today=today))
        p2_items, err2 = c2(batch)
        if err2:
            stopped_reason = err2
            break

        p1_map = {str(it.get("post_id") or ""): it for it in (p1_items or []) if isinstance(it, dict)}
        p2_map = {str(it.get("post_id") or ""): it for it in (p2_items or []) if isinstance(it, dict)}

        for idx, post in enumerate(batch):
            pid = str(post.get("post_id") or post.get("id") or "")
            p1_item = p1_map.get(pid) or ((p1_items or [])[idx] if p1_items and idx < len(p1_items) else {})
            p2_item = p2_map.get(pid) or ((p2_items or [])[idx] if p2_items and idx < len(p2_items) else {})
            if isinstance(p1_item, dict) and isinstance(p2_item, dict):
                ck = post.get("_cache_key")
                if ck:
                    cache[ck] = {"p1": p1_item, "p2": p2_item}
                    cache_dirty = True
                _evaluate_pair(post, p1_item, p2_item)

    if cache_dirty:
        _save_consensus_cache(cache)

    keep_rate_by_task = {
        t: round(100.0 * task_kept[t] / task_total[t], 1) if task_total[t] > 0 else None
        for t in tasks
    }
    keep_rate_by_domain = {
        d: round(100.0 * domain_kept[d] / domain_total[d], 1) if domain_total[d] > 0 else None
        for d in sorted(domain_total.keys())
    }

    return {
        "rows_kept": kept_count,
        "rows_dropped": dropped_count,
        "cache_hits": cache_hits,
        "stopped_reason": stopped_reason,
        "dropped_by_reason": dict(dropped_reasons),
        "keep_rate_by_task_pct": keep_rate_by_task,
        "keep_rate_by_domain_pct": keep_rate_by_domain,
        "groq_budget": load_groq_budget_ledger(today=today),
        "batch_size": b_size,
        "min_confidence": conf_th,
        "model_1": model_1,
        "model_2": model_2,
    }


def get_consensus_summary() -> dict[str, Any]:
    """Summarize stored llm_consensus and dropped rows for /admin/pipeline."""
    kept_path = get_consensus_path()
    drop_path = get_consensus_dropped_path()
    task_kept: Counter[str] = Counter()
    task_drop: Counter[str] = Counter()
    dom_kept: Counter[str] = Counter()
    dom_drop: Counter[str] = Counter()
    drop_reasons: Counter[str] = Counter()

    if kept_path.exists():
        for line in kept_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                task_kept[str(r.get("task") or "unknown")] += 1
                dom_kept[str(r.get("domain") or "other")] += 1
            except Exception:
                continue

    if drop_path.exists():
        for line in drop_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                task_drop[str(r.get("task") or "unknown")] += 1
                dom_drop[str(r.get("domain") or "other")] += 1
                drop_reasons[str(r.get("reject_reason") or "unknown")] += 1
            except Exception:
                continue

    total_kept = sum(task_kept.values())
    total_dropped = sum(task_drop.values())
    all_tasks = sorted(set(task_kept.keys()) | set(task_drop.keys()) | {"category", "format", "hook"})
    all_domains = sorted(set(dom_kept.keys()) | set(dom_drop.keys()))

    return {
        "rows_labelled": total_kept + total_dropped,
        "rows_kept": total_kept,
        "rows_dropped": total_dropped,
        "dropped_by_reason": dict(drop_reasons),
        "per_task": {
            t: {
                "kept": task_kept[t],
                "dropped": task_drop[t],
                "keep_rate_pct": round(100.0 * task_kept[t] / (task_kept[t] + task_drop[t]), 1)
                if (task_kept[t] + task_drop[t]) > 0 else None,
            }
            for t in all_tasks
        },
        "per_domain": {
            d: {
                "kept": dom_kept[d],
                "dropped": dom_drop[d],
                "keep_rate_pct": round(100.0 * dom_kept[d] / (dom_kept[d] + dom_drop[d]), 1)
                if (dom_kept[d] + dom_drop[d]) > 0 else None,
            }
            for d in all_domains
        },
        "groq_budget": load_groq_budget_ledger(),
    }
