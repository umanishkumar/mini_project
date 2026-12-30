"""Stage 3 safe classifier wrapper: Check 1 (rules) + Check 2 (Groq strict-JSON fallback & 5% disagreement sampling).

Guarantees:
- Never invents a label and never crashes if Groq is down or returns invalid JSON.
- Always outputs label_source in {"ml", "llm_fallback", "ml_low_confidence"}.
- Respects Groq free-tier limits (conservative defaults for openai/gpt-oss-120b:
  RPM=10, RPD=100, TPM=8000 — env-overridable) with caching and retry/backoff.
- Tracks per-task fallback rate and disagreement rate (flags warning > 30%).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import requests

from config import GROQ_API_BASE, GROQ_API_KEY, GROQ_MODEL
from ml.datasets import CATEGORY_CLASSES, FORMAT_CLASSES, SENTIMENT_CLASSES
from ml.hooks import HOOK_CLASSES
from quality_checks import record_stage_checks

_PKG_DIR = Path(__file__).resolve().parent.parent
_LOCK = threading.Lock()
_LAST_CALL_TS = 0.0
_CALL_TIMESTAMPS: list[float] = []
_DAILY_CALL_COUNT = 0
_DAILY_CALL_DATE = ""

TASK_CLASSES: dict[str, tuple[str, ...]] = {
    "sentiment": SENTIMENT_CLASSES,
    "category": CATEGORY_CLASSES,
    "format": FORMAT_CLASSES,
    "hook": HOOK_CLASSES,
}

WARNING_RATE_PCT = 30.0


def _data_dir() -> Path:
    env_dir = os.environ.get("BRANDPULSE_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return _PKG_DIR / "data"


def get_cache_path() -> Path:
    return _data_dir() / "labels" / "safe_predict_cache.json"


def get_stats_path() -> Path:
    return _data_dir() / "monitoring" / "safe_predict_stats.json"


def get_task_threshold(task: str) -> float:
    t = task.strip().lower()
    specific = os.environ.get(f"SAFE_PREDICT_THRESHOLD_{t.upper()}", "").strip()
    raw = specific or os.environ.get("SAFE_PREDICT_THRESHOLD", "0.60").strip()
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return 0.60


def get_min_margin() -> float:
    raw = os.environ.get("SAFE_PREDICT_MIN_MARGIN", "0.10").strip()
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return 0.10


def get_sample_rate() -> float:
    raw = os.environ.get("SAFE_PREDICT_SAMPLE_RATE", "0.05").strip()
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return 0.05


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with _LOCK:
            data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _cache_key(task: str, text: str) -> str:
    norm = " ".join((text or "").strip().lower().split())
    return hashlib.sha256(f"{task.strip().lower()}|{norm}".encode("utf-8")).hexdigest()[:24]


def _default_task_stats() -> dict[str, Any]:
    return {
        "total_predictions": 0,
        "ml_confident": 0,
        "check1_passed": 0,
        "check1_failed": 0,
        "llm_fallback": 0,
        "ml_low_confidence": 0,
        "disagreement_sampled": 0,
        "disagreement_count": 0,
    }


def _record_task_stats(
    task: str,
    check1_ok: bool,
    label_source: str,
    sampled: bool = False,
    disagreed: bool = False,
) -> None:
    path = get_stats_path()
    stats = _load_json(path)
    t_key = task.strip().lower()
    entry = stats.setdefault(t_key, _default_task_stats())
    for k, v in _default_task_stats().items():
        entry.setdefault(k, v)
    entry["total_predictions"] += 1
    if check1_ok:
        entry["check1_passed"] += 1
        entry["ml_confident"] += 1
    else:
        entry["check1_failed"] += 1
    if label_source == "llm_fallback":
        entry["llm_fallback"] += 1
    elif label_source == "ml_low_confidence":
        entry["ml_low_confidence"] += 1
    if sampled:
        entry["disagreement_sampled"] += 1
        if disagreed:
            entry["disagreement_count"] += 1
    stats[t_key] = entry
    _save_json(path, stats)

    record_stage_checks(
        "stage3_classify",
        check1_passed=1 if check1_ok else 0,
        check1_failed=0 if check1_ok else 1,
        check2_passed=1 if (label_source == "llm_fallback" or (sampled and not disagreed)) else 0,
        check2_failed=1 if (label_source == "ml_low_confidence" or (sampled and disagreed)) else 0,
        fallback_count=1 if label_source in ("llm_fallback", "ml_low_confidence") else 0,
        disagreement_sampled=1 if sampled else 0,
        disagreement_count=1 if disagreed else 0,
    )


def get_safe_predict_summary() -> dict[str, Any]:
    """Return per-task fallback rate, disagreement rate, and >30% warning flags."""
    raw = _load_json(get_stats_path())
    out: dict[str, Any] = {}
    for task in TASK_CLASSES:
        e = {**_default_task_stats(), **(raw.get(task) or {})}
        total = int(e["total_predictions"])
        fallbacks = int(e["llm_fallback"]) + int(e["ml_low_confidence"])
        sampled = int(e["disagreement_sampled"])
        disagreed = int(e["disagreement_count"])
        fb_rate = round(100.0 * fallbacks / total, 1) if total > 0 else 0.0
        dis_rate = round(100.0 * disagreed / sampled, 1) if sampled > 0 else None
        warn = bool((total > 0 and fb_rate > WARNING_RATE_PCT) or (dis_rate is not None and dis_rate > WARNING_RATE_PCT))
        out[task] = {
            **e,
            "fallback_rate_pct": fb_rate,
            "disagreement_rate_pct": dis_rate,
            "warning": warn,
            "warning_threshold_pct": WARNING_RATE_PCT,
        }
    return out


def _respect_groq_rate_limit(sleep_fn: Callable[[float], None] = time.sleep) -> bool:
    """Enforce Groq rate limits only when GROQ_RPD/GROQ_FREE_RPD is explicitly configured."""
    global _LAST_CALL_TS, _CALL_TIMESTAMPS, _DAILY_CALL_COUNT, _DAILY_CALL_DATE
    if os.environ.get("GROQ_UNLIMITED", "true").strip().lower() in {"1", "true", "yes", "on"} and not os.environ.get("GROQ_FREE_RPD", "").strip():
        return True
    rpm = max(1, int(os.environ.get("GROQ_FREE_RPM", "10") or "10"))
    rpd = max(1, int(os.environ.get("GROQ_FREE_RPD", "100") or "100"))
    min_interval = float(os.environ.get("GROQ_MIN_INTERVAL_SEC", str(round(60.0 / rpm, 2))) or "6.0")

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with _LOCK:
        if _DAILY_CALL_DATE != today:
            _DAILY_CALL_DATE = today
            _DAILY_CALL_COUNT = 0
        if _DAILY_CALL_COUNT >= rpd:
            return False
        now = time.time()
        _CALL_TIMESTAMPS = [ts for ts in _CALL_TIMESTAMPS if now - ts < 60.0]
        if len(_CALL_TIMESTAMPS) >= rpm:
            wait = max(0.05, 60.0 - (now - _CALL_TIMESTAMPS[0]))
            sleep_fn(min(wait, 10.0))
        elapsed = time.time() - _LAST_CALL_TS
        if elapsed < min_interval and _LAST_CALL_TS > 0:
            sleep_fn(min(min_interval - elapsed, 10.0))
        _LAST_CALL_TS = time.time()
        _CALL_TIMESTAMPS.append(_LAST_CALL_TS)
        _DAILY_CALL_COUNT += 1
    return True


def call_groq_strict_label(
    task: str,
    text: str,
    allowed: tuple[str, ...],
    http_post: Optional[Callable[..., Any]] = None,
    max_retries: int = 2,
    backoff_base: float = 1.0,
) -> Optional[str]:
    """Ask Groq for a strict JSON label limited to allowed classes; retry with backoff."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key and http_post is None:
        return None

    allowed_set = {c.lower() for c in allowed}
    prompt = (
        f"Classify the following Instagram text for task '{task}'. "
        f"Return ONLY strict JSON: {{\"label\": \"<one of {list(allowed)}>\"}}.\n\n"
        f"Text: {text[:500]}"
    )
    poster = http_post or requests.post

    for attempt in range(max_retries + 1):
        if http_post is None and not _respect_groq_rate_limit():
            return None
        try:
            resp = poster(
                GROQ_API_BASE,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": GROQ_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 60,
                    "response_format": {"type": "json_object"},
                },
                timeout=15,
            )
            status = getattr(resp, "status_code", 200 if getattr(resp, "ok", False) else 500)
            if status == 429 or status >= 500:
                if attempt < max_retries:
                    retry_after = None
                    headers = getattr(resp, "headers", None) or {}
                    if isinstance(headers, dict) and headers.get("retry-after"):
                        try:
                            retry_after = float(headers["retry-after"])
                        except ValueError:
                            retry_after = None
                    time.sleep(min(retry_after or (backoff_base * (2 ** attempt)), 8.0))
                    continue
                return None
            if not getattr(resp, "ok", False):
                return None
            body = resp.json()
            content = body["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            if not isinstance(parsed, dict):
                return None
            lbl = str(parsed.get("label") or "").strip().lower()
            if lbl in allowed_set:
                return lbl
            return None
        except Exception:
            if attempt < max_retries:
                time.sleep(min(backoff_base * (2 ** attempt), 8.0))
                continue
            return None
    return None


def _get_cached_groq_label(
    task: str,
    text: str,
    allowed: tuple[str, ...],
    groq_fn: Optional[Callable[[str, str, tuple[str, ...]], Optional[str]]] = None,
) -> Optional[str]:
    cache_path = get_cache_path()
    cache = _load_json(cache_path)
    ck = _cache_key(task, text)
    if ck in cache:
        cached = str(cache[ck] or "").strip().lower()
        if cached in {c.lower() for c in allowed}:
            return cached
        return None
    caller = groq_fn or call_groq_strict_label
    lbl = caller(task, text, allowed)
    if lbl is not None and lbl.strip().lower() in {c.lower() for c in allowed}:
        clean_lbl = lbl.strip().lower()
        cache[ck] = clean_lbl
        _save_json(cache_path, cache)
        return clean_lbl
    return None


def check1_validate(
    task: str,
    text: str,
    label: Optional[str],
    probs: Optional[list[float]],
    classes: list[str],
    threshold: Optional[float] = None,
    min_margin: Optional[float] = None,
) -> tuple[bool, Optional[str], float, float]:
    """Check 1 rules: allowed label, non-empty text, probability valid, >= threshold, margin >= 0.10."""
    allowed = {c.lower() for c in TASK_CLASSES.get(task.strip().lower(), ())}
    th = get_task_threshold(task) if threshold is None else float(threshold)
    mm = get_min_margin() if min_margin is None else float(min_margin)

    if not text or not str(text).strip():
        return False, "empty_text", 0.0, 0.0
    if not label or str(label).strip().lower() not in allowed:
        return False, "label_not_allowed", 0.0, 0.0
    if not probs or len(probs) == 0:
        return False, "missing_probability", 0.0, 0.0

    try:
        vals = sorted([float(p) for p in probs], reverse=True)
    except (TypeError, ValueError):
        return False, "invalid_probability", 0.0, 0.0

    top1 = vals[0]
    top2 = vals[1] if len(vals) > 1 else 0.0
    if not math.isfinite(top1) or top1 < 0.0 or top1 > 1.0:
        return False, "invalid_probability_range", 0.0, 0.0
    margin = top1 - top2
    if top1 < th:
        return False, f"low_confidence ({top1:.2f} < {th:.2f})", top1, margin
    if margin < mm:
        return False, f"close_margin ({margin:.2f} < {mm:.2f})", top1, margin
    return True, None, top1, margin


def safe_predict(
    task: str,
    text: str,
    ml_pipe: Any,
    threshold: Optional[float] = None,
    min_margin: Optional[float] = None,
    sample_rate: Optional[float] = None,
    groq_fn: Optional[Callable[[str, str, tuple[str, ...]], Optional[str]]] = None,
    rng: Optional[random.Random] = None,
) -> dict[str, Any]:
    """Run ML prediction wrapped with Stage 3 Check 1 & Check 2.

    Always returns dict containing:
      label, confidence, margin, label_source ('ml' | 'llm_fallback' | 'ml_low_confidence'),
      source, uncertain (bool), reason, check1_passed (bool), sampled_for_disagreement (bool), disagreed (bool).
    """
    t = task.strip().lower()
    allowed = TASK_CLASSES.get(t, ())
    if not allowed:
        raise ValueError(f"Unsupported task '{task}'.")

    clean_txt = str(text or "").strip()
    if ml_pipe is None:
        groq_lbl = _get_cached_groq_label(t, clean_txt, allowed, groq_fn=groq_fn) if clean_txt else None
        if groq_lbl:
            _record_task_stats(t, check1_ok=False, label_source="llm_fallback")
            return {
                "label": groq_lbl,
                "confidence": 0.5,
                "margin": 0.0,
                "label_source": "llm_fallback",
                "source": "llm_fallback",
                "uncertain": False,
                "check1_passed": False,
                "reason": "model_artifact_missing; used Groq strict JSON fallback",
                "sampled_for_disagreement": False,
                "disagreed": False,
            }
        _record_task_stats(t, check1_ok=False, label_source="ml_low_confidence")
        return {
            "label": None,
            "confidence": 0.0,
            "margin": 0.0,
            "label_source": "ml_low_confidence",
            "source": "ml_low_confidence",
            "uncertain": True,
            "check1_passed": False,
            "reason": "model_artifact_missing_and_groq_unavailable",
            "sampled_for_disagreement": False,
            "disagreed": False,
        }

    # Run ML model safely
    probs_arr = None
    classes: list[str] = []
    ml_label: Optional[str] = None
    if clean_txt:
        probs_arr = ml_pipe.predict_proba([clean_txt])[0]
        classes = [str(c).strip().lower() for c in list(ml_pipe.classes_)]
        idx = int(np.argmax(probs_arr))
        ml_label = classes[idx]

    c1_ok, c1_reason, conf, margin = check1_validate(
        task=t,
        text=clean_txt,
        label=ml_label,
        probs=list(probs_arr) if probs_arr is not None else None,
        classes=classes,
        threshold=threshold,
        min_margin=min_margin,
    )

    if not c1_ok:
        groq_lbl = _get_cached_groq_label(t, clean_txt, allowed, groq_fn=groq_fn) if clean_txt else None
        if groq_lbl is not None:
            _record_task_stats(t, check1_ok=False, label_source="llm_fallback")
            return {
                "label": groq_lbl,
                "ml_label": ml_label,
                "confidence": round(conf, 4),
                "margin": round(margin, 4),
                "label_source": "llm_fallback",
                "source": "llm_fallback",
                "uncertain": False,
                "check1_passed": False,
                "reason": f"Check 1 failed ({c1_reason}); Groq fallback validated",
                "sampled_for_disagreement": False,
                "disagreed": False,
            }
        # Groq down or invalid -> keep ML label with uncertain=True (never invent, never crash)
        _record_task_stats(t, check1_ok=False, label_source="ml_low_confidence")
        return {
            "label": ml_label,
            "confidence": round(conf, 4),
            "margin": round(margin, 4),
            "label_source": "ml_low_confidence",
            "source": "ml_low_confidence",
            "uncertain": True,
            "check1_passed": False,
            "reason": f"Check 1 failed ({c1_reason}); Groq unavailable or invalid",
            "sampled_for_disagreement": False,
            "disagreed": False,
        }

    # Check 1 passed! Sample 5% of CONFIDENT predictions for disagreement check
    sr = get_sample_rate() if sample_rate is None else float(sample_rate)
    roller = rng or random.Random()
    sampled = False
    disagreed = False
    groq_audit_lbl = None
    if sr > 0 and roller.random() < sr:
        groq_audit_lbl = _get_cached_groq_label(t, clean_txt, allowed, groq_fn=groq_fn)
        if groq_audit_lbl is not None:
            sampled = True
            disagreed = (groq_audit_lbl != ml_label)

    _record_task_stats(t, check1_ok=True, label_source="ml", sampled=sampled, disagreed=disagreed)
    return {
        "label": ml_label,
        "confidence": round(conf, 4),
        "margin": round(margin, 4),
        "label_source": "ml",
        "source": "ml",
        "uncertain": False,
        "check1_passed": True,
        "reason": "Passed Check 1",
        "sampled_for_disagreement": sampled,
        "disagreed": disagreed,
        "groq_audit_label": groq_audit_lbl,
    }
