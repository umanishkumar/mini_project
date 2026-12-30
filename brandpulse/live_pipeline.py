"""Continuous restart-safe live data + training pipeline for BrandPulse.

Run via: python -m brandpulse.live_pipeline
Stops cleanly on Ctrl+C or when a STOP file is created under BRANDPULSE_DATA_DIR.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Callable, Optional

_PKG_DIR = Path(__file__).resolve().parent
_ROOT = _PKG_DIR.parent
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from dotenv import load_dotenv

load_dotenv(_ROOT / ".env")

from budget import check_run_budget, get_budget_status, record_apify_run  # noqa: E402
from collector import collect_for_brand  # noqa: E402
from config import APIFY_RESULTS_PER_HASHTAG  # noqa: E402
from domains import load_domains  # noqa: E402
from labelling import auto_label_posts, get_consensus_summary, label_posts_consensus_batch  # noqa: E402
from preprocessing.cleaner import MODEL_VERSION, RULES_VERSION, preprocess_batch  # noqa: E402
from storage.store import store  # noqa: E402
from worker import _save_worker_status  # noqa: E402


def _data_dir() -> Path:
    env_dir = os.environ.get("BRANDPULSE_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return _PKG_DIR / "data"


def get_state_path() -> Path:
    return _data_dir() / "live_pipeline_state.json"


def get_stop_file_path() -> Path:
    return _data_dir() / "STOP"


def get_log_path() -> Path:
    return _data_dir() / "logs" / "live_pipeline.log"


def get_slot_seconds() -> int:
    raw = os.environ.get("LIVE_SLOT_SECONDS", "120").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 120


def _setup_logger() -> logging.Logger:
    log = logging.getLogger("brandpulse.live_pipeline")
    log.setLevel(logging.INFO)
    if not log.handlers:
        log_path = get_log_path()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(log_path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh.setFormatter(fmt)
        log.addHandler(fh)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        log.addHandler(sh)
    return log


_STATE_LOCK = threading.Lock()
_BG_THREAD: Optional[threading.Thread] = None
_BG_STOP_EVENT = threading.Event()


def _redact_secrets(msg: str) -> str:
    for key in ("APIFY_API_TOKEN", "GROQ_API_KEY"):
        val = os.environ.get(key, "").strip()
        if val:
            msg = msg.replace(val, "[REDACTED]")
    return msg


def load_pipeline_state() -> dict[str, Any]:
    path = get_state_path()
    if not path.exists():
        return {
            "status": "stopped",
            "stage": "idle",
            "current_domain": None,
            "domain_index": 0,
            "slot_ends_at": None,
            "started_at": None,
            "uptime_sec": 0,
            "slots_completed": 0,
            "last_error": None,
            "last_run_per_domain": {},
            "domain_stats": {},
            "retrain_results": {},
        }
    try:
        with _STATE_LOCK:
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"status": "error", "stage": "idle", "domain_index": 0, "domain_stats": {}}


def _save_pipeline_state(state: dict[str, Any]) -> None:
    path = get_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _STATE_LOCK:
        path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def read_log_tail(lines: int = 100) -> list[str]:
    log_path = get_log_path()
    if not log_path.exists():
        return []
    try:
        raw_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return raw_lines[-lines:]
    except Exception:
        return []


def run_one_slot(
    domain_key: Optional[str] = None,
    fetch_fn_factory: Optional[Callable[[str, dict[str, Any]], Callable[[list[str]], tuple[list[dict[str, Any]], Optional[str]]]]] = None,
    llm_fn: Optional[Callable[[str, str], Optional[dict[str, Any]]]] = None,
    http_get_limits: Optional[Callable[..., Any]] = None,
    store_instance=None,
    skip_sleep: bool = True,
) -> dict[str, Any]:
    """Execute one domain slot: budget check -> collect -> clean -> auto-label -> retrain check."""
    log = _setup_logger()
    db = store_instance or store
    domains_cfg = load_domains()
    domain_keys = list(domains_cfg.keys())
    if not domain_keys:
        raise RuntimeError("No domains configured in domains.yaml")

    state = load_pipeline_state()
    idx = int(state.get("domain_index") or 0) % len(domain_keys)
    selected_key = domain_key if domain_key in domains_cfg else domain_keys[idx]
    cfg = domains_cfg[selected_key]

    slot_sec = get_slot_seconds()
    now = datetime.now(timezone.utc)
    slot_start = time.time()
    slot_ends_iso = datetime.fromtimestamp(slot_start + slot_sec, tz=timezone.utc).isoformat()

    if not state.get("started_at"):
        state["started_at"] = now.isoformat()
    state["status"] = "running"
    state["current_domain"] = selected_key
    state["slot_ends_at"] = slot_ends_iso

    d_stats = state.setdefault("domain_stats", {}).setdefault(
        selected_key,
        {
            "attempts": 0,
            "errors": 0,
            "deduped_skipped": 0,
            "new_posts_total": 0,
            "last_collected_at": None,
            "last_budget_reason": None,
        },
    )

    slot_summary: dict[str, Any] = {
        "domain": selected_key,
        "collected": None,
        "cleaned": None,
        "labelled": None,
        "retrained": {},
        "error": None,
    }

    try:
        # 1. COLLECT (budget-governed)
        state["stage"] = "collecting"
        _save_pipeline_state(state)

        seeds = list(cfg.get("seed_hashtags") or [])[:4]
        configured_max = max(1, int(APIFY_RESULTS_PER_HASHTAG) * max(1, len(seeds)))
        budget_check = check_run_budget(
            selected_key,
            configured_max_items=configured_max,
            http_get=http_get_limits,
        )
        d_stats["last_budget_reason"] = budget_check.get("reason")
        d_stats["attempts"] = int(d_stats.get("attempts") or 0) + 1

        if budget_check.get("allowed"):
            run_meta: dict[str, Any] = {}

            if fetch_fn_factory is not None:
                fetch_fn = fetch_fn_factory(selected_key, budget_check)
            else:
                from api import _fetch_apify

                def fetch_fn(tags: list[str]):
                    return _fetch_apify(
                        tags,
                        timeout_sec=min(120, slot_sec),
                        max_items=budget_check.get("max_items"),
                        max_total_charge_usd=budget_check.get("max_total_charge_usd"),
                        run_meta_out=run_meta,
                    )

            col_res = collect_for_brand(
                brand_id=f"domain_{selected_key}",
                brand_name=cfg.get("display_name", selected_key),
                hashtags=seeds,
                fetch_fn=fetch_fn,
                store_instance=db,
                max_retries=2,
                backoff_seconds=2.0,
                requested_count=budget_check.get("max_items"),
                require_url=True,
                block_on_suspicious=True,
            )
            slot_summary["collected"] = col_res
            d_stats["new_posts_total"] = int(d_stats.get("new_posts_total") or 0) + int(col_res.get("new_posts") or 0)
            d_stats["deduped_skipped"] = int(d_stats.get("deduped_skipped") or 0) + int(col_res.get("deduped_skipped") or 0)
            d_stats["last_collected_at"] = col_res.get("collected_at")
            if col_res.get("status") == "error":
                d_stats["errors"] = int(d_stats.get("errors") or 0) + 1
                state["last_error"] = _redact_secrets(str(col_res.get("error")))

            # Record Apify run in local ledger if real run_meta was populated
            if run_meta.get("run_id") or run_meta.get("usageTotalUsd") is not None:
                reported_usd = run_meta.get("usageTotalUsd")
                if reported_usd is None or float(reported_usd) == 0.0:
                    try:
                        from budget import fetch_apify_limits
                        before_usd = float(budget_check.get("spent_usd") or 0.0)
                        after_lim = fetch_apify_limits(http_get=http_get_limits)
                        if after_lim.get("ok"):
                            delta = max(0.0, float(after_lim.get("spent_usd") or 0.0) - before_usd)
                            if delta > 0:
                                reported_usd = delta
                    except Exception:
                        pass
                record_apify_run(
                    domain=selected_key,
                    items_returned=int(run_meta.get("items_returned") or col_res.get("fetched") or 0),
                    usage_total_usd=reported_usd,
                    run_id=run_meta.get("run_id"),
                    status=str(run_meta.get("status") or "SUCCEEDED"),
                )
            log.info(
                "Collected domain=%s fetched=%s new=%s deduped=%s",
                selected_key,
                col_res.get("fetched", 0),
                col_res.get("new_posts", 0),
                col_res.get("deduped_skipped", 0),
            )
        else:
            slot_summary["collected"] = {"status": "budget_skipped", "reason": budget_check.get("reason")}
            log.info("Skipped scraping for domain=%s: %s", selected_key, budget_check.get("reason"))

        # 2. CLEAN / PREPROCESS stored raw posts for this domain
        state["stage"] = "cleaning"
        _save_pipeline_state(state)
        raw_domain = db.find("raw_posts", {"brand_id": f"domain_{selected_key}"}, limit=0)
        clean_res = preprocess_batch(
            raw_domain,
            brand_id=f"domain_{selected_key}",
            store_instance=db,
            rules_version=RULES_VERSION,
            model_version=MODEL_VERSION,
        )
        slot_summary["cleaned"] = {
            "processed_count": clean_res.get("processed_count", 0),
            "skipped_unchanged": clean_res.get("skipped_unchanged", 0),
        }

        # 3. AUTO-LABEL unlabelled real posts for this domain (Part A: 2-pass batch LLM consensus)
        state["stage"] = "labelling"
        _save_pipeline_state(state)
        proc_domain = [
            p for p in db.find("processed_posts", limit=0)
            if p.get("brand_id") == f"domain_{selected_key}" or p.get("domain") == selected_key
        ]
        unlabelled = [
            p for p in proc_domain
            if p.get("labelled_source") not in ("human_verified", "llm_consensus")
        ]
        if llm_fn is not None:
            lbl_res = auto_label_posts(
                proc_domain,
                domain=selected_key,
                llm_fn=llm_fn,
                store_instance=db,
            )
        else:
            lbl_res = label_posts_consensus_batch(
                unlabelled,
                tasks=("category", "format", "hook"),
                store_instance=db,
            )
        slot_summary["labelled"] = lbl_res
        log.info("Labelled domain=%s summary=%s", selected_key, lbl_res)

        # 4. RETRAIN CHECK (only when new llm_consensus >= threshold [default 300] or drift alert)
        state["stage"] = "training"
        _save_pipeline_state(state)
        import retrain

        retrain_out: dict[str, Any] = {}
        for task in ("sentiment", "category", "format", "hook"):
            try:
                retrain_out[task] = retrain.run_retrain(task=task, force=False, log_mlflow=False)
            except Exception as r_exc:
                r_msg = _redact_secrets(f"{type(r_exc).__name__}: {r_exc}")
                log.warning("Retrain skipped/refused for task=%s: %s", task, r_msg)
                retrain_out[task] = {"status": "refused", "promoted": False, "reasons": [r_msg]}
        slot_summary["retrained"] = retrain_out
        state["retrain_results"] = retrain_out
        state["last_error"] = None

        # Update worker_status.json for compatibility
        _save_worker_status({
            "status": "ok",
            "last_run": datetime.now(timezone.utc).isoformat(),
            "next_run": slot_ends_iso,
            "interval_hours": 0,
            "last_error": state.get("last_error"),
            "budget": get_budget_status(),
        })

    except Exception as exc:
        err_msg = _redact_secrets(f"{type(exc).__name__}: {exc}")
        log.exception("Slot failed for domain=%s: %s", selected_key, err_msg)
        d_stats["errors"] = int(d_stats.get("errors") or 0) + 1
        state["last_error"] = err_msg
        slot_summary["error"] = err_msg

    # Advance round-robin pointer and save state
    next_idx = (domain_keys.index(selected_key) + 1) % len(domain_keys)
    state["domain_index"] = next_idx
    state.setdefault("last_run_per_domain", {})[selected_key] = datetime.now(timezone.utc).isoformat()
    state["slots_completed"] = int(state.get("slots_completed") or 0) + 1
    state["stage"] = "idle"
    _save_pipeline_state(state)

    if not skip_sleep:
        remaining_sleep = max(0.0, slot_sec - (time.time() - slot_start))
        # Sleep in 1s chunks so STOP file or event stops promptly
        end_ts = time.time() + remaining_sleep
        while time.time() < end_ts:
            if get_stop_file_path().exists() or _BG_STOP_EVENT.is_set():
                break
            time.sleep(min(1.0, max(0.0, end_ts - time.time())))

    return slot_summary


def run_loop(max_slots: Optional[int] = None, skip_sleep: bool = False) -> None:
    log = _setup_logger()
    stop_file = get_stop_file_path()
    if stop_file.exists():
        try:
            stop_file.unlink()
        except Exception:
            pass

    state = load_pipeline_state()
    state["status"] = "running"
    state["started_at"] = datetime.now(timezone.utc).isoformat()
    _save_pipeline_state(state)
    log.info("Live pipeline started (slot=%ds).", get_slot_seconds())

    count = 0
    try:
        while not _BG_STOP_EVENT.is_set() and not stop_file.exists():
            run_one_slot(skip_sleep=skip_sleep)
            count += 1
            if max_slots is not None and count >= max_slots:
                break
    except KeyboardInterrupt:
        log.info("Live pipeline interrupted by Ctrl+C.")
    finally:
        state = load_pipeline_state()
        state["status"] = "stopped"
        state["stage"] = "idle"
        state["slot_ends_at"] = None
        _save_pipeline_state(state)
        log.info("Live pipeline stopped cleanly after %d slots.", count)


def start_background_pipeline() -> bool:
    global _BG_THREAD
    if _BG_THREAD is not None and _BG_THREAD.is_alive():
        return False
    _BG_STOP_EVENT.clear()
    stop_file = get_stop_file_path()
    if stop_file.exists():
        try:
            stop_file.unlink()
        except Exception:
            pass
    _BG_THREAD = threading.Thread(target=run_loop, kwargs={"skip_sleep": False}, daemon=True)
    _BG_THREAD.start()
    return True


def stop_background_pipeline() -> bool:
    _BG_STOP_EVENT.set()
    stop_file = get_stop_file_path()
    stop_file.parent.mkdir(parents=True, exist_ok=True)
    stop_file.write_text("STOP\n", encoding="utf-8")
    state = load_pipeline_state()
    state["status"] = "stopped"
    state["stage"] = "idle"
    _save_pipeline_state(state)
    return True


def run_nightly_job(
    domains: Optional[list[str]] = None,
    store_instance=None,
) -> dict[str, Any]:
    """Nightly automated pipeline: collect -> clean -> label -> filter -> train challenger -> gate."""
    log = _setup_logger()
    domains_cfg = load_domains()
    targets = domains or list(domains_cfg.keys())
    results = []
    for dom in targets:
        if dom not in domains_cfg:
            continue
        if get_stop_file_path().exists():
            break
        res = run_one_slot(domain_key=dom, store_instance=store_instance, skip_sleep=True)
        results.append(res)
    summary = {
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "domains_processed": len(results),
        "consensus": get_consensus_summary(),
        "slots": results,
    }
    log.info("Nightly job finished: domains=%d consensus_kept=%d", len(results), summary["consensus"]["rows_kept"])
    return summary


def start_nightly_scheduler(hour_utc: int = 2, minute_utc: int = 0):
    """Schedule the nightly collect -> label -> filter -> train -> gate job via APScheduler."""
    try:
        from apscheduler.schedulers.background import BackgroundScheduler

        sched = BackgroundScheduler(daemon=True, timezone="UTC")
        sched.add_job(
            run_nightly_job,
            "cron",
            hour=hour_utc,
            minute=minute_utc,
            id="brandpulse_nightly_consensus_pipeline",
            replace_existing=True,
        )
        sched.start()
        return sched
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="BrandPulse continuous live data & training pipeline")
    parser.add_argument("--once", action="store_true", help="Run a single domain slot and exit")
    parser.add_argument("--nightly", action="store_true", help="Run one full nightly cycle across all 5 domains")
    parser.add_argument("--max-slots", type=int, default=None, help="Run up to N slots and exit")
    args = parser.parse_args()
    if args.nightly:
        print(json.dumps(run_nightly_job(), indent=2, default=str))
        return 0
    if args.once:
        res = run_one_slot(skip_sleep=True)
        print(json.dumps(res, indent=2, default=str))
        return 0
    if args.max_slots is not None:
        run_loop(max_slots=args.max_slots, skip_sleep=True)
        return 0
    run_loop(skip_sleep=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
