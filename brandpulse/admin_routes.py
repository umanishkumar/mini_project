"""Admin-only pipeline monitoring & control routes (/api/admin/pipeline/*)."""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from auth import require_admin
from budget import get_budget_status
from domains import load_domains
from labelling import (
    MIN_REAL_GOLD_ROWS,
    append_to_real_gold_if_needed,
    count_real_gold_rows,
    format_real_gold_metric,
)
from live_pipeline import (
    load_pipeline_state,
    read_log_tail,
    run_one_slot,
    start_background_pipeline,
    stop_background_pipeline,
)
from ml.classifiers import classifier_registry
from ml.monitoring import (
    LabelRejected,
    compute_daily_drift,
    get_review_queue,
    resolve_review_item,
)
from ml.safe_predict import get_safe_predict_summary
from quality_checks import get_stage_check_summary
from storage.store import store

_PKG_DIR = Path(__file__).resolve().parent
_ROOT = _PKG_DIR.parent
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

router = APIRouter(prefix="/api/admin/pipeline", dependencies=[Depends(require_admin)])


class RetrainRequest(BaseModel):
    task: str
    force: bool = True


class RunSlotRequest(BaseModel):
    domain: Optional[str] = None


class AdminReviewRequest(BaseModel):
    verified_label: str
    annotator_id: str = "admin"


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _read_promotion_history() -> list[dict[str, Any]]:
    import retrain

    path = retrain._promotion_log_path()
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows[-20:][::-1]


def _read_synthetic_ratio_results() -> Optional[dict[str, Any]]:
    env_dir = os.environ.get("BRANDPULSE_DATA_DIR", "").strip()
    path = (Path(env_dir) / "labels" / "synthetic_ratio_results.json") if env_dir else (_ROOT / "data" / "labels" / "synthetic_ratio_results.json")
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@router.get("/overview")
def pipeline_overview():
    import retrain

    now = datetime.now(timezone.utc)
    state = load_pipeline_state()
    domains_cfg = load_domains()

    started_dt = _parse_iso(state.get("started_at"))
    uptime_sec = int((now - started_dt).total_seconds()) if (started_dt and state.get("status") == "running") else 0

    slot_ends_dt = _parse_iso(state.get("slot_ends_at"))
    slot_time_left_sec = max(0, int((slot_ends_dt - now).total_seconds())) if (slot_ends_dt and state.get("status") == "running") else 0

    raw_posts = store.find("raw_posts", limit=0)
    proc_posts = store.find("processed_posts", limit=0)
    d_stats_map = state.get("domain_stats") or {}

    today_cutoff = now - timedelta(days=1)
    week_cutoff = now - timedelta(days=7)

    categories_out: list[dict[str, Any]] = []
    for dom_key, cfg in domains_cfg.items():
        bid = f"domain_{dom_key}"
        dom_raw = [p for p in raw_posts if p.get("brand_id") == bid or p.get("domain") == dom_key]
        dom_proc = [p for p in proc_posts if p.get("brand_id") == bid or p.get("domain") == dom_key]
        unique_ids = {p.get("post_id") for p in dom_proc if p.get("post_id")}

        added_today = 0
        added_week = 0
        labelled = 0
        pseudo = 0
        human_verified = 0
        cat_seg: Counter[str] = Counter()

        for p in dom_proc:
            ts = _parse_iso(p.get("collected_at"))
            if ts:
                if ts >= today_cutoff:
                    added_today += 1
                if ts >= week_cutoff:
                    added_week += 1
            src = p.get("labelled_source")
            if src == "human_verified":
                labelled += 1
                human_verified += 1
            elif src == "llm_pseudo" or p.get("labelled_at"):
                labelled += 1
                pseudo += 1
            cat = p.get("category")
            if cat:
                cat_seg[str(cat)] += 1

        ds = d_stats_map.get(dom_key) or {}
        attempts = int(ds.get("attempts") or 0)
        errors = int(ds.get("errors") or 0)
        err_rate = round((errors / attempts) * 100.0, 1) if attempts > 0 else 0.0

        categories_out.append({
            "domain": dom_key,
            "display_name": cfg.get("display_name", dom_key),
            "raw_posts": len(dom_raw),
            "processed_posts": len(dom_proc),
            "unique_posts": len(unique_ids),
            "duplicates_skipped": int(ds.get("deduped_skipped") or 0),
            "added_today": added_today,
            "added_this_week": added_week,
            "labelled": labelled,
            "unlabelled": max(0, len(dom_proc) - labelled),
            "pseudo_labelled": pseudo,
            "human_verified": human_verified,
            "category_segregation": dict(cat_seg),
            "last_collected_at": ds.get("last_collected_at") or (state.get("last_run_per_domain") or {}).get(dom_key),
            "collection_error_rate_pct": err_rate,
        })

    # Models overview (REAL-GOLD vs SYNTHETIC strictly separated)
    retrain_state = retrain.load_retrain_state()
    drift = compute_daily_drift(log_mlflow=False)
    promo_history = _read_promotion_history()
    retrain_results = state.get("retrain_results") or {}

    models_out: dict[str, Any] = {}
    for task, cfg in retrain.TASK_CONFIG.items():
        art_path = cfg["artifact"]
        meta = {}
        if art_path.exists():
            try:
                meta = dict(joblib.load(art_path).get("metadata") or {})
            except Exception:
                meta = {}

        gold_n = count_real_gold_rows(task)
        verified_rows = retrain.load_verified_rows(task)
        t_state = retrain_state.get(task) or {}
        last_v_count = int(t_state.get("verified_count_at_last_train") or 0)
        new_verified_since = max(0, len(verified_rows) - last_v_count)

        # Evaluate current champion on real gold ONLY if >= 100 rows
        real_gold_eval = None
        gold_stats = None
        if art_path.exists():
            try:
                gold_x, gold_y, gold_stats = retrain._load_real_gold_with_stats(task)
                if len(gold_x) >= MIN_REAL_GOLD_ROWS:
                    pipe = joblib.load(art_path)["pipeline"]
                    real_gold_eval = retrain._eval_pipeline(pipe, gold_x, gold_y, cfg["classes"])
            except Exception:
                real_gold_eval = None

        if task == "sentiment" and gold_n == 0:
            macro_display = "sentiment: no real comments yet"
        elif real_gold_eval:
            macro_display = format_real_gold_metric(
                real_gold_eval["macro_f1"],
                real_gold_eval["macro_f1_ci"][0],
                real_gold_eval["macro_f1_ci"][1],
                gold_n,
            )
            if real_gold_eval.get("excluded_classes"):
                macro_display += f" (excl. <10 rows: {', '.join(real_gold_eval['excluded_classes'])})"
        else:
            macro_display = f"Not enough real data ({gold_n}/{MIN_REAL_GOLD_ROWS})"

        models_out[task] = {
            "version": meta.get("version", "1.0.0"),
            "metric_origin_real": "REAL-GOLD",
            "real_gold_rows": gold_n,
            "real_gold_required": MIN_REAL_GOLD_ROWS,
            "real_gold_macro_f1_display": macro_display,
            "real_gold_eval": real_gold_eval,
            "gold_stats": gold_stats,
            "metric_origin_synthetic": "SYNTHETIC",
            "synthetic_eval": {
                "macro_f1": meta.get("macro_f1"),
                "accuracy": meta.get("accuracy"),
                "train_size": meta.get("train_size"),
                "gold_size": meta.get("gold_size"),
                "label": "SYNTHETIC (template/base only — not real accuracy)",
            },
            "last_train_time": t_state.get("last_train_time") or meta.get("trained_at"),
            "last_promote_time": meta.get("promoted_at"),
            "rows_used_in_last_train": t_state.get("rows_used_in_last_train") or meta.get("train_size"),
            "verified_total": len(verified_rows),
            "new_verified_since_last_train": new_verified_since,
            "retrain_threshold": 200,
            "rows_needed_until_next_train": max(0, 200 - new_verified_since),
            "last_champion_vs_challenger": retrain_results.get(task),
        }

    pending_queue = get_review_queue(status="pending")
    balanced_items: list[dict[str, Any]] = []
    per_task_cap = 25
    per_task_seen: Counter[str] = Counter()
    for item in pending_queue:
        t = str(item.get("task") or "category")
        if per_task_seen[t] < per_task_cap:
            balanced_items.append(item)
            per_task_seen[t] += 1

    return {
        "pipeline": {
            "status": state.get("status", "stopped"),
            "stage": state.get("stage", "idle"),
            "current_domain": state.get("current_domain"),
            "slot_time_left_sec": slot_time_left_sec,
            "uptime_sec": uptime_sec,
            "slots_completed": state.get("slots_completed", 0),
            "last_error": state.get("last_error"),
            "log_tail": read_log_tail(100),
        },
        "categories": categories_out,
        "budget": get_budget_status(),
        "models": models_out,
        "stage_checks": get_stage_check_summary(),
        "safe_predict_stats": get_safe_predict_summary(),
        "sentiment_status": "sentiment: no real comments yet" if count_real_gold_rows("sentiment") == 0 else "active",
        "drift": drift,
        "promotion_history": promo_history,
        "synthetic_ratio_experiment": _read_synthetic_ratio_results(),
        "review_queue": {
            "pending_count": len(pending_queue),
            "items": balanced_items,
        },
    }


@router.post("/start")
def api_start_pipeline():
    started = start_background_pipeline()
    return {"status": "started" if started else "already_running"}


@router.post("/stop")
def api_stop_pipeline():
    stop_background_pipeline()
    return {"status": "stopped"}


@router.post("/run-slot")
def api_run_one_slot(payload: RunSlotRequest):
    res = run_one_slot(domain_key=payload.domain, skip_sleep=True)
    return {"status": "completed", "result": res}


@router.post("/retrain")
def api_force_retrain(payload: RetrainRequest):
    import retrain

    task = payload.task.strip().lower()
    if task not in retrain.TASK_CONFIG:
        raise HTTPException(status_code=400, detail=f"Unsupported task '{task}'")
    res = retrain.run_retrain(task=task, force=payload.force, log_mlflow=False)
    classifier_registry.reload(task)
    return {"status": "ok", "task": task, "result": res}


@router.post("/review/{item_id}")
def api_admin_resolve_review(item_id: str, payload: AdminReviewRequest):
    try:
        resolved = resolve_review_item(
            item_id=item_id,
            verified_label=payload.verified_label,
            annotator_id=payload.annotator_id,
        )
    except LabelRejected as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not resolved:
        raise HTTPException(status_code=404, detail="Review item not found")

    # Route verified real item into stratified real gold CSV until 100 rows
    gold_added = False
    if resolved.get("status") == "verified":
        gold_added = append_to_real_gold_if_needed(
            task=resolved.get("task", "category"),
            text=resolved.get("text", ""),
            label=resolved.get("verified_label", ""),
            domain=resolved.get("domain", "other"),
            data_origin="real",
            annotator_1=resolved.get("annotator_id", "admin"),
            annotator_2=resolved.get("second_annotator_id", ""),
        )
    return {"status": resolved.get("status", "verified"), "item": resolved, "added_to_real_gold": gold_added}


@router.post("/review/{item_id}/dismiss")
def api_admin_dismiss_review(item_id: str):
    from ml.monitoring import REVIEW_QUEUE_LOG, _read_jsonl, _review_queue_path, _write_jsonl

    q_path = _review_queue_path(REVIEW_QUEUE_LOG)
    rows = _read_jsonl(q_path)
    for row in rows:
        if row.get("id") == item_id:
            row["status"] = "dismissed"
            _write_jsonl(q_path, rows)
            return {"status": "dismissed", "id": item_id}
    raise HTTPException(status_code=404, detail="Review item not found")
