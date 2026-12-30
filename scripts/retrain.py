"""Phase 4E: Model-update loop (weekly/triggered retrain + real-gold champion vs challenger promotion gate)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import sklearn
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))

from ml.classifiers import (  # noqa: E402
    CATEGORY_MODEL_PATH,
    FORMAT_MODEL_PATH,
    HOOK_MODEL_PATH,
    SENTIMENT_MODEL_PATH,
    _build_text_pipeline,
    classifier_registry,
)
from ml.datasets import (  # noqa: E402
    CATEGORY_CLASSES,
    FORMAT_CLASSES,
    SENTIMENT_CLASSES,
    build_post_datasets,
    build_sentiment_dataset,
)
from ml.hooks import HOOK_CLASSES, build_hook_datasets  # noqa: E402
from ml.mlflow_utils import log_mlflow_run  # noqa: E402
from ml.monitoring import (  # noqa: E402
    PREDICTIONS_LOG,
    REVIEW_QUEUE_LOG,
    VERIFIED_NEW_LOG,
    _predictions_path,
    _verified_new_path,
    allowed_labels,
    compute_daily_drift,
    label_agreement,
)

TASK_CONFIG: dict[str, dict[str, Any]] = {
    "sentiment": {
        "artifact": SENTIMENT_MODEL_PATH,
        "classes": SENTIMENT_CLASSES,
        "real_gold": ROOT / "data" / "gold" / "real_comments.csv",
    },
    "category": {
        "artifact": CATEGORY_MODEL_PATH,
        "classes": CATEGORY_CLASSES,
        "real_gold": ROOT / "data" / "gold" / "real_posts.csv",
    },
    "format": {
        "artifact": FORMAT_MODEL_PATH,
        "classes": FORMAT_CLASSES,
        "real_gold": ROOT / "data" / "gold" / "real_posts.csv",
    },
    "hook": {
        "artifact": HOOK_MODEL_PATH,
        "classes": HOOK_CLASSES,
        "real_gold": ROOT / "data" / "gold" / "real_hooks.csv",
    },
}


def _promotion_log_path() -> Path:
    env_dir = os.environ.get("BRANDPULSE_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / "labels" / "promotion_history.jsonl"
    return ROOT / "data" / "labels" / "promotion_history.jsonl"


def _retrain_state_path() -> Path:
    env_dir = os.environ.get("BRANDPULSE_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / "labels" / "retrain_state.json"
    return ROOT / "data" / "labels" / "retrain_state.json"


def load_retrain_state() -> dict[str, Any]:
    path = _retrain_state_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_retrain_state(state: dict[str, Any]) -> None:
    path = _retrain_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def load_verified_rows(task: str, path: Path | None = None) -> list[dict[str, Any]]:
    """Load validated verified rows for a task, skipping malformed or incomplete entries."""
    classes = allowed_labels(task)
    if classes is None:
        return []
    target = path if path is not None else _verified_new_path(VERIFIED_NEW_LOG)
    if not target.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if (r.get("task") or "").strip().lower() != task.strip().lower():
            continue
        lbl = (r.get("label") or "").strip().lower()
        if lbl not in classes:
            continue
        if not str(r.get("annotator_id") or "").strip():
            continue
        if not str(r.get("verified_at") or "").strip():
            continue
        if not str(r.get("text") or "").strip():
            continue
        r = dict(r)
        r["label"] = lbl
        rows.append(r)
    return rows


def _gold_dir() -> Path:
    env_gold = os.environ.get("BRANDPULSE_GOLD_DIR", "").strip()
    if env_gold:
        return Path(env_gold)
    return ROOT / "data" / "gold"


def _load_real_gold_with_stats(task: str, real_gold_path: Optional[Path] = None) -> tuple[list[str], list[str], dict[str, int]]:
    cfg_path = TASK_CONFIG[task]["real_gold"]
    path = real_gold_path or (_gold_dir() / cfg_path.name)
    classes = set(TASK_CONFIG[task]["classes"])
    stats = {"total_rows": 0, "valid_rows": 0, "empty_labels_ignored": 0, "invalid_labels_ignored": 0, "empty_text_ignored": 0}
    if not path.exists():
        return [], [], stats
    xs: list[str] = []
    ys: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            stats["total_rows"] += 1
            txt = (row.get("text") or row.get("caption") or row.get("hook") or "").strip()
            if task == "hook":
                raw_lbl = row.get("hook_type") or row.get("label") or ""
            else:
                raw_lbl = row.get("label") or row.get(task) or ""
            lbl = (raw_lbl or "").strip().lower()
            if not txt:
                stats["empty_text_ignored"] += 1
                continue
            if not lbl:
                stats["empty_labels_ignored"] += 1
                continue
            if lbl not in classes:
                stats["invalid_labels_ignored"] += 1
                continue
            xs.append(txt)
            ys.append(lbl)
            stats["valid_rows"] += 1
    return xs, ys, stats


def _load_real_gold(task: str, real_gold_path: Optional[Path] = None) -> tuple[list[str], list[str]]:
    xs, ys, _ = _load_real_gold_with_stats(task, real_gold_path=real_gold_path)
    return xs, ys


def _build_base_train(task: str) -> tuple[list[str], list[str]]:
    if task == "sentiment":
        train_base, _ = build_sentiment_dataset()
        return [r["text"] for r in train_base], [r["label"] for r in train_base]
    if task in ("category", "format"):
        train_base, _ = build_post_datasets()
        return [r["text"] for r in train_base], [r[task] for r in train_base]
    if task == "hook":
        train_base, _ = build_hook_datasets()
        return [r["text"] for r in train_base], [r["label"] for r in train_base]
    raise ValueError(f"Unsupported task '{task}'")


def should_promote(
    champion_metrics: dict[str, Any],
    challenger_metrics: dict[str, Any],
    min_macro_gain: float = 0.01,
    max_class_drop: float = 0.05,
) -> tuple[bool, list[str]]:
    """Promote only if macro-F1 improves by >= 0.01 and no class drops by > 0.05."""
    reasons: list[str] = []
    champ_f1 = float(champion_metrics.get("macro_f1", 0.0))
    chall_f1 = float(challenger_metrics.get("macro_f1", 0.0))
    if chall_f1 < champ_f1 + min_macro_gain:
        reasons.append(f"Macro-F1 gain {chall_f1 - champ_f1:+.4f} < required +{min_macro_gain:.2f}.")

    champ_pc = champion_metrics.get("per_class") or {}
    chall_pc = challenger_metrics.get("per_class") or {}
    for cls, cm in champ_pc.items():
        if isinstance(cm, dict) and cm.get("f1") is None:
            continue
        c_old = float(cm.get("f1", 0.0)) if isinstance(cm, dict) else float(cm)
        c_new_raw = chall_pc.get(cls, 0.0)
        if isinstance(c_new_raw, dict) and c_new_raw.get("f1") is None:
            continue
        c_new = float(c_new_raw.get("f1", 0.0)) if isinstance(c_new_raw, dict) else float(c_new_raw)
        if c_old - c_new > max_class_drop:
            reasons.append(f"Class '{cls}' F1 dropped by {c_old - c_new:.4f} (> {max_class_drop:.2f}).")

    return len(reasons) == 0, reasons


def _eval_pipeline(
    pipe,
    texts: list[str],
    labels: list[str],
    class_order: tuple[str, ...],
    min_class_rows: int = 10,
) -> dict[str, Any]:
    from collections import Counter
    from labelling import bootstrap_macro_f1_ci, wilson_interval

    preds = list(pipe.predict(texts))
    counts = Counter(labels)
    included_classes = tuple(cls for cls in class_order if counts.get(cls, 0) >= min_class_rows)
    excluded_classes = [cls for cls in class_order if counts.get(cls, 0) < min_class_rows]

    eval_classes = included_classes if included_classes else tuple(cls for cls in class_order if counts.get(cls, 0) > 0)
    if eval_classes:
        macro, f1_lo, f1_hi = bootstrap_macro_f1_ci(labels, preds, eval_classes)
    else:
        macro, f1_lo, f1_hi = 0.0, 0.0, 0.0

    correct = sum(1 for a, b in zip(labels, preds) if a == b)
    acc, acc_lo, acc_hi = wilson_interval(correct, len(labels))
    per_cls: dict[str, Any] = {}
    for cls in class_order:
        n_c = int(counts.get(cls, 0))
        if n_c < min_class_rows:
            per_cls[cls] = {"f1": None, "n": n_c, "status": f"too few rows (n={n_c})"}
        else:
            f1_c = float(f1_score(labels, preds, labels=[cls], average="macro", zero_division=0))
            per_cls[cls] = {"f1": round(f1_c, 4), "n": n_c, "status": "ok"}
    return {
        "macro_f1": macro,
        "macro_f1_ci": [f1_lo, f1_hi],
        "included_classes": list(included_classes),
        "excluded_classes": excluded_classes,
        "min_class_rows_for_macro": min_class_rows,
        "accuracy": acc,
        "accuracy_ci": [acc_lo, acc_hi],
        "n": len(labels),
        "metric_origin": "REAL-GOLD",
        "per_class": per_cls,
    }


def _compute_recency_weights(rows: list[dict[str, Any]], half_life_days: float = 60.0) -> list[float]:
    now = datetime.now(timezone.utc)
    hl = max(1.0, float(half_life_days))
    weights: list[float] = []
    for r in rows:
        ts_raw = r.get("verified_at") or r.get("published_at") or r.get("collected_at") or r.get("timestamp")
        w = 1.0
        if ts_raw:
            try:
                dt = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
                w = 0.5 ** (age_days / hl)
            except Exception:
                w = 1.0
        weights.append(round(max(0.05, w), 4))
    return weights


def run_retrain(
    task: str = "sentiment",
    min_verified: int = 200,
    force: bool = False,
    log_mlflow: bool = True,
    artifact_path: Optional[Path] = None,
    real_gold_path: Optional[Path] = None,
    min_real_gold: int = 100,
) -> dict[str, Any]:
    task = task.strip().lower()
    if task not in TASK_CONFIG:
        raise ValueError(f"Unsupported task '{task}'. Choose from {sorted(TASK_CONFIG)}.")

    cfg = TASK_CONFIG[task]
    target_artifact = artifact_path or cfg["artifact"]
    class_order = cfg["classes"]

    v_path = VERIFIED_NEW_LOG if VERIFIED_NEW_LOG != ROOT / "data" / "labels" / "verified_new.jsonl" else _verified_new_path(VERIFIED_NEW_LOG)
    verified_rows = load_verified_rows(task, path=v_path)

    agreement = label_agreement(review_queue_path=REVIEW_QUEUE_LOG)
    task_agr = agreement.get(task)
    if task_agr and task_agr.get("pairs", 0) > 0 and float(task_agr.get("kappa", 1.0)) < 0.7:
        return {
            "status": "refused",
            "promoted": False,
            "reason": f"Inter-annotator agreement kappa={task_agr['kappa']} < 0.70 for task '{task}'.",
            "label_agreement": agreement,
        }

    state = load_retrain_state()
    last_verified_count = int((state.get(task) or {}).get("verified_count_at_last_train") or 0)
    new_verified_since_last = max(0, len(verified_rows) - last_verified_count)

    drift = compute_daily_drift(log_mlflow=False)
    triggered = force or (new_verified_since_last >= min_verified) or bool(drift.get("drift_alert"))
    if not triggered:
        return {
            "status": "skipped",
            "promoted": False,
            "reason": f"new_verified_since_last_train={new_verified_since_last} (< {min_verified}) and no drift alert.",
            "new_verified_since_last_train": new_verified_since_last,
            "verified_total": len(verified_rows),
            "drift": drift,
        }

    # Gather high-confidence LLM pseudo-labels (>= 0.8), capped at 20% of verified_new and flagged
    llm_pseudo: list[dict[str, Any]] = []
    p_path = PREDICTIONS_LOG if PREDICTIONS_LOG != ROOT / "data" / "monitoring" / "predictions.jsonl" else _predictions_path(PREDICTIONS_LOG)
    if p_path.exists() and verified_rows:
        cap = max(0, len(verified_rows) // 5)
        for line in p_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            p = json.loads(line)
            if p.get("task") == task and p.get("source") == "llm" and float(p.get("confidence", 0)) >= 0.80:
                llm_pseudo.append({"text": p["text"], "label": p["label"], "llm_pseudo": True})
                if len(llm_pseudo) >= cap:
                    break

    base_x, base_y = _build_base_train(task)
    chall_x = base_x + [r["text"] for r in verified_rows] + [r["text"] for r in llm_pseudo]
    chall_y = base_y + [r["label"] for r in verified_rows] + [r["label"] for r in llm_pseudo]
    half_life = float(os.environ.get("RETRAIN_RECENCY_HALF_LIFE_DAYS", "60") or "60")
    sample_weights = (
        [1.0] * len(base_x)
        + _compute_recency_weights(verified_rows, half_life_days=half_life)
        + [0.5] * len(llm_pseudo)
    )

    chall_pipe = _build_text_pipeline(seed=42)
    try:
        chall_pipe.fit(chall_x, chall_y, clf__sample_weight=sample_weights)
    except Exception:
        chall_pipe.fit(chall_x, chall_y)

    now_iso = datetime.now(timezone.utc).isoformat()
    state[task] = {
        "last_train_time": now_iso,
        "rows_used_in_last_train": len(chall_x),
        "verified_count_at_last_train": len(verified_rows),
        "llm_pseudo_used": len(llm_pseudo),
        "recency_half_life_days": half_life,
    }
    _save_retrain_state(state)

    # Compare champion and challenger on real gold set ONLY
    gold_x, gold_y, gold_stats = _load_real_gold_with_stats(task, real_gold_path=real_gold_path)
    if len(gold_x) < min_real_gold:
        return {
            "status": "kept_champion",
            "promoted": False,
            "reasons": [f"Real gold set has {len(gold_x)} rows (< {min_real_gold} required for promotion)."],
            "gold_stats": gold_stats,
            "champion_eval": None,
            "challenger_eval": None,
            "verified_new_used": len(verified_rows),
            "llm_pseudo_used": len(llm_pseudo),
        }

    chall_eval = _eval_pipeline(chall_pipe, gold_x, gold_y, class_order)
    champ_bundle = joblib.load(target_artifact) if target_artifact.exists() else None
    if champ_bundle:
        champ_eval = _eval_pipeline(champ_bundle["pipeline"], gold_x, gold_y, class_order)
    else:
        champ_eval = {"macro_f1": 0.0, "per_class": {}}

    promote, reasons = should_promote(champ_eval, chall_eval)
    if promote:
        meta = dict((champ_bundle or {}).get("metadata") or {})
        meta.update(chall_eval)
        meta["promoted_from_retrain"] = True
        meta["sklearn_version"] = sklearn.__version__
        meta["promoted_at"] = datetime.now(timezone.utc).isoformat()
        target_artifact.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": chall_pipe, "metadata": meta}, target_artifact)

        # Write promotion record & hot-reload classifier
        promo_log = _promotion_log_path()
        promo_log.parent.mkdir(parents=True, exist_ok=True)
        with promo_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "task": task,
                "promoted_at": meta["promoted_at"],
                "artifact": str(target_artifact),
                "champion_macro_f1": champ_eval["macro_f1"],
                "challenger_macro_f1": chall_eval["macro_f1"],
                "real_gold_rows": len(gold_x),
                "verified_new_used": len(verified_rows),
                "llm_pseudo_used": len(llm_pseudo),
            }) + "\n")
        classifier_registry.reload(task)

    if log_mlflow:
        log_mlflow_run(
            run_name="phase4_challenger_retrain",
            params={"task": task, "verified_new": len(verified_rows), "llm_pseudo": len(llm_pseudo), "promoted": promote},
            metrics={"champion_macro_f1": champ_eval["macro_f1"], "challenger_macro_f1": chall_eval["macro_f1"]},
        )

    return {
        "status": "promoted" if promote else "kept_champion",
        "promoted": promote,
        "reasons": reasons,
        "gold_stats": gold_stats,
        "champion_eval": champ_eval,
        "challenger_eval": chall_eval,
        "verified_new_used": len(verified_rows),
        "llm_pseudo_used": len(llm_pseudo),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="BrandPulse Challenger Retrain & Promotion Gate")
    parser.add_argument("--task", default="sentiment", choices=["sentiment", "category", "format", "hook"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    res = run_retrain(task=args.task, force=args.force)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
