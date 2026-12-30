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
    from sklearn.metrics import confusion_matrix, precision_score, recall_score

    preds = [str(p).strip().lower() for p in pipe.predict(texts)]
    y_true = [str(y).strip().lower() for y in labels]
    counts = Counter(y_true)
    included_classes = tuple(cls for cls in class_order if counts.get(cls, 0) >= min_class_rows)
    excluded_classes = [cls for cls in class_order if counts.get(cls, 0) < min_class_rows]

    eval_classes = included_classes if included_classes else tuple(cls for cls in class_order if counts.get(cls, 0) > 0)
    if eval_classes:
        macro, f1_lo, f1_hi = bootstrap_macro_f1_ci(y_true, preds, eval_classes)
        prec_macro = round(float(precision_score(y_true, preds, labels=list(eval_classes), average="macro", zero_division=0)), 4)
        rec_macro = round(float(recall_score(y_true, preds, labels=list(eval_classes), average="macro", zero_division=0)), 4)
        cm = confusion_matrix(y_true, preds, labels=list(eval_classes)).tolist()
    else:
        macro, f1_lo, f1_hi = 0.0, 0.0, 0.0
        prec_macro, rec_macro, cm = 0.0, 0.0, []

    correct = sum(1 for a, b in zip(y_true, preds) if a == b)
    acc, acc_lo, acc_hi = wilson_interval(correct, len(y_true))
    per_cls: dict[str, Any] = {}
    for cls in class_order:
        n_c = int(counts.get(cls, 0))
        if n_c < min_class_rows:
            per_cls[cls] = {"f1": None, "n": n_c, "status": f"too few rows (n={n_c})"}
        else:
            f1_c = float(f1_score(y_true, preds, labels=[cls], average="macro", zero_division=0))
            per_cls[cls] = {"f1": round(f1_c, 4), "n": n_c, "status": "ok"}
    return {
        "macro_f1": macro,
        "macro_f1_ci": [f1_lo, f1_hi],
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "confusion_matrix": cm,
        "confusion_matrix_labels": list(eval_classes),
        "included_classes": list(included_classes),
        "excluded_classes": excluded_classes,
        "min_class_rows_for_macro": min_class_rows,
        "accuracy": acc,
        "accuracy_ci": [acc_lo, acc_hi],
        "n": len(y_true),
        "metric_origin": "REAL-GOLD",
        "per_class": per_cls,
    }


def _training_history_path() -> Path:
    env_dir = os.environ.get("BRANDPULSE_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / "labels" / "training_history.jsonl"
    return ROOT / "data" / "labels" / "training_history.jsonl"


def _ablation_log_path() -> Path:
    env_dir = os.environ.get("BRANDPULSE_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / "labels" / "ablation_history.jsonl"
    return ROOT / "data" / "labels" / "ablation_history.jsonl"


def load_consensus_rows(task: str, path: Optional[Path] = None) -> list[dict[str, Any]]:
    """Load real-only llm_consensus rows for a task (strictly rejects non-real data_origin)."""
    from labelling import get_consensus_path
    from labels_config import get_task_classes

    target = path or get_consensus_path()
    if not target.exists():
        return []
    t_key = task.strip().lower()
    allowed = set(get_task_classes(t_key))
    rows: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if str(r.get("task") or "").strip().lower() != t_key:
            continue
        if str(r.get("label_source") or "").strip().lower() != "llm_consensus":
            continue
        if str(r.get("data_origin") or "").strip().lower() != "real":
            continue
        lbl = str(r.get("label") or "").strip().lower()
        txt = str(r.get("text") or "").strip()
        if not txt or (allowed and lbl not in allowed):
            continue
        rows.append({**r, "label": lbl, "text": txt})
    return rows


def cap_other_class(rows: list[dict[str, Any]], max_share: float = 0.30) -> tuple[list[dict[str, Any]], int]:
    """Cap class 'other' at max_share (default 30%) of total training rows."""
    if not rows:
        return [], 0
    non_other = [r for r in rows if str(r.get("label") or "").strip().lower() != "other"]
    other = [r for r in rows if str(r.get("label") or "").strip().lower() == "other"]
    if not other:
        return rows, 0
    if not non_other:
        # Avoid empty training set if literally all rows are 'other'
        return rows, 0
    # max_other / (len(non_other) + max_other) <= max_share
    max_other = int((max_share / max(1e-6, 1.0 - max_share)) * len(non_other))
    # Sort newest first so we keep the freshest 'other' examples
    other_sorted = sorted(other, key=lambda r: str(r.get("labelled_at") or r.get("published_at") or ""), reverse=True)
    kept_other = other_sorted[:max_other]
    dropped = max(0, len(other) - len(kept_other))
    return non_other + kept_other, dropped


def dedupe_near_duplicates(rows: list[dict[str, Any]], threshold: float = 0.90) -> tuple[list[dict[str, Any]], int]:
    """Remove exact normalized duplicates and TF-IDF near-duplicates (cosine >= threshold)."""
    if len(rows) <= 1:
        return rows, 0
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    # First exact normalized dedupe
    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    removed = 0
    for r in rows:
        norm = " ".join(str(r.get("text") or "").lower().split())
        if not norm or norm in seen:
            removed += 1
            continue
        seen.add(norm)
        uniq.append(r)

    if len(uniq) <= 1:
        return uniq, removed

    texts = [str(r.get("text") or "") for r in uniq]
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        mat = vec.fit_transform(texts)
        sim = cosine_similarity(mat)
    except Exception:
        return uniq, removed

    kept_idx: list[int] = []
    for i in range(len(uniq)):
        if any(sim[i, j] >= threshold for j in kept_idx):
            removed += 1
            continue
        kept_idx.append(i)
    return [uniq[i] for i in kept_idx], removed


def _load_audited_eval_set(
    task: str,
    real_gold_path: Optional[Path] = None,
) -> tuple[list[str], list[str], dict[str, int], bool, str]:
    """Load audited human labels from data/audit/audit_<task>.csv first, else data/gold/*.csv.

    Returns (texts, labels, stats, is_audited, metric_display_label).
    """
    from labels_config import get_task_classes

    env_audit = os.environ.get("BRANDPULSE_AUDIT_DIR", "").strip()
    audit_dir = Path(env_audit) if env_audit else (ROOT / "data" / "audit")
    audit_csv = audit_dir / f"audit_{task}.csv"
    allowed = set(get_task_classes(task))

    if real_gold_path is None and audit_csv.exists():
        xs: list[str] = []
        ys: list[str] = []
        stats = {"total_rows": 0, "valid_rows": 0, "empty_labels_ignored": 0, "invalid_labels_ignored": 0, "empty_text_ignored": 0}
        with audit_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                stats["total_rows"] += 1
                txt = str(row.get("text") or "").strip()
                lbl = str(row.get("human_label_1") or "").strip().lower()
                if not txt:
                    stats["empty_text_ignored"] += 1
                    continue
                if not lbl:
                    stats["empty_labels_ignored"] += 1
                    continue
                if allowed and lbl not in allowed:
                    stats["invalid_labels_ignored"] += 1
                    continue
                xs.append(txt)
                ys.append(lbl)
                stats["valid_rows"] += 1
        if xs:
            return xs, ys, stats, True, "accuracy (audited vs human)"

    gx, gy, gs = _load_real_gold_with_stats(task, real_gold_path=real_gold_path)
    if gx:
        return gx, gy, gs, True, "accuracy (real gold)"
    return [], [], gs, False, "agreement with LLM labels (unaudited)"


def _compute_recency_weights(rows: list[dict[str, Any]], half_life_days: float = 60.0) -> list[float]:
    now = datetime.now(timezone.utc)
    hl = max(1.0, float(half_life_days))
    weights: list[float] = []
    for r in rows:
        ts_raw = r.get("labelled_at") or r.get("verified_at") or r.get("published_at") or r.get("collected_at") or r.get("timestamp")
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


def _run_ablation(
    real_rows: list[dict[str, Any]],
    base_x: list[str],
    base_y: list[str],
    eval_x: list[str],
    eval_y: list[str],
    class_order: tuple[str, ...],
    half_life: float,
    task: str,
    is_audited: bool,
) -> dict[str, Any]:
    """Compare real_only vs templates_only vs both on the evaluation set."""
    metric_label = "accuracy (audited)" if is_audited else "agreement with LLM labels (unaudited)"
    out: dict[str, Any] = {"metric_label": metric_label, "task": task}
    if not eval_x:
        return out

    variants = {}
    if real_rows:
        variants["real_only"] = (
            [r["text"] for r in real_rows],
            [r["label"] for r in real_rows],
            _compute_recency_weights(real_rows, half_life_days=half_life),
        )
    if base_x:
        variants["templates_only"] = (base_x, base_y, [1.0] * len(base_x))
    if real_rows and base_x:
        variants["both"] = (
            base_x + [r["text"] for r in real_rows],
            base_y + [r["label"] for r in real_rows],
            [0.5] * len(base_x) + _compute_recency_weights(real_rows, half_life_days=half_life),
        )

    for vname, (vx, vy, vw) in variants.items():
        if len(set(vy)) < 2:
            out[vname] = {"skipped": True, "reason": "single_class"}
            continue
        pipe = _build_text_pipeline(seed=42)
        try:
            pipe.fit(vx, vy, clf__sample_weight=vw)
        except Exception:
            pipe.fit(vx, vy)
        ev = _eval_pipeline(pipe, eval_x, eval_y, class_order)
        out[vname] = {
            "train_rows": len(vx),
            "macro_f1": ev["macro_f1"],
            "macro_f1_ci": ev["macro_f1_ci"],
            "score": ev["accuracy"],
            "score_label": metric_label,
        }

    log_path = _ablation_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"recorded_at": datetime.now(timezone.utc).isoformat(), **out}) + "\n")
    return out


def run_retrain(
    task: str = "sentiment",
    min_verified: int = 200,
    min_consensus: Optional[int] = None,
    force: bool = False,
    log_mlflow: bool = True,
    artifact_path: Optional[Path] = None,
    real_gold_path: Optional[Path] = None,
    min_real_gold: int = 100,
    consensus_path: Optional[Path] = None,
    audit_dir: Optional[Path] = None,
    gold_dir: Optional[Path] = None,
) -> dict[str, Any]:
    from check_leakage import LeakageError, check_against_gold_and_audit
    from labels_config import get_task_classes

    task = task.strip().lower()
    if task not in TASK_CONFIG:
        raise ValueError(f"Unsupported task '{task}'. Choose from {sorted(TASK_CONFIG)}.")

    cfg = TASK_CONFIG[task]
    target_artifact = artifact_path or cfg["artifact"]
    class_order = get_task_classes(task) or cfg["classes"]
    consensus_trigger = int(
        min_consensus
        if min_consensus is not None
        else (os.environ.get("RETRAIN_MIN_CONSENSUS_ROWS", "300") or "300")
    )
    use_templates = os.environ.get("ENABLE_TEMPLATE_WARM_START", "false").strip().lower() in {"1", "true", "yes", "on"}
    max_other_share = float(os.environ.get("MAX_OTHER_SHARE", "0.30") or "0.30")
    half_life = float(os.environ.get("RETRAIN_RECENCY_HALF_LIFE_DAYS", "60") or "60")

    # Load real-only llm_consensus rows + optional legacy human-verified rows
    consensus_raw = load_consensus_rows(task, path=consensus_path)
    v_path = VERIFIED_NEW_LOG if VERIFIED_NEW_LOG != ROOT / "data" / "labels" / "verified_new.jsonl" else _verified_new_path(VERIFIED_NEW_LOG)
    verified_rows = load_verified_rows(task, path=v_path)

    # Preserve inter-annotator kappa guard when human double-annotated pairs exist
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
    last_consensus_count = int((state.get(task) or {}).get("consensus_count_at_last_train") or 0)
    new_consensus_since_last = max(0, len(consensus_raw) - last_consensus_count)

    drift = compute_daily_drift(log_mlflow=False)
    # Trigger on N new llm_consensus rows (default 300) OR drift alert OR explicit force
    triggered = force or (new_consensus_since_last >= consensus_trigger) or bool(drift.get("drift_alert"))
    if not triggered:
        return {
            "status": "skipped",
            "promoted": False,
            "reason": f"new_llm_consensus_since_last_train={new_consensus_since_last} (< {consensus_trigger}) and no drift alert.",
            "new_llm_consensus_since_last_train": new_consensus_since_last,
            "consensus_total": len(consensus_raw),
            "retrain_threshold": consensus_trigger,
            "verified_total": len(verified_rows),
            "drift": drift,
        }

    # Build clean real training pool: exclude any gold/audit overlap from legacy verified_rows, dedupe, and cap 'other' at 30%
    from check_leakage import load_protected_texts
    _g_txt, _a_txt = load_protected_texts(task, gold_dir=gold_dir or (real_gold_path.parent if real_gold_path else None), audit_dir=audit_dir)
    _prot_norm = {" ".join(t.lower().split()) for t in (_g_txt + _a_txt)}
    verified_clean = [r for r in verified_rows if " ".join(str(r.get("text") or "").lower().split()) not in _prot_norm]
    combined_real = consensus_raw + verified_clean
    deduped_real, near_dups_removed = dedupe_near_duplicates(combined_real, threshold=0.90)
    capped_real, other_dropped = cap_other_class(deduped_real, max_share=max_other_share)

    # Leakage gate against BOTH gold and audit sets — ABORT on any overlap
    real_texts = [r["text"] for r in capped_real]
    if real_texts:
        check_against_gold_and_audit(
            task=task,
            train_texts=real_texts,
            gold_dir=gold_dir or (real_gold_path.parent if real_gold_path else None),
            audit_dir=audit_dir,
            threshold=0.85,
        )

    base_x, base_y = _build_base_train(task)
    if use_templates or not capped_real:
        chall_x = (base_x if use_templates else []) + [r["text"] for r in capped_real]
        chall_y = (base_y if use_templates else []) + [r["label"] for r in capped_real]
        sample_weights = (
            ([0.5] * len(base_x) if use_templates else [])
            + _compute_recency_weights(capped_real, half_life_days=half_life)
        )
        if not chall_x:
            chall_x, chall_y, sample_weights = base_x, base_y, [1.0] * len(base_x)
    else:
        chall_x = [r["text"] for r in capped_real]
        chall_y = [r["label"] for r in capped_real]
        sample_weights = _compute_recency_weights(capped_real, half_life_days=half_life)

    # Legacy high-confidence LLM pseudo-labels (>= 0.8), capped at 20% of verified_new
    llm_pseudo: list[dict[str, Any]] = []
    p_path = PREDICTIONS_LOG if PREDICTIONS_LOG != ROOT / "data" / "monitoring" / "predictions.jsonl" else _predictions_path(PREDICTIONS_LOG)
    if p_path.exists() and verified_rows:
        cap = max(0, len(verified_rows) // 5)
        for line in p_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                p = json.loads(line)
            except Exception:
                continue
            if p.get("task") == task and p.get("source") == "llm" and float(p.get("confidence", 0)) >= 0.80:
                llm_pseudo.append({"text": p["text"], "label": p["label"], "llm_pseudo": True})
                if len(llm_pseudo) >= cap:
                    break

    if len(set(chall_y)) < 2:
        # Allow legacy single-class verified_rows test when template fallback is off
        if verified_rows and base_x:
            chall_x = base_x + [r["text"] for r in verified_rows] + [r["text"] for r in llm_pseudo]
            chall_y = base_y + [r["label"] for r in verified_rows] + [r["label"] for r in llm_pseudo]
            sample_weights = [1.0] * len(base_x) + _compute_recency_weights(verified_rows, half_life_days=half_life) + [0.5] * len(llm_pseudo)
        else:
            return {
                "status": "skipped",
                "promoted": False,
                "reason": f"Only {len(set(chall_y))} class present in training pool; need >= 2 classes.",
                "consensus_used": len(capped_real),
                "verified_new_used": len(verified_rows),
                "llm_pseudo_used": len(llm_pseudo),
                "other_dropped": other_dropped,
                "near_dups_removed": near_dups_removed,
            }

    from collections import Counter as _ClsCounter
    cls_counts_train = _ClsCounter(chall_y)
    min_cls_cnt = min(cls_counts_train.values()) if cls_counts_train else 0
    if min_cls_cnt < 3:
        return {
            "status": "skipped",
            "promoted": False,
            "reason": f"Need at least 3 examples per class for 3-fold calibration (smallest class has {min_cls_cnt}).",
            "class_counts": dict(cls_counts_train),
            "consensus_used": len(capped_real),
            "verified_new_used": len(verified_rows),
            "llm_pseudo_used": len(llm_pseudo),
            "other_dropped": other_dropped,
            "near_dups_removed": near_dups_removed,
        }

    chall_pipe = _build_text_pipeline(seed=42)
    try:
        chall_pipe.fit(chall_x, chall_y, clf__sample_weight=sample_weights)
    except Exception:
        chall_pipe.fit(chall_x, chall_y)

    now_iso = datetime.now(timezone.utc).isoformat()
    state[task] = {
        "last_train_time": now_iso,
        "rows_used_in_last_train": len(chall_x),
        "consensus_count_at_last_train": len(consensus_raw),
        "verified_count_at_last_train": len(verified_rows),
        "other_dropped": other_dropped,
        "near_dups_removed": near_dups_removed,
        "template_warm_start": use_templates,
        "recency_half_life_days": half_life,
    }
    _save_retrain_state(state)

    # Evaluate on audited human gold set ONLY (audit CSV first, then data/gold/*.csv)
    gold_x, gold_y, gold_stats, is_audited, metric_label = _load_audited_eval_set(task, real_gold_path=real_gold_path)

    # Log ablation (real_only vs templates_only vs both)
    ablation = _run_ablation(
        real_rows=capped_real,
        base_x=base_x,
        base_y=base_y,
        eval_x=gold_x,
        eval_y=gold_y,
        class_order=class_order,
        half_life=half_life,
        task=task,
        is_audited=is_audited,
    )

    if len(gold_x) < min_real_gold:
        result = {
            "status": "kept_champion",
            "promoted": False,
            "metric_label": metric_label,
            "audited": is_audited,
            "reasons": [f"Audited gold set has {len(gold_x)} rows (< {min_real_gold} required for promotion)."],
            "gold_stats": gold_stats,
            "champion_eval": None,
            "challenger_eval": None,
            "consensus_used": len(capped_real),
            "verified_new_used": len(verified_rows),
            "llm_pseudo_used": len(llm_pseudo),
            "other_dropped": other_dropped,
            "near_dups_removed": near_dups_removed,
            "template_warm_start": use_templates,
            "ablation": ablation,
        }
        _append_training_history(task, result)
        return result

    chall_eval = _eval_pipeline(chall_pipe, gold_x, gold_y, class_order)
    chall_eval["metric_label"] = metric_label
    chall_eval["audited"] = is_audited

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
        meta["promoted_at"] = now_iso
        meta["training_source"] = "llm_consensus_plus_templates" if use_templates else "llm_consensus_real_only"
        target_artifact.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": chall_pipe, "metadata": meta}, target_artifact)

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
                "consensus_used": len(capped_real),
                "other_dropped": other_dropped,
                "near_dups_removed": near_dups_removed,
                "template_warm_start": use_templates,
            }) + "\n")
        classifier_registry.reload(task)

    if log_mlflow:
        log_mlflow_run(
            run_name="llm_consensus_challenger_retrain",
            params={
                "task": task,
                "consensus_used": len(capped_real),
                "template_warm_start": use_templates,
                "promoted": promote,
            },
            metrics={"champion_macro_f1": champ_eval["macro_f1"], "challenger_macro_f1": chall_eval["macro_f1"]},
        )

    result = {
        "status": "promoted" if promote else "kept_champion",
        "promoted": promote,
        "metric_label": metric_label,
        "audited": is_audited,
        "reasons": reasons,
        "gold_stats": gold_stats,
        "champion_eval": champ_eval,
        "challenger_eval": chall_eval,
        "consensus_used": len(capped_real),
        "verified_new_used": len(verified_rows),
        "llm_pseudo_used": len(llm_pseudo),
        "other_dropped": other_dropped,
        "near_dups_removed": near_dups_removed,
        "template_warm_start": use_templates,
        "ablation": ablation,
    }
    _append_training_history(task, result)
    return result


def _append_training_history(task: str, result: dict[str, Any]) -> None:
    path = _training_history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "task": task,
        "status": result.get("status"),
        "promoted": result.get("promoted"),
        "metric_label": result.get("metric_label"),
        "consensus_used": result.get("consensus_used", 0),
        "other_dropped": result.get("other_dropped", 0),
        "near_dups_removed": result.get("near_dups_removed", 0),
        "template_warm_start": result.get("template_warm_start", False),
        "champion_macro_f1": (result.get("champion_eval") or {}).get("macro_f1"),
        "challenger_macro_f1": (result.get("challenger_eval") or {}).get("macro_f1"),
        "reasons": result.get("reasons", []),
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="BrandPulse Challenger Retrain & Promotion Gate (LLM-Consensus)")
    parser.add_argument("--task", default="category", choices=["sentiment", "category", "format", "hook"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--min-consensus", type=int, default=None)
    args = parser.parse_args()
    res = run_retrain(task=args.task, force=args.force, min_consensus=args.min_consensus)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
