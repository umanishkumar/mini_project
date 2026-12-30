"""Model monitoring: live prediction logging, low-confidence/disagreement review queue, label gate, and daily drift check."""

from __future__ import annotations

import csv
import json
import os
import random
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from sklearn.metrics import cohen_kappa_score

from .datasets import CATEGORY_CLASSES, FORMAT_CLASSES, SENTIMENT_CLASSES
from .hooks import HOOK_CLASSES
from .mlflow_utils import log_mlflow_run

ROOT = Path(__file__).resolve().parent.parent.parent
MONITORING_DIR = ROOT / "data" / "monitoring"
_DEFAULT_PREDICTIONS_LOG = MONITORING_DIR / "predictions.jsonl"
_DEFAULT_REVIEW_QUEUE_LOG = MONITORING_DIR / "review_queue.jsonl"
_DEFAULT_VERIFIED_NEW_LOG = ROOT / "data" / "labels" / "verified_new.jsonl"
PREDICTIONS_LOG = _DEFAULT_PREDICTIONS_LOG
REVIEW_QUEUE_LOG = _DEFAULT_REVIEW_QUEUE_LOG
VERIFIED_NEW_LOG = _DEFAULT_VERIFIED_NEW_LOG
GOLD_DIR = ROOT / "data" / "gold"


def get_gold_dir(gold_dir: Optional[Path] = None) -> Path:
    if gold_dir is not None and gold_dir != GOLD_DIR:
        return gold_dir
    env_gold = os.environ.get("BRANDPULSE_GOLD_DIR", "").strip()
    if env_gold:
        return Path(env_gold)
    return GOLD_DIR

SECOND_REVIEW_SAMPLE_RATE = float(os.environ.get("SECOND_REVIEW_SAMPLE_RATE", "0.15"))

_LOCK = threading.Lock()


class LabelRejected(ValueError):
    """Raised when a human-verified label fails entry validation."""


def _resolve_runtime_path(
    path: Optional[Path],
    module_const: Path,
    default_const: Path,
    rel_under_data_dir: Path,
) -> Path:
    if path is not None and path != default_const:
        return path
    if module_const != default_const:
        return module_const
    env_dir = os.environ.get("BRANDPULSE_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / rel_under_data_dir
    return default_const


def _predictions_path(path: Optional[Path] = None) -> Path:
    return _resolve_runtime_path(path, PREDICTIONS_LOG, _DEFAULT_PREDICTIONS_LOG, Path("monitoring") / "predictions.jsonl")


def _review_queue_path(path: Optional[Path] = None) -> Path:
    return _resolve_runtime_path(path, REVIEW_QUEUE_LOG, _DEFAULT_REVIEW_QUEUE_LOG, Path("monitoring") / "review_queue.jsonl")


def _verified_new_path(path: Optional[Path] = None) -> Path:
    return _resolve_runtime_path(path, VERIFIED_NEW_LOG, _DEFAULT_VERIFIED_NEW_LOG, Path("labels") / "verified_new.jsonl")


def allowed_labels(task: str) -> Optional[set[str]]:
    """Return the valid label set for a supported task (config-driven via labels.yaml), or None if unknown."""
    from labels_config import get_task_classes

    t = (task or "").strip().lower()
    if t not in ("sentiment", "category", "format", "hook"):
        return None
    classes = get_task_classes(t)
    if classes:
        return set(classes)
    mapping = {
        "sentiment": set(SENTIMENT_CLASSES),
        "category": set(CATEGORY_CLASSES),
        "format": set(FORMAT_CLASSES),
        "hook": set(HOOK_CLASSES),
    }
    return mapping.get(t)


def _normalize_text(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def _gold_texts(gold_dir: Path = GOLD_DIR) -> set[str]:
    texts: set[str] = set()
    if not gold_dir.exists():
        return texts
    for csv_path in sorted(gold_dir.glob("*.csv")):
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    for col in ("text", "caption", "hook"):
                        val = row.get(col)
                        if val and val.strip():
                            texts.add(_normalize_text(val))
        except Exception:
            continue
    return texts


def validate_verified_label(
    task: str,
    text: str,
    label: str,
    annotator_id: str,
    verified_out_path: Optional[Path] = None,
    gold_dir: Path = GOLD_DIR,
) -> str:
    """Validate a verified label before writing to verified_new.jsonl. Returns normalized label."""
    t = (task or "").strip().lower()
    classes = allowed_labels(t)
    if classes is None:
        raise LabelRejected(f"Unknown task '{task}'.")

    clean_label = (label or "").strip().lower()
    if clean_label not in classes:
        raise LabelRejected(f"Invalid label '{label}' for task '{t}'. Allowed: {sorted(classes)}")

    if not (annotator_id or "").strip():
        raise LabelRejected("annotator_id must not be blank.")

    norm_text = _normalize_text(text)
    if not norm_text:
        raise LabelRejected("text must not be empty.")

    if norm_text in _gold_texts(gold_dir):
        raise LabelRejected("Text is already present in gold evaluation set.")

    v_path = _verified_new_path(verified_out_path)
    for row in _read_jsonl(v_path):
        if (row.get("task") or "").strip().lower() == t and _normalize_text(row.get("text", "")) == norm_text:
            raise LabelRejected(f"Duplicate text for task '{t}' in verified_new.jsonl.")

    return clean_label


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with _LOCK:
        rows: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
        return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def log_prediction(
    task: str,
    text: str,
    label: str,
    confidence: float,
    source: str,
    model_version: str,
    domain: Optional[str] = None,
    llm_label: Optional[str] = None,
    threshold: float = 0.60,
    predictions_path: Optional[Path] = None,
    review_queue_path: Optional[Path] = None,
    second_review_rate: Optional[float] = None,
) -> dict[str, Any]:
    """Log every live prediction; route low-confidence or model-vs-LLM disagreements to review queue."""
    p_path = _predictions_path(predictions_path)
    q_path = _review_queue_path(review_queue_path)
    pred_id = f"pred_{uuid.uuid4().hex[:12]}"
    now = datetime.now(timezone.utc).isoformat()
    disagreed = bool(llm_label and llm_label != label)
    low_conf = float(confidence) < threshold or source in ("llm_fallback", "ml_low_confidence")

    row = {
        "id": pred_id,
        "timestamp": now,
        "task": task,
        "domain": domain or "other",
        "model_version": model_version,
        "label": label,
        "confidence": round(float(confidence), 4),
        "source": source,
        "llm_label": llm_label,
        "disagreed": disagreed,
        "text": (text or "")[:400],
    }
    _append_jsonl(p_path, row)

    if low_conf or disagreed:
        rate = SECOND_REVIEW_SAMPLE_RATE if second_review_rate is None else float(second_review_rate)
        requires_second = random.random() < rate
        q_item = {
            "id": pred_id,
            "timestamp": now,
            "task": task,
            "domain": domain or "other",
            "text": (text or "")[:400],
            "model_label": label,
            "confidence": round(float(confidence), 4),
            "source": source,
            "llm_label": llm_label,
            "reason": "disagreement" if disagreed else "low_confidence",
            "status": "pending",
            "requires_second_review": requires_second,
        }
        _append_jsonl(q_path, q_item)

    return row


def get_review_queue(
    status: str = "pending",
    review_queue_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    rows = _read_jsonl(_review_queue_path(review_queue_path))
    if status == "all":
        return rows
    return [r for r in rows if r.get("status", "pending") == status]


def resolve_review_item(
    item_id: str,
    verified_label: str,
    annotator_id: str = "human_reviewer",
    review_queue_path: Optional[Path] = None,
    verified_out_path: Optional[Path] = None,
    gold_dir: Path = GOLD_DIR,
) -> Optional[dict[str, Any]]:
    q_path = _review_queue_path(review_queue_path)
    v_path = _verified_new_path(verified_out_path)
    rows = _read_jsonl(q_path)
    target_idx: Optional[int] = None
    for idx, r in enumerate(rows):
        if r.get("id") == item_id:
            target_idx = idx
            break
    if target_idx is None:
        return None

    r = rows[target_idx]
    if r.get("status") == "verified":
        raise LabelRejected("Review item is already verified.")

    clean_annotator = (annotator_id or "").strip()
    clean_label = validate_verified_label(
        task=r.get("task", ""),
        text=r.get("text", ""),
        label=verified_label,
        annotator_id=clean_annotator,
        verified_out_path=v_path,
        gold_dir=gold_dir,
    )

    now = datetime.now(timezone.utc).isoformat()
    requires_second = bool(r.get("requires_second_review"))

    if requires_second and r.get("status") != "awaiting_second_review":
        r["status"] = "awaiting_second_review"
        r["first_label"] = clean_label
        r["first_annotator_id"] = clean_annotator
        r["first_reviewed_at"] = now
        _write_jsonl(q_path, rows)
        return dict(r)

    if r.get("status") == "awaiting_second_review":
        if clean_annotator == (r.get("first_annotator_id") or "").strip():
            raise LabelRejected("Second review requires a different annotator_id.")
        r["second_label"] = clean_label
        r["second_annotator_id"] = clean_annotator

    r["status"] = "verified"
    r["verified_label"] = clean_label
    r["annotator_id"] = clean_annotator
    r["verified_at"] = now
    target = dict(r)

    _write_jsonl(q_path, rows)
    verified_record: dict[str, Any] = {
        "id": target["id"],
        "task": target["task"],
        "domain": target.get("domain", "other"),
        "text": target["text"],
        "label": target["verified_label"],
        "annotator_id": clean_annotator,
        "verified_at": target["verified_at"],
    }
    if "first_label" in target:
        verified_record["first_label"] = target["first_label"]
        verified_record["first_annotator_id"] = target.get("first_annotator_id")
    if "second_label" in target:
        verified_record["second_label"] = target["second_label"]
        verified_record["second_annotator_id"] = target.get("second_annotator_id")
    _append_jsonl(v_path, verified_record)
    return target


def label_agreement(review_queue_path: Optional[Path] = None) -> dict[str, Any]:
    """Compute Cohen's kappa per task from double-reviewed queue items."""
    rows = _read_jsonl(_review_queue_path(review_queue_path))
    by_task: dict[str, list[tuple[str, str]]] = {}
    for r in rows:
        l1 = r.get("first_label")
        l2 = r.get("second_label")
        t = (r.get("task") or "").strip().lower()
        if t and l1 and l2:
            by_task.setdefault(t, []).append((str(l1), str(l2)))

    result: dict[str, Any] = {}
    for t, pairs in by_task.items():
        y1 = [p[0] for p in pairs]
        y2 = [p[1] for p in pairs]
        agree = sum(1 for a, b in pairs if a == b)
        if y1 == y2:
            kappa = 1.0
        else:
            val = float(cohen_kappa_score(y1, y2))
            kappa = 0.0 if val != val else val  # guard NaN
        result[t] = {
            "pairs": len(pairs),
            "kappa": round(kappa, 4),
            "agreement_rate": round(agree / len(pairs), 4),
        }
    return result


def compute_daily_drift(
    low_conf_threshold: float = 0.60,
    alert_low_conf_share: float = 0.35,
    alert_disagreement_share: float = 0.25,
    predictions_path: Optional[Path] = None,
    review_queue_path: Optional[Path] = None,
    log_mlflow: bool = False,
) -> dict[str, Any]:
    """Compute share of low-confidence predictions, class mix, rule-fallback share, agreement, and drift."""
    preds = _read_jsonl(_predictions_path(predictions_path))
    agreement = label_agreement(review_queue_path=review_queue_path)
    total = len(preds)
    if total == 0:
        return {
            "total_predictions": 0,
            "low_conf_share": 0.0,
            "disagreement_share": 0.0,
            "rule_fallback_share": 0.0,
            "class_mix": {},
            "label_agreement": agreement,
            "drift_alert": False,
            "reasons": [],
        }

    low_conf_count = sum(1 for p in preds if float(p.get("confidence", 1.0)) < low_conf_threshold)
    disagreed_count = sum(1 for p in preds if p.get("disagreed"))
    fallback_count = sum(1 for p in preds if p.get("source") == "rule_fallback")
    low_conf_share = round(low_conf_count / total, 4)
    disagreement_share = round(disagreed_count / total, 4)
    rule_fallback_share = round(fallback_count / total, 4)

    class_counts = Counter(p.get("label", "other") for p in preds)
    class_mix = {k: round(v / total, 4) for k, v in class_counts.items()}

    reasons: list[str] = []
    if low_conf_share >= alert_low_conf_share:
        reasons.append(f"Low-confidence share {low_conf_share:.2%} >= {alert_low_conf_share:.0%}")
    if disagreement_share >= alert_disagreement_share:
        reasons.append(f"Model-vs-LLM disagreement {disagreement_share:.2%} >= {alert_disagreement_share:.0%}")

    drift_alert = len(reasons) > 0
    if log_mlflow:
        log_mlflow_run(
            run_name="phase4_daily_drift_monitor",
            params={"total_predictions": total},
            metrics={
                "low_conf_share": low_conf_share,
                "disagreement_share": disagreement_share,
                "drift_alert": 1.0 if drift_alert else 0.0,
            },
        )

    return {
        "total_predictions": total,
        "low_conf_share": low_conf_share,
        "disagreement_share": disagreement_share,
        "rule_fallback_share": rule_fallback_share,
        "class_mix": class_mix,
        "label_agreement": agreement,
        "drift_alert": drift_alert,
        "reasons": reasons,
    }
