"""Model monitoring: live prediction logging, low-confidence/disagreement review queue, and daily drift check."""

from __future__ import annotations

import json
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .mlflow_utils import log_mlflow_run

ROOT = Path(__file__).resolve().parent.parent.parent
MONITORING_DIR = ROOT / "data" / "monitoring"
PREDICTIONS_LOG = MONITORING_DIR / "predictions.jsonl"
REVIEW_QUEUE_LOG = MONITORING_DIR / "review_queue.jsonl"
VERIFIED_NEW_LOG = ROOT / "data" / "labels" / "verified_new.jsonl"

_LOCK = threading.Lock()


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with _LOCK:
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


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
    predictions_path: Path = PREDICTIONS_LOG,
    review_queue_path: Path = REVIEW_QUEUE_LOG,
) -> dict[str, Any]:
    """Log every live prediction; route low-confidence or model-vs-LLM disagreements to review queue."""
    pred_id = f"pred_{uuid.uuid4().hex[:12]}"
    now = datetime.now(timezone.utc).isoformat()
    disagreed = bool(llm_label and llm_label != label)
    low_conf = float(confidence) < threshold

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
    _append_jsonl(predictions_path, row)

    if low_conf or disagreed:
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
        }
        _append_jsonl(review_queue_path, q_item)

    return row


def get_review_queue(
    status: str = "pending",
    review_queue_path: Path = REVIEW_QUEUE_LOG,
) -> list[dict[str, Any]]:
    rows = _read_jsonl(review_queue_path)
    if status == "all":
        return rows
    return [r for r in rows if r.get("status", "pending") == status]


def resolve_review_item(
    item_id: str,
    verified_label: str,
    annotator_id: str = "human_reviewer",
    review_queue_path: Path = REVIEW_QUEUE_LOG,
    verified_out_path: Path = VERIFIED_NEW_LOG,
) -> Optional[dict[str, Any]]:
    rows = _read_jsonl(review_queue_path)
    target = None
    for r in rows:
        if r.get("id") == item_id:
            r["status"] = "verified"
            r["verified_label"] = verified_label.strip().lower()
            r["annotator_id"] = annotator_id
            r["verified_at"] = datetime.now(timezone.utc).isoformat()
            target = dict(r)
            break
    if target is None:
        return None
    _write_jsonl(review_queue_path, rows)
    _append_jsonl(verified_out_path, {
        "id": target["id"],
        "task": target["task"],
        "domain": target.get("domain", "other"),
        "text": target["text"],
        "label": target["verified_label"],
        "annotator_id": annotator_id,
        "verified_at": target["verified_at"],
    })
    return target


def compute_daily_drift(
    low_conf_threshold: float = 0.60,
    alert_low_conf_share: float = 0.35,
    alert_disagreement_share: float = 0.25,
    predictions_path: Path = PREDICTIONS_LOG,
    log_mlflow: bool = False,
) -> dict[str, Any]:
    """Compute share of low-confidence predictions, class mix, and model-vs-LLM disagreement."""
    preds = _read_jsonl(predictions_path)
    total = len(preds)
    if total == 0:
        return {
            "total_predictions": 0,
            "low_conf_share": 0.0,
            "disagreement_share": 0.0,
            "class_mix": {},
            "drift_alert": False,
            "reasons": [],
        }

    low_conf_count = sum(1 for p in preds if float(p.get("confidence", 1.0)) < low_conf_threshold)
    disagreed_count = sum(1 for p in preds if p.get("disagreed"))
    low_conf_share = round(low_conf_count / total, 4)
    disagreement_share = round(disagreed_count / total, 4)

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
        "class_mix": class_mix,
        "drift_alert": drift_alert,
        "reasons": reasons,
    }
