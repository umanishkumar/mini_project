"""Feedback learning loop: stores approve/reject events and learns [momentum, fit, whitespace] weights."""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression

from .mlflow_utils import log_mlflow_run

logger = logging.getLogger("brandpulse.ml.weights")

DATA_DIR = (
    Path(os.environ["BRANDPULSE_DATA_DIR"])
    if os.environ.get("BRANDPULSE_DATA_DIR")
    else Path(__file__).parent / "data"
)
FEEDBACK_FILE = DATA_DIR / "feedback.jsonl"


def _resolve_feedback_file(feedback_file: Optional[Path]) -> Path:
    if feedback_file is not None and feedback_file != FEEDBACK_FILE:
        return feedback_file
    if os.environ.get("BRANDPULSE_DATA_DIR"):
        return Path(os.environ["BRANDPULSE_DATA_DIR"]) / "feedback.jsonl"
    return FEEDBACK_FILE
DEFAULT_WEIGHTS = [0.4, 0.3, 0.3]
WEIGHT_NAMES = ["momentum", "fit", "whitespace"]
_LOCK = threading.Lock()


def record_feedback(
    idea_id: str,
    topic_id: str,
    action: str,
    brand_name: Optional[str] = None,
    brand_id: Optional[str] = None,
    momentum: float = 0.5,
    fit: float = 0.5,
    whitespace: float = 0.5,
    seeded: bool = False,
    feedback_file: Path = FEEDBACK_FILE,
) -> dict[str, Any]:
    """Append a feedback event to brandpulse/ml/data/feedback.jsonl and unified store."""
    b_name = (brand_name or "default").strip()
    b_id = (brand_id or b_name.lower().replace(" ", "_")).strip()
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "idea_id": str(idea_id),
        "topic_id": str(topic_id or "general"),
        "action": action.lower(),
        "approved": 1 if action.lower() == "approve" else 0,
        "brand_id": b_id,
        "brand_name": b_name,
        "momentum": float(np.clip(momentum, 0.0, 1.0)),
        "fit": float(np.clip(fit, 0.0, 1.0)),
        "whitespace": float(np.clip(whitespace, 0.0, 1.0)),
        "seeded": bool(seeded),
    }
    target_file = _resolve_feedback_file(feedback_file)
    target_file.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with target_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
    if target_file == _resolve_feedback_file(FEEDBACK_FILE):
        try:
            from storage.store import store

            store.insert_one("feedback", event)
        except Exception:
            pass
    return event


def load_feedback(
    brand_name: Optional[str] = None,
    brand_id: Optional[str] = None,
    feedback_file: Path = FEEDBACK_FILE,
) -> list[dict[str, Any]]:
    """Load feedback events filtered by brand_id or brand_name (case-insensitive)."""
    target_file = _resolve_feedback_file(feedback_file)
    if not target_file.exists():
        return []
    events: list[dict[str, Any]] = []
    target_name = (brand_name or "").strip().lower()
    target_id = (brand_id or "").strip().lower()
    with _LOCK:
        lines = target_file.read_text(encoding="utf-8").splitlines()
    for line in lines:
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
            if target_id and str(ev.get("brand_id", "")).strip().lower() == target_id:
                events.append(ev)
                continue
            if target_name and str(ev.get("brand_name", "")).strip().lower() == target_name:
                events.append(ev)
                continue
            if not target_id and not target_name:
                events.append(ev)
        except Exception:
            continue
    return events


def compute_weights(
    brand_name: Optional[str] = None,
    brand_id: Optional[str] = None,
    feedback_file: Path = FEEDBACK_FILE,
    log_mlflow: bool = False,
) -> dict[str, Any]:
    """Compute [momentum, fit, whitespace] weights from brand-specific feedback events.

    - < 8 events: defaults [0.4, 0.3, 0.3]
    - 8..19 events: LogisticRegression non-negative normalized weights blended 50/50 with defaults
    - >= 20 events: full learned non-negative normalized weights
    """
    events = load_feedback(brand_name=brand_name, brand_id=brand_id, feedback_file=feedback_file)

    event_count = len(events)
    seeded_count = sum(1 for e in events if e.get("seeded"))
    default_arr = np.array(DEFAULT_WEIGHTS, dtype=float)

    if event_count < 8:
        return {
            "weights": list(DEFAULT_WEIGHTS),
            "weights_map": dict(zip(WEIGHT_NAMES, DEFAULT_WEIGHTS)),
            "default_weights": list(DEFAULT_WEIGHTS),
            "default_weights_map": dict(zip(WEIGHT_NAMES, DEFAULT_WEIGHTS)),
            "event_count": event_count,
            "seeded_count": seeded_count,
            "mode": "default",
        }

    X = np.array(
        [[float(e.get("momentum", 0.5)), float(e.get("fit", 0.5)), float(e.get("whitespace", 0.5))] for e in events],
        dtype=float,
    )
    y = np.array([int(e.get("approved", 0)) for e in events], dtype=int)

    if len(np.unique(y)) < 2:
        return {
            "weights": list(DEFAULT_WEIGHTS),
            "weights_map": dict(zip(WEIGHT_NAMES, DEFAULT_WEIGHTS)),
            "default_weights": list(DEFAULT_WEIGHTS),
            "default_weights_map": dict(zip(WEIGHT_NAMES, DEFAULT_WEIGHTS)),
            "event_count": event_count,
            "seeded_count": seeded_count,
            "mode": "default",
        }

    try:
        clf = LogisticRegression(random_state=42, max_iter=500)
        clf.fit(X, y)
        raw_coef = np.maximum(clf.coef_[0], 0.0)
        if float(raw_coef.sum()) <= 1e-9:
            learned = default_arr.copy()
        else:
            learned = raw_coef / float(raw_coef.sum())

        if event_count < 20:
            final = 0.5 * learned + 0.5 * default_arr
            mode = "blended"
        else:
            final = learned
            mode = "learned"

        final = final / float(final.sum())
        weights_list = [round(float(x), 4) for x in final]
        # Adjust rounding drift so sum is exact 1.0
        diff = round(1.0 - sum(weights_list), 4)
        weights_list[0] = round(weights_list[0] + diff, 4)

        if log_mlflow:
            log_mlflow_run(
                run_name="weights_update",
                params={"mode": mode, "event_count": event_count, "seeded_count": seeded_count},
                metrics={
                    "weight_momentum": weights_list[0],
                    "weight_fit": weights_list[1],
                    "weight_whitespace": weights_list[2],
                },
            )

        return {
            "weights": weights_list,
            "weights_map": dict(zip(WEIGHT_NAMES, weights_list)),
            "default_weights": list(DEFAULT_WEIGHTS),
            "default_weights_map": dict(zip(WEIGHT_NAMES, DEFAULT_WEIGHTS)),
            "event_count": event_count,
            "seeded_count": seeded_count,
            "mode": mode,
        }
    except Exception as exc:
        logger.warning("Weight learning failed (%s); falling back to defaults.", exc)
        return {
            "weights": list(DEFAULT_WEIGHTS),
            "weights_map": dict(zip(WEIGHT_NAMES, DEFAULT_WEIGHTS)),
            "default_weights": list(DEFAULT_WEIGHTS),
            "default_weights_map": dict(zip(WEIGHT_NAMES, DEFAULT_WEIGHTS)),
            "event_count": event_count,
            "seeded_count": seeded_count,
            "mode": "default",
        }
