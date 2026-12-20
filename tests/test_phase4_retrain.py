"""Phase 4E tests: prediction logging, review queue, drift monitor, and promotion gate."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))
sys.path.insert(0, str(ROOT / "scripts"))

from ml.monitoring import compute_daily_drift, get_review_queue, log_prediction, resolve_review_item  # noqa: E402
from retrain import should_promote  # noqa: E402


def test_promotion_gate_rejects_worse_challenger():
    champ = {
        "macro_f1": 0.70,
        "per_class": {"positive": {"f1": 0.75}, "negative": {"f1": 0.70}, "neutral": {"f1": 0.65}},
    }
    # Case 1: gain < 0.01
    worse_gain = {
        "macro_f1": 0.705,
        "per_class": {"positive": {"f1": 0.75}, "negative": {"f1": 0.71}, "neutral": {"f1": 0.655}},
    }
    ok1, r1 = should_promote(champ, worse_gain)
    assert not ok1
    assert any("Macro-F1" in r for r in r1)

    # Case 2: macro-F1 improves >= 0.01, but one class drops > 0.05
    class_drop = {
        "macro_f1": 0.73,
        "per_class": {"positive": {"f1": 0.85}, "negative": {"f1": 0.76}, "neutral": {"f1": 0.58}},
    }
    ok2, r2 = should_promote(champ, class_drop)
    assert not ok2
    assert any("neutral" in r for r in r2)

    # Case 3: valid improvement
    better = {
        "macro_f1": 0.72,
        "per_class": {"positive": {"f1": 0.76}, "negative": {"f1": 0.72}, "neutral": {"f1": 0.68}},
    }
    ok3, r3 = should_promote(champ, better)
    assert ok3
    assert r3 == []


def test_monitoring_review_queue_and_drift_alert(tmp_path):
    pred_log = tmp_path / "predictions.jsonl"
    q_log = tmp_path / "review_queue.jsonl"
    v_log = tmp_path / "verified_new.jsonl"

    r1 = log_prediction(
        task="sentiment",
        text="Maybe okay product",
        label="neutral",
        confidence=0.45,
        source="rule_fallback",
        model_version="1.0.0",
        predictions_path=pred_log,
        review_queue_path=q_log,
        second_review_rate=0.0,
    )
    log_prediction(
        task="sentiment",
        text="Best gadget ever",
        label="positive",
        confidence=0.40,
        source="llm",
        llm_label="negative",
        model_version="1.0.0",
        predictions_path=pred_log,
        review_queue_path=q_log,
    )

    pending = get_review_queue(status="pending", review_queue_path=q_log)
    assert len(pending) == 2

    resolved = resolve_review_item(
        item_id=r1["id"],
        verified_label="neutral",
        review_queue_path=q_log,
        verified_out_path=v_log,
    )
    assert resolved is not None
    assert len(get_review_queue(status="pending", review_queue_path=q_log)) == 1
    assert v_log.exists()

    drift = compute_daily_drift(predictions_path=pred_log)
    assert drift["total_predictions"] == 2
    assert drift["low_conf_share"] == 1.0
    assert drift["drift_alert"] is True
