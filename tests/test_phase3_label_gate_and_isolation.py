"""Tests for Phase 3: label entry gate, second-reviewer agreement, and BRANDPULSE_DATA_DIR isolation."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))
sys.path.insert(0, str(ROOT / "scripts"))


def test_allowed_labels():
    from ml.monitoring import allowed_labels

    assert allowed_labels("sentiment") == {"positive", "negative", "neutral"}
    assert "educational" in allowed_labels("category")
    assert "tutorial" in allowed_labels("format")
    assert "question" in allowed_labels("hook")
    assert allowed_labels("unknown_task") is None


def test_validate_verified_label_rejects_invalid_inputs(tmp_path):
    from ml.monitoring import LabelRejected, validate_verified_label

    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    (gold_dir / "real_posts.csv").write_text(
        "text,label,domain,annotator_id\nGold Sample Text,positive,tech,a1\n",
        encoding="utf-8",
    )
    verified = tmp_path / "verified_new.jsonl"

    with pytest.raises(LabelRejected, match="Unknown task"):
        validate_verified_label("bogus", "hello", "positive", "ann1", verified, gold_dir)

    with pytest.raises(LabelRejected, match="Invalid label"):
        validate_verified_label("sentiment", "hello", "amazing", "ann1", verified, gold_dir)

    with pytest.raises(LabelRejected, match="annotator_id"):
        validate_verified_label("sentiment", "hello", "positive", "   ", verified, gold_dir)

    with pytest.raises(LabelRejected, match="empty"):
        validate_verified_label("sentiment", "   ", "positive", "ann1", verified, gold_dir)

    with pytest.raises(LabelRejected, match="gold"):
        validate_verified_label("sentiment", "  gold   sample text ", "positive", "ann1", verified, gold_dir)

    # Valid label passes
    assert validate_verified_label("sentiment", "Fresh new comment", " Positive ", "ann1", verified, gold_dir) == "positive"

    # Duplicate in verified_new.jsonl is rejected
    verified.write_text(
        json.dumps({"task": "sentiment", "text": "Fresh new comment", "label": "positive"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(LabelRejected, match="Duplicate"):
        validate_verified_label("sentiment", "fresh   new COMMENT", "negative", "ann2", verified, gold_dir)


def test_resolve_review_item_already_verified_and_second_review(tmp_path):
    from ml.monitoring import LabelRejected, label_agreement, log_prediction, resolve_review_item

    preds = tmp_path / "predictions.jsonl"
    queue = tmp_path / "review_queue.jsonl"
    verified = tmp_path / "verified_new.jsonl"
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()

    row = log_prediction(
        task="sentiment",
        text="Really enjoyed this new brew!",
        label="neutral",
        confidence=0.40,
        source="ml",
        model_version="1.0.0",
        predictions_path=preds,
        review_queue_path=queue,
        second_review_rate=1.0,
    )

    # First reviewer -> awaiting_second_review, not yet in verified_new.jsonl
    r1 = resolve_review_item(row["id"], "positive", annotator_id="ann_1", review_queue_path=queue, verified_out_path=verified, gold_dir=gold_dir)
    assert r1["status"] == "awaiting_second_review"
    assert not verified.exists()

    # Same annotator rejected on second review
    with pytest.raises(LabelRejected, match="different annotator_id"):
        resolve_review_item(row["id"], "positive", annotator_id="ann_1", review_queue_path=queue, verified_out_path=verified, gold_dir=gold_dir)

    # Different annotator completes review
    r2 = resolve_review_item(row["id"], "positive", annotator_id="ann_2", review_queue_path=queue, verified_out_path=verified, gold_dir=gold_dir)
    assert r2["status"] == "verified"
    assert verified.exists()
    assert len(verified.read_text(encoding="utf-8").splitlines()) == 1

    # Already verified item rejected
    with pytest.raises(LabelRejected, match="already verified"):
        resolve_review_item(row["id"], "neutral", annotator_id="ann_3", review_queue_path=queue, verified_out_path=verified, gold_dir=gold_dir)

    agr = label_agreement(review_queue_path=queue)
    assert agr["sentiment"]["pairs"] == 1
    assert agr["sentiment"]["kappa"] == 1.0


def test_review_queue_route_returns_422_and_drift_exposes_agreement(tmp_path, monkeypatch):
    import api
    from ml import monitoring

    queue = tmp_path / "review_queue.jsonl"
    preds = tmp_path / "predictions.jsonl"
    verified = tmp_path / "verified_new.jsonl"
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    monkeypatch.setattr(monitoring, "REVIEW_QUEUE_LOG", queue)
    monkeypatch.setattr(monitoring, "PREDICTIONS_LOG", preds)
    monkeypatch.setattr(monitoring, "VERIFIED_NEW_LOG", verified)

    row = monitoring.log_prediction(
        task="sentiment",
        text="Great espresso machine!",
        label="neutral",
        confidence=0.45,
        source="ml",
        model_version="1.0.0",
        predictions_path=preds,
        review_queue_path=queue,
        second_review_rate=0.0,
    )

    client = TestClient(api.app)
    resp = client.post(
        f"/api/models/review-queue/{row['id']}",
        json={"verified_label": "not_a_real_label", "annotator_id": "ann_1"},
    )
    assert resp.status_code == 422

    drift = client.get("/api/models/drift")
    assert drift.status_code == 200
    assert "label_agreement" in drift.json()


def test_load_verified_rows_and_kappa_guard(tmp_path, monkeypatch):
    import retrain
    from ml import monitoring

    v_file = tmp_path / "verified_new.jsonl"
    v_file.write_text(
        "\n".join([
            "{malformed json",
            json.dumps({"task": "sentiment", "text": "good", "label": "positive", "annotator_id": "a1", "verified_at": "2026-12-20T00:00:00Z"}),
            json.dumps({"task": "sentiment", "text": "missing annotator", "label": "positive", "annotator_id": "", "verified_at": "2026-12-20T00:00:00Z"}),
            json.dumps({"task": "sentiment", "text": "missing time", "label": "positive", "annotator_id": "a1", "verified_at": ""}),
            json.dumps({"task": "sentiment", "text": "bad label", "label": "invalid", "annotator_id": "a1", "verified_at": "2026-12-20T00:00:00Z"}),
            json.dumps({"task": "sentiment", "text": "   ", "label": "positive", "annotator_id": "a1", "verified_at": "2026-12-20T00:00:00Z"}),
        ]) + "\n",
        encoding="utf-8",
    )
    rows = retrain.load_verified_rows("sentiment", path=v_file)
    assert len(rows) == 1
    assert rows[0]["text"] == "good"

    # Kappa < 0.7 refuses retrain
    q_file = tmp_path / "review_queue.jsonl"
    q_file.write_text(
        "\n".join([
            json.dumps({"id": "1", "task": "sentiment", "first_label": "positive", "second_label": "negative"}),
            json.dumps({"id": "2", "task": "sentiment", "first_label": "negative", "second_label": "positive"}),
            json.dumps({"id": "3", "task": "sentiment", "first_label": "neutral", "second_label": "positive"}),
        ]) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(retrain, "REVIEW_QUEUE_LOG", q_file)
    monkeypatch.setattr(retrain, "VERIFIED_NEW_LOG", v_file)
    res = retrain.run_retrain(task="sentiment", force=True, log_mlflow=False)
    assert res["status"] == "refused"
    assert "kappa" in res["reason"].lower()


def test_brandpulse_data_dir_env_is_set_for_tests():
    env_dir = os.environ.get("BRANDPULSE_DATA_DIR", "")
    assert env_dir != ""
    assert Path(env_dir).exists()
