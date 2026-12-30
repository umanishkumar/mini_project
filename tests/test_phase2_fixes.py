"""Tests for Phase 2 fixes (items 10-14)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pytest
import sklearn
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))
sys.path.insert(0, str(ROOT / "scripts"))


def test_artifacts_sklearn_version_matches_installed():
    artifacts = sorted((ROOT / "brandpulse" / "ml" / "artifacts").glob("*.joblib"))
    assert len(artifacts) >= 4, "Expected at least 4 model artifacts"
    for path in artifacts:
        bundle = joblib.load(path)
        meta = bundle.get("metadata") or {}
        assert meta.get("sklearn_version") == sklearn.__version__, (
            f"{path.name} has sklearn_version={meta.get('sklearn_version')}, "
            f"installed={sklearn.__version__}"
        )


def test_jwt_secret_raises_in_production_without_env(monkeypatch):
    import auth

    monkeypatch.delenv("JWT_SECRET", raising=False)
    monkeypatch.setenv("BRANDPULSE_ENV", "production")
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        auth._jwt_secret()

    monkeypatch.setenv("BRANDPULSE_ENV", "prod")
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        auth._jwt_secret()

    monkeypatch.setenv("JWT_SECRET", "super-secret-value")
    assert auth._jwt_secret() == b"super-secret-value"


def test_signup_password_min_length_8_and_login_4():
    import auth

    with pytest.raises(ValidationError):
        auth.SignupRequest(email_or_username="alice", password="1234567", brand_name="Acme")
    with pytest.raises(ValidationError):
        auth.SignupRequest(email_or_username="alice", password="12345678", brand_name="Acme")
    with pytest.raises(ValidationError):
        auth.SignupRequest(email_or_username="alice", password="abcdefgh", brand_name="Acme")

    req = auth.SignupRequest(email_or_username="alice", password="pass1234", brand_name="Acme")
    assert len(req.password) == 8

    login_req = auth.LoginRequest(email_or_username="alice", password="1234")
    assert len(login_req.password) == 4


def test_cors_origins_has_no_wildcard():
    import api

    assert "*" not in api._CORS_ORIGINS
    assert "http://localhost:5173" in api._CORS_ORIGINS


def test_retrain_caps_llm_pseudo_labels_at_20_percent(tmp_path, monkeypatch):
    import retrain

    verified_file = tmp_path / "verified_new.jsonl"
    preds_file = tmp_path / "predictions.jsonl"
    artifact_file = tmp_path / "sentiment.joblib"

    verified_rows = [
        {
            "task": "sentiment",
            "text": f"love this product {i}",
            "label": "positive",
            "annotator_id": "ann_1",
            "verified_at": "2026-12-20T00:00:00+00:00",
        }
        for i in range(10)
    ]
    verified_file.write_text("\n".join(json.dumps(r) for r in verified_rows) + "\n", encoding="utf-8")

    pred_rows = [
        {"task": "sentiment", "source": "llm", "confidence": 0.95, "text": f"pseudo {i}", "label": "positive"}
        for i in range(10)
    ]
    preds_file.write_text("\n".join(json.dumps(r) for r in pred_rows) + "\n", encoding="utf-8")

    monkeypatch.setattr(retrain, "VERIFIED_NEW_LOG", verified_file)
    monkeypatch.setattr(retrain, "PREDICTIONS_LOG", preds_file)
    monkeypatch.setattr(retrain, "SENTIMENT_MODEL_PATH", artifact_file)

    res = retrain.run_retrain(task="sentiment", min_verified=1, force=True, log_mlflow=False)
    assert res["verified_new_used"] == 10
    assert res["llm_pseudo_used"] == 2  # 20% of 10
