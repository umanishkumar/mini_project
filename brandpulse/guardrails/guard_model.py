"""Layer 3: Guard classifier inference with safe fallback when artifact is missing."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Optional

import joblib

logger = logging.getLogger("brandpulse.guardrails.model")

MODEL_PATH = Path(__file__).parent / "artifacts" / "guard_model.joblib"
BLOCK_THRESHOLD = 0.65

_LABEL_TO_CODE_HINT = {
    "off_topic": (
        "OFF_TOPIC",
        "Input appears unrelated to brand marketing or campaign planning.",
        "Describe your brand, product, audience, or marketing campaign.",
    ),
    "gibberish": (
        "GIBBERISH",
        "Input appears to be unreadable or random text.",
        "Enter clear, readable words describing your brand or request.",
    ),
    "abusive": (
        "PROFANITY_OR_ABUSE",
        "Input was flagged for abusive or disrespectful language.",
        "Use respectful, brand-safe language.",
    ),
    "policy_violation": (
        "POLICY_VIOLATION",
        "Input was flagged as potentially violating BrandPulse content policy.",
        "Remove misleading claims, restricted products, or unsafe content.",
    ),
    "prompt_injection": (
        "PROMPT_INJECTION",
        "Input looks like an instruction-override or prompt-injection attempt.",
        "Provide only your brand and campaign details without system instructions.",
    ),
}


class GuardModel:
    """Thread-safe lazy loader for the Layer 3 TF-IDF + LogisticRegression classifier."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = model_path
        self._pipeline = None
        self._warned_missing = False
        self._lock = threading.Lock()

    def _load(self) -> Optional[object]:
        if self._pipeline is not None:
            return self._pipeline
        with self._lock:
            if self._pipeline is not None:
                return self._pipeline
            if not self.model_path.exists():
                if not self._warned_missing:
                    logger.warning(
                        "Guard model artifact not found at %s; falling back to Layers 1-2.",
                        self.model_path,
                    )
                    self._warned_missing = True
                return None
            try:
                self._pipeline = joblib.load(self.model_path)
            except Exception as exc:
                logger.warning("Failed to load guard model (%s); falling back to Layers 1-2.", exc)
                return None
        return self._pipeline

    def predict(self, text: str) -> tuple[str, float]:
        """Return (predicted_label, confidence). Falls back to ('valid_brand_input', 1.0)."""
        pipeline = self._load()
        if pipeline is None or not text.strip():
            return "valid_brand_input", 1.0
        try:
            probs = pipeline.predict_proba([text])[0]
            classes = list(pipeline.classes_)
            best_idx = int(probs.argmax())
            return str(classes[best_idx]), float(probs[best_idx])
        except Exception as exc:
            logger.warning("Guard model prediction failed (%s); allowing via fallback.", exc)
            return "valid_brand_input", 1.0

    def check(self, text: str, field: str = "input") -> tuple[bool, Optional[str], Optional[str], Optional[str], float]:
        """Check text with Layer 3 classifier.

        Returns:
            (passed, code, message, hint, confidence)
        """
        label, confidence = self.predict(text)
        if label != "valid_brand_input" and confidence >= BLOCK_THRESHOLD:
            code, message, hint = _LABEL_TO_CODE_HINT.get(
                label,
                (
                    "POLICY_VIOLATION",
                    "Input flagged by safety classifier.",
                    "Revise your input to describe a legitimate brand campaign.",
                ),
            )
            return False, code, f"{message} (field: {field})", hint, round(confidence, 4)
        return True, None, None, None, round(confidence, 4)


guard_model = GuardModel()
