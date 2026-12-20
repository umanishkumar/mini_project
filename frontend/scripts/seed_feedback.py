"""Seed 20 simulated feedback events marked seeded=true to demonstrate the weight learning loop."""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))

from ml.weights import FEEDBACK_FILE, compute_weights, record_feedback


def seed_feedback(brand_name: str = "Nykaa", count: int = 20, seed: int = 42) -> dict:
    """Simulate 20 approve/reject events where high fit + whitespace are more likely approved."""
    rng = random.Random(seed)
    for i in range(count):
        momentum = round(rng.uniform(0.15, 0.95), 3)
        fit = round(rng.uniform(0.15, 0.95), 3)
        whitespace = round(rng.uniform(0.15, 0.95), 3)
        # Simulate brand preference favoring fit and whitespace over raw momentum
        score = 0.2 * momentum + 0.45 * fit + 0.35 * whitespace
        action = "approve" if score >= 0.52 else "reject"
        record_feedback(
            idea_id=f"seed-idea-{i + 1}",
            topic_id=f"topic_{i % 4}",
            action=action,
            brand_name=brand_name,
            momentum=momentum,
            fit=fit,
            whitespace=whitespace,
            seeded=True,
            feedback_file=FEEDBACK_FILE,
        )
    status = compute_weights(brand_name=brand_name, feedback_file=FEEDBACK_FILE, log_mlflow=True)
    return status


if __name__ == "__main__":
    res = seed_feedback()
    print("Seeded 20 feedback events. Current weights status:", res)
