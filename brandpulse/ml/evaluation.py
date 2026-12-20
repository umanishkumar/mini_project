"""Offline replay evaluation for BrandPulse feedback learning: Approval Rate & NDCG@5 before vs after."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression

from .weights import DEFAULT_WEIGHTS, FEEDBACK_FILE


def compute_ndcg_at_k(relevances: list[float], k: int = 5) -> float:
    """Compute Normalized Discounted Cumulative Gain at k."""
    rels = [float(r) for r in relevances[:k]]
    if not rels or sum(rels) <= 0:
        return 0.0
    dcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(rels))
    ideal = sorted(relevances, reverse=True)[:k]
    idcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(ideal))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def _generate_simulated_sessions(n_users: int = 4, items_per_user: int = 20, seed: int = 42) -> list[dict[str, Any]]:
    """Generate deterministic simulated user feedback sessions (explicitly marked simulated=True)."""
    rng = random.Random(seed)
    # Each simulated user has a distinct true preference profile over [momentum, fit, whitespace]
    true_profiles = [
        [0.10, 0.80, 0.10],  # Brand-voice loyalist
        [0.10, 0.15, 0.75],  # Whitespace hunter
        [0.75, 0.15, 0.10],  # Trend chaser
        [0.15, 0.45, 0.40],  # Balanced fit + whitespace
    ]
    events: list[dict[str, Any]] = []
    for u_idx in range(n_users):
        w_true = true_profiles[u_idx % len(true_profiles)]
        for i in range(items_per_user):
            m = round(rng.uniform(0.1, 0.95), 3)
            f = round(rng.uniform(0.1, 0.95), 3)
            ws = round(rng.uniform(0.1, 0.95), 3)
            utility = w_true[0] * m + w_true[1] * f + w_true[2] * ws
            action = "approve" if utility >= 0.52 else "reject"
            events.append({
                "user_id": f"sim_user_{u_idx + 1}",
                "user_type": "simulated",
                "simulated": True,
                "idea_id": f"sim_{u_idx}_{i}",
                "momentum": m,
                "fit": f,
                "whitespace": ws,
                "action": action,
            })
    return events


def evaluate_offline_replay(
    feedback_file: Path = FEEDBACK_FILE,
    k: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Replay logged + simulated feedback to measure Approval Rate and NDCG@5 before vs after learning."""
    logged_events: list[dict[str, Any]] = []
    if feedback_file.exists():
        for line in feedback_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
                ev.setdefault("user_id", ev.get("brand_id") or ev.get("brand_name") or "logged_user")
                ev["simulated"] = bool(ev.get("seeded", False))
                ev["user_type"] = "simulated" if ev["simulated"] else "logged"
                logged_events.append(ev)
            except Exception:
                continue

    sim_events = _generate_simulated_sessions(n_users=4, items_per_user=20, seed=seed)
    all_events = logged_events + sim_events

    by_user: dict[str, list[dict[str, Any]]] = {}
    for ev in all_events:
        by_user.setdefault(str(ev["user_id"]), []).append(ev)

    ndcg_before_list: list[float] = []
    ndcg_after_list: list[float] = []
    app_before_list: list[float] = []
    app_after_list: list[float] = []
    per_user_summary: list[dict[str, Any]] = []

    for uid, evs in by_user.items():
        if len(evs) < 10:
            continue
        split = len(evs) // 2
        train_evs = evs[:split]
        test_evs = evs[split:]

        X_tr = np.array([[float(e.get("momentum", 0.5)), float(e.get("fit", 0.5)), float(e.get("whitespace", 0.5))] for e in train_evs])
        y_tr = np.array([1 if str(e.get("action")).lower() == "approve" else 0 for e in train_evs])
        if len(set(y_tr)) < 2:
            continue

        clf = LogisticRegression(random_state=seed, max_iter=500)
        clf.fit(X_tr, y_tr)
        coefs = np.maximum(0.0, clf.coef_[0])
        w_learned = (coefs / coefs.sum()).tolist() if coefs.sum() > 0 else list(DEFAULT_WEIGHTS)

        def _eval_weights(weights: list[float]) -> tuple[float, float]:
            scored = []
            for e in test_evs:
                feats = [float(e.get("momentum", 0.5)), float(e.get("fit", 0.5)), float(e.get("whitespace", 0.5))]
                s = float(np.dot(weights, feats))
                rel = 1.0 if str(e.get("action")).lower() == "approve" else 0.0
                scored.append((s, rel))
            scored.sort(key=lambda x: x[0], reverse=True)
            rels = [r for _, r in scored]
            top_k = rels[:k]
            app_rate = sum(top_k) / max(len(top_k), 1)
            ndcg = compute_ndcg_at_k(rels, k=k)
            return app_rate, ndcg

        app_b, ndcg_b = _eval_weights(DEFAULT_WEIGHTS)
        app_a, ndcg_a = _eval_weights(w_learned)

        app_before_list.append(app_b)
        app_after_list.append(app_a)
        ndcg_before_list.append(ndcg_b)
        ndcg_after_list.append(ndcg_a)

        per_user_summary.append({
            "user_id": uid,
            "user_type": evs[0]["user_type"],
            "simulated": evs[0]["simulated"],
            "train_events": len(train_evs),
            "test_events": len(test_evs),
            "approval_rate_before": round(app_b, 4),
            "approval_rate_after": round(app_a, 4),
            "ndcg_at_5_before": ndcg_b,
            "ndcg_at_5_after": ndcg_a,
        })

    return {
        "k": k,
        "label": "Simulated (not real users)",
        "is_simulated": True,
        "users_evaluated": len(per_user_summary),
        "logged_events_count": len([e for e in all_events if not e["simulated"]]),
        "simulated_events_count": len([e for e in all_events if e["simulated"]]),
        "simulated_users_marked": True,
        "approval_rate_before": round(float(np.mean(app_before_list)), 4) if app_before_list else 0.0,
        "approval_rate_after": round(float(np.mean(app_after_list)), 4) if app_after_list else 0.0,
        "ndcg_at_5_before": round(float(np.mean(ndcg_before_list)), 4) if ndcg_before_list else 0.0,
        "ndcg_at_5_after": round(float(np.mean(ndcg_after_list)), 4) if ndcg_after_list else 0.0,
        "per_user": per_user_summary,
    }
