"""Synthetic data ratio experiment (Addendum G2).

For each task, trains with synthetic share = 0%, 25%, 50%, 75% (real rows always
included with weight 1.0; synthetic rows deduplicated and weighted at 0.5),
evaluates ONLY on the real gold set, flags train-vs-real gaps > 0.15, and
writes results to data/labels/synthetic_ratio_results.json.
"""

from __future__ import annotations

import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))
sys.path.insert(0, str(ROOT / "scripts"))

import retrain  # noqa: E402
from ml.classifiers import _build_text_pipeline  # noqa: E402
from ml.monitoring import _normalize_text  # noqa: E402


def _results_path() -> Path:
    env_dir = os.environ.get("BRANDPULSE_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / "labels" / "synthetic_ratio_results.json"
    return ROOT / "data" / "labels" / "synthetic_ratio_results.json"


def deduplicate_synthetic(texts: list[str], labels: list[str]) -> tuple[list[str], list[str], int]:
    """Remove exact/near-identical normalized synthetic rows before training."""
    seen: set[str] = set()
    kept_x: list[str] = []
    kept_y: list[str] = []
    removed = 0
    for x, y in zip(texts, labels):
        norm = _normalize_text(x)
        if not norm or norm in seen:
            removed += 1
            continue
        seen.add(norm)
        kept_x.append(x)
        kept_y.append(y)
    return kept_x, kept_y, removed


def run_synthetic_ratio_experiment(
    tasks: Optional[list[str]] = None,
    synthetic_weight: float = 0.5,
    min_real_gold: int = 100,
    seed: int = 42,
    save: bool = True,
) -> dict[str, Any]:
    task_list = tasks or list(retrain.TASK_CONFIG.keys())
    rng = random.Random(seed)
    results_by_task: dict[str, Any] = {}

    for task in task_list:
        gold_x, gold_y = retrain._load_real_gold(task)
        if len(gold_x) < min_real_gold:
            results_by_task[task] = {
                "skipped": True,
                "real_gold_rows": len(gold_x),
                "reason": f"Not enough real data ({len(gold_x)}/{min_real_gold})",
            }
            continue

        verified_rows = retrain.load_verified_rows(task)
        real_x = [r["text"] for r in verified_rows]
        real_y = [r["label"] for r in verified_rows]
        if not real_x:
            results_by_task[task] = {
                "skipped": True,
                "real_gold_rows": len(gold_x),
                "reason": "No verified real training rows available.",
            }
            continue

        raw_syn_x, raw_syn_y = retrain._build_base_train(task)
        syn_x, syn_y, removed_dupes = deduplicate_synthetic(raw_syn_x, raw_syn_y)

        shares_out: list[dict[str, Any]] = []
        best_share = 0
        best_real_f1 = -1.0

        for share_pct in (0, 25, 50, 75):
            if share_pct == 0 or not syn_x:
                sampled_sx, sampled_sy = [], []
            else:
                target_syn = max(1, int(round(len(real_x) * (share_pct / (100.0 - share_pct)))))
                if target_syn <= len(syn_x):
                    idxs = rng.sample(range(len(syn_x)), target_syn)
                else:
                    idxs = [rng.randrange(len(syn_x)) for _ in range(target_syn)]
                sampled_sx = [syn_x[i] for i in idxs]
                sampled_sy = [syn_y[i] for i in idxs]

            train_x = real_x + sampled_sx
            train_y = real_y + sampled_sy
            weights = np.array([1.0] * len(real_x) + [float(synthetic_weight)] * len(sampled_sx), dtype=float)

            pipe = _build_text_pipeline(seed=seed)
            pipe.fit(train_x, train_y, clf__sample_weight=weights)

            train_preds = list(pipe.predict(train_x))
            gold_preds = list(pipe.predict(gold_x))
            classes = list(retrain.TASK_CONFIG[task]["classes"])
            train_f1 = round(float(f1_score(train_y, train_preds, labels=classes, average="macro", zero_division=0)), 4)
            real_f1 = round(float(f1_score(gold_y, gold_preds, labels=classes, average="macro", zero_division=0)), 4)
            gap = round(train_f1 - real_f1, 4)

            shares_out.append({
                "synthetic_share_pct": share_pct,
                "real_rows": len(real_x),
                "synthetic_rows": len(sampled_sx),
                "train_macro_f1": train_f1,
                "real_gold_macro_f1": real_f1,
                "train_minus_real_gap": gap,
                "overfit_warning": gap > 0.15,
            })

            if real_f1 > best_real_f1:
                best_real_f1 = real_f1
                best_share = share_pct

        results_by_task[task] = {
            "skipped": False,
            "real_gold_rows": len(gold_x),
            "synthetic_deduped_removed": removed_dupes,
            "synthetic_weight": synthetic_weight,
            "best_synthetic_share_pct": best_share,
            "shares": shares_out,
        }

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tasks": results_by_task,
    }
    if save:
        out_path = _results_path()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run_synthetic_ratio_experiment(), indent=2))
