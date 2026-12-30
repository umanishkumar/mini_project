"""Audit report: computes LLM-labeller accuracy vs human, inter-annotator Cohen's kappa,
and ML model accuracy vs human, each with a 95% confidence interval.

HARD RULE: Until human audit labels exist in data/audit/audit_<task>.csv, every metric
is explicitly labelled "agreement with LLM labels (unaudited)" — NEVER as "accuracy".
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Optional

import joblib
from sklearn.metrics import cohen_kappa_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))

from labelling import bootstrap_macro_f1_ci, wilson_interval  # noqa: E402
from labels_config import get_task_classes  # noqa: E402
from ml.classifiers import (  # noqa: E402
    CATEGORY_MODEL_PATH,
    FORMAT_MODEL_PATH,
    HOOK_MODEL_PATH,
    SENTIMENT_MODEL_PATH,
)

MODEL_PATHS = {
    "sentiment": SENTIMENT_MODEL_PATH,
    "category": CATEGORY_MODEL_PATH,
    "format": FORMAT_MODEL_PATH,
    "hook": HOOK_MODEL_PATH,
}


def _audit_dir(explicit: Optional[Path] = None) -> Path:
    if explicit is not None:
        return explicit
    env = os.environ.get("BRANDPULSE_AUDIT_DIR", "").strip()
    return Path(env) if env else (ROOT / "data" / "audit")


def _bootstrap_kappa_ci(
    y1: list[str],
    y2: list[str],
    n_boot: int = 200,
    seed: int = 42,
) -> tuple[float, float, float]:
    if not y1 or len(y1) != len(y2):
        return 0.0, 0.0, 0.0
    if len(set(y1) | set(y2)) < 2:
        k = 1.0 if y1 == y2 else 0.0
        return k, k, k
    point = float(cohen_kappa_score(y1, y2))
    rng = random.Random(seed)
    scores: list[float] = []
    n = len(y1)
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        a = [y1[i] for i in idxs]
        b = [y2[i] for i in idxs]
        if len(set(a) | set(b)) < 2:
            scores.append(1.0 if a == b else 0.0)
        else:
            scores.append(float(cohen_kappa_score(a, b)))
    scores.sort()
    lo = scores[max(0, int(0.025 * len(scores)))]
    hi = scores[min(len(scores) - 1, int(0.975 * len(scores)))]
    return round(point, 4), round(lo, 4), round(hi, 4)


def compute_audit_report(
    task: str,
    audit_path: Optional[Path] = None,
    model_artifact: Optional[Path] = None,
    min_audit_rows: int = 1,
) -> dict[str, Any]:
    t = task.strip().lower()
    path = audit_path or (_audit_dir() / f"audit_{t}.csv")
    classes = get_task_classes(t)

    if not path.exists():
        return {
            "task": t,
            "audited": False,
            "metric_label": "agreement with LLM labels (unaudited)",
            "reason": f"Audit file not found: {path}",
            "n_total": 0,
            "n_human_labelled": 0,
        }

    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    human_rows = [
        r for r in rows
        if (r.get("human_label_1") or "").strip()
    ]
    if len(human_rows) < min_audit_rows:
        return {
            "task": t,
            "audited": False,
            "metric_label": "agreement with LLM labels (unaudited)",
            "reason": f"No human audit labels filled yet ({len(human_rows)}/{len(rows)} rows).",
            "n_total": len(rows),
            "n_human_labelled": len(human_rows),
        }

    # Annotator 1 vs Annotator 2 Cohen's kappa
    paired = [
        (r["human_label_1"].strip().lower(), r["human_label_2"].strip().lower())
        for r in human_rows
        if (r.get("human_label_2") or "").strip()
    ]
    kappa_info = None
    if paired:
        y1 = [a for a, _ in paired]
        y2 = [b for _, b in paired]
        k, klo, khi = _bootstrap_kappa_ci(y1, y2)
        kappa_info = {"kappa": k, "ci_95": [klo, khi], "n_pairs": len(paired)}

    # LLM labeller accuracy vs human_label_1
    llm_pairs = [
        (r["human_label_1"].strip().lower(), (r.get("llm_label") or "").strip().lower())
        for r in human_rows
        if (r.get("llm_label") or "").strip()
    ]
    llm_accuracy = None
    if llm_pairs:
        corr = sum(1 for h, l in llm_pairs if h == l)
        acc, lo, hi = wilson_interval(corr, len(llm_pairs))
        llm_accuracy = {"accuracy": acc, "ci_95": [lo, hi], "n": len(llm_pairs)}

    # ML model accuracy & macro-F1 vs human_label_1
    art = model_artifact or MODEL_PATHS.get(t)
    model_eval = None
    if art and art.exists():
        pipe = joblib.load(art)["pipeline"]
        texts = [str(r.get("text") or "") for r in human_rows]
        y_true = [r["human_label_1"].strip().lower() for r in human_rows]
        y_pred = [str(p).strip().lower() for p in pipe.predict(texts)]
        corr = sum(1 for a, b in zip(y_true, y_pred) if a == b)
        acc, lo, hi = wilson_interval(corr, len(y_true))
        f1, flo, fhi = bootstrap_macro_f1_ci(y_true, y_pred, classes)
        model_eval = {
            "accuracy": acc,
            "accuracy_ci_95": [lo, hi],
            "macro_f1": f1,
            "macro_f1_ci_95": [flo, fhi],
            "n": len(y_true),
        }

    return {
        "task": t,
        "audited": True,
        "metric_label": "accuracy (audited vs human)",
        "n_total": len(rows),
        "n_human_labelled": len(human_rows),
        "inter_annotator_kappa": kappa_info,
        "llm_vs_human": llm_accuracy,
        "model_vs_human": model_eval,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute BrandPulse human audit report with 95% CIs.")
    parser.add_argument("--tasks", nargs="+", default=["category", "format", "hook"])
    args = parser.parse_args()
    reports = {t: compute_audit_report(t) for t in args.tasks}
    print(json.dumps(reports, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
