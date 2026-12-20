"""Honest model evaluation script: real gold sets (>= 100 rows) + synthetic + OOD, with ECE."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))

from ml.classifiers import (  # noqa: E402
    CATEGORY_MODEL_PATH,
    FORMAT_MODEL_PATH,
    HOOK_MODEL_PATH,
    SENTIMENT_MODEL_PATH,
    ClassifierRegistry,
)
from ml.datasets import build_post_datasets, build_sentiment_dataset  # noqa: E402
from ml.hooks import build_hook_datasets, extract_hook  # noqa: E402

TASK_MODEL_PATHS = {
    "sentiment": SENTIMENT_MODEL_PATH,
    "category": CATEGORY_MODEL_PATH,
    "format": FORMAT_MODEL_PATH,
    "hook": HOOK_MODEL_PATH,
}

REAL_GOLD_MAP = {
    "sentiment": ROOT / "data" / "gold" / "real_comments.csv",
    "category": ROOT / "data" / "gold" / "real_posts.csv",
    "format": ROOT / "data" / "gold" / "real_posts.csv",
    "hook": ROOT / "data" / "gold" / "real_hooks.csv",
}


def compute_ece(y_true: list[str], y_pred: list[str], confidences: list[float], n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    if not y_true:
        return 0.0
    correct = np.array([1.0 if a == b else 0.0 for a, b in zip(y_true, y_pred)])
    confs = np.clip(np.array(confidences, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        if not np.any(mask):
            continue
        bin_acc = float(np.mean(correct[mask]))
        bin_conf = float(np.mean(confs[mask]))
        ece += (float(np.sum(mask)) / n) * abs(bin_acc - bin_conf)
    return round(float(ece), 4)


def _compute_metrics(y_true: list[str], y_pred: list[str], confs: list[float]) -> dict[str, Any]:
    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "ece": compute_ece(y_true, y_pred, confs),
    }


def _eval_rows(reg: ClassifierRegistry, task: str, rows: list[dict[str, Any]], data_source: str) -> dict[str, Any]:
    y_true: list[str] = []
    full_pred: list[str] = []
    full_confs: list[float] = []
    fallback_count = 0

    raw_pred: list[str] = []
    raw_confs: list[float] = []

    bundle = reg._load(task, TASK_MODEL_PATHS[task])
    pipe = bundle["pipeline"] if bundle else None

    for r in rows:
        text = r.get("text") or r.get("caption") or r.get("hook") or ""
        domain = r.get("domain") or "beauty_skincare"
        media_type = r.get("media_type") or "UNKNOWN"
        label = (r.get("label") or r.get(task) or "").strip().lower()
        if not text or not label:
            continue
        if task == "sentiment":
            res = reg.predict_sentiment(text, domain=domain)
            raw_input = text
        elif task == "category":
            res = reg.predict_category(text, domain=domain)
            raw_input = text
        elif task == "format":
            res = reg.predict_format(text, media_type=media_type, domain=domain)
            raw_input = f"{text} [MEDIA:{media_type}]"
        elif task == "hook":
            res = reg.predict_hook(text, domain=domain)
            raw_input = extract_hook(text)
        else:
            continue

        y_true.append(label)
        full_pred.append(res.get("label") or "")
        full_confs.append(float(res.get("confidence", 0.0)))
        if res.get("source") != "ml":
            fallback_count += 1

        if pipe is not None:
            probs = pipe.predict_proba([raw_input])[0]
            classes = list(pipe.classes_)
            idx = int(np.argmax(probs))
            raw_pred.append(str(classes[idx]))
            raw_confs.append(float(probs[idx]))

    if not y_true:
        return {"status": "EMPTY", "data_source": data_source, "n": 0}

    full_metrics = _compute_metrics(y_true, full_pred, full_confs)
    full_metrics["fallback_rate"] = round(fallback_count / len(y_true), 4)
    raw_metrics = (
        _compute_metrics(y_true, raw_pred, raw_confs)
        if raw_pred and len(raw_pred) == len(y_true)
        else {"n": 0, "accuracy": 0.0, "macro_f1": 0.0, "ece": 0.0}
    )

    return {
        "status": "evaluated",
        "data_source": data_source,
        **full_metrics,
        "raw_model": raw_metrics,
        "full_prediction_path": full_metrics,
    }


def _load_real_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if (r.get("text") or "").strip() and (r.get("label") or "").strip()]


def evaluate_all(min_real_rows: int = 100) -> dict[str, Any]:
    reg = ClassifierRegistry(use_llm_api=False)
    _, sent_gold = build_sentiment_dataset()
    _, post_gold = build_post_datasets()
    _, hook_gold = build_hook_datasets()

    synth_gold = {
        "sentiment": sent_gold,
        "category": [{"text": r["text"], "label": r["category"], "domain": r["domain"]} for r in post_gold],
        "format": [{"text": r["text"], "label": r["format"], "domain": r["domain"], "media_type": r.get("media_type", "UNKNOWN")} for r in post_gold],
        "hook": hook_gold,
    }

    report: dict[str, Any] = {"real": {}, "synthetic": {}, "ood_handwritten": {}}
    for task in ("sentiment", "category", "format", "hook"):
        real_rows = _load_real_csv(REAL_GOLD_MAP[task])
        if len(real_rows) < min_real_rows:
            report["real"][task] = {
                "status": "NOT ENOUGH REAL DATA",
                "data_source": "real",
                "n": len(real_rows),
                "required_rows": min_real_rows,
            }
        else:
            report["real"][task] = _eval_rows(reg, task, real_rows, data_source="real")

        report["synthetic"][task] = _eval_rows(reg, task, synth_gold[task], data_source="synthetic")

    # Include out-of-template hand-written evaluation
    ood_file = ROOT / "ood_results.json"
    if ood_file.exists():
        try:
            report["ood_handwritten"] = json.loads(ood_file.read_text(encoding="utf-8"))
        except Exception:
            pass
    return report


def format_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# BrandPulse Model Evaluation Report",
        "",
        "> Note: Neither synthetic score (raw model or full prediction path) should be quoted as the real-world score. Use Real Gold Evaluation once >= 100 real labelled rows per task are available.",
        "",
        "## Real Gold Evaluation (min 100 rows required)",
        "",
        "| Task | Data Source | Status | N | Raw Model Acc / F1 / ECE | Full Prediction Path Acc / F1 / ECE | Fallback Rate |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for task, m in report["real"].items():
        if m.get("status") != "evaluated":
            lines.append(f"| `{task}` | `{m['data_source']}` | {m['status']} | {m['n']} | - | - | - |")
        else:
            raw = m.get("raw_model", {})
            full = m.get("full_prediction_path", m)
            lines.append(
                f"| `{task}` | `{m['data_source']}` | ok | {m['n']} "
                f"| {raw.get('accuracy', 0.0):.4f} / {raw.get('macro_f1', 0.0):.4f} / {raw.get('ece', 0.0):.4f} "
                f"| {full.get('accuracy', 0.0):.4f} / {full.get('macro_f1', 0.0):.4f} / {full.get('ece', 0.0):.4f} "
                f"| {full.get('fallback_rate', 0.0):.2%} |"
            )

    lines.extend([
        "",
        "## Synthetic Gold Evaluation (`data_source=synthetic` — do not quote as real score)",
        "",
        "| Task | Data Source | N | Raw Model Acc / F1 / ECE | Full Prediction Path Acc / F1 / ECE | Fallback Rate |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for task, m in report["synthetic"].items():
        raw = m.get("raw_model", {})
        full = m.get("full_prediction_path", m)
        lines.append(
            f"| `{task}` | `{m['data_source']}` | {m['n']} "
            f"| {raw.get('accuracy', 0.0):.4f} / {raw.get('macro_f1', 0.0):.4f} / {raw.get('ece', 0.0):.4f} "
            f"| {full.get('accuracy', 0.0):.4f} / {full.get('macro_f1', 0.0):.4f} / {full.get('ece', 0.0):.4f} "
            f"| {full.get('fallback_rate', 0.0):.2%} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Honest BrandPulse Model Evaluator")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args()

    rep = evaluate_all()
    md = format_markdown(rep)
    print(md)
    if args.json_out:
        args.json_out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    if args.md_out:
        args.md_out.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
