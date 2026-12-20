"""Phase 4E: Model-update loop (weekly/triggered retrain + challenger vs champion promotion gate)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))

from ml.classifiers import SENTIMENT_MODEL_PATH, _build_text_pipeline  # noqa: E402
from ml.datasets import SENTIMENT_CLASSES, build_sentiment_dataset  # noqa: E402
from ml.mlflow_utils import log_mlflow_run  # noqa: E402
from ml.monitoring import (  # noqa: E402
    PREDICTIONS_LOG,
    REVIEW_QUEUE_LOG,
    VERIFIED_NEW_LOG,
    _predictions_path,
    _verified_new_path,
    allowed_labels,
    compute_daily_drift,
    label_agreement,
)


def should_promote(
    champion_metrics: dict[str, Any],
    challenger_metrics: dict[str, Any],
    min_macro_gain: float = 0.01,
    max_class_drop: float = 0.05,
) -> tuple[bool, list[str]]:
    """Promote only if macro-F1 improves by >= 0.01 and no class drops by > 0.05."""
    reasons: list[str] = []
    champ_f1 = float(champion_metrics.get("macro_f1", 0.0))
    chall_f1 = float(challenger_metrics.get("macro_f1", 0.0))
    if chall_f1 < champ_f1 + min_macro_gain:
        reasons.append(f"Macro-F1 gain {chall_f1 - champ_f1:+.4f} < required +{min_macro_gain:.2f}.")

    champ_pc = champion_metrics.get("per_class") or {}
    chall_pc = challenger_metrics.get("per_class") or {}
    for cls, cm in champ_pc.items():
        c_old = float(cm.get("f1", 0.0)) if isinstance(cm, dict) else float(cm)
        c_new_raw = chall_pc.get(cls, 0.0)
        c_new = float(c_new_raw.get("f1", 0.0)) if isinstance(c_new_raw, dict) else float(c_new_raw)
        if c_old - c_new > max_class_drop:
            reasons.append(f"Class '{cls}' F1 dropped by {c_old - c_new:.4f} (> {max_class_drop:.2f}).")

    return len(reasons) == 0, reasons


def _eval_pipeline(pipe, texts: list[str], labels: list[str], class_order: tuple[str, ...]) -> dict[str, Any]:
    preds = list(pipe.predict(texts))
    macro = float(f1_score(labels, preds, average="macro", zero_division=0))
    per_cls = {}
    for cls in class_order:
        f1_c = float(f1_score(labels, preds, labels=[cls], average="macro", zero_division=0))
        per_cls[cls] = {"f1": round(f1_c, 4)}
    return {"macro_f1": round(macro, 4), "per_class": per_cls}


def load_verified_rows(task: str, path: Path | None = None) -> list[dict[str, Any]]:
    """Load validated verified rows for a task, skipping malformed or incomplete entries."""
    classes = allowed_labels(task)
    if classes is None:
        return []
    target = path if path is not None else _verified_new_path(VERIFIED_NEW_LOG)
    if not target.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if (r.get("task") or "").strip().lower() != task.strip().lower():
            continue
        lbl = (r.get("label") or "").strip().lower()
        if lbl not in classes:
            continue
        if not str(r.get("annotator_id") or "").strip():
            continue
        if not str(r.get("verified_at") or "").strip():
            continue
        if not str(r.get("text") or "").strip():
            continue
        r = dict(r)
        r["label"] = lbl
        rows.append(r)
    return rows


def run_retrain(
    task: str = "sentiment",
    min_verified: int = 200,
    force: bool = False,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    v_path = VERIFIED_NEW_LOG if VERIFIED_NEW_LOG != Path(__file__).resolve().parent.parent / "data" / "labels" / "verified_new.jsonl" else _verified_new_path(VERIFIED_NEW_LOG)
    verified_rows = load_verified_rows(task, path=v_path)

    agreement = label_agreement(review_queue_path=REVIEW_QUEUE_LOG)
    task_agr = agreement.get(task.strip().lower())
    if task_agr and task_agr.get("pairs", 0) > 0 and float(task_agr.get("kappa", 1.0)) < 0.7:
        return {
            "status": "refused",
            "reason": f"Inter-annotator agreement kappa={task_agr['kappa']} < 0.70 for task '{task}'.",
            "label_agreement": agreement,
        }

    drift = compute_daily_drift(log_mlflow=False)
    triggered = force or (len(verified_rows) >= min_verified) or bool(drift.get("drift_alert"))
    if not triggered:
        return {
            "status": "skipped",
            "reason": f"verified_new={len(verified_rows)} (< {min_verified}) and no drift alert.",
            "drift": drift,
        }

    # Gather high-confidence LLM pseudo-labels (>= 0.8), capped at 20% of verified_new and flagged
    llm_pseudo: list[dict[str, Any]] = []
    p_path = PREDICTIONS_LOG if PREDICTIONS_LOG != Path(__file__).resolve().parent.parent / "data" / "monitoring" / "predictions.jsonl" else _predictions_path(PREDICTIONS_LOG)
    if p_path.exists() and verified_rows:
        cap = max(0, len(verified_rows) // 5)
        for line in p_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            p = json.loads(line)
            if p.get("task") == task and p.get("source") == "llm" and float(p.get("confidence", 0)) >= 0.80:
                llm_pseudo.append({"text": p["text"], "label": p["label"], "llm_pseudo": True})
                if len(llm_pseudo) >= cap:
                    break

    train_base, gold_base = build_sentiment_dataset()
    chall_x = [r["text"] for r in train_base] + [r["text"] for r in verified_rows] + [r["text"] for r in llm_pseudo]
    chall_y = [r["label"] for r in train_base] + [r["label"] for r in verified_rows] + [r["label"] for r in llm_pseudo]

    gold_x = [r["text"] for r in gold_base]
    gold_y = [r["label"] for r in gold_base]

    chall_pipe = _build_text_pipeline(seed=42)
    chall_pipe.fit(chall_x, chall_y)
    chall_eval = _eval_pipeline(chall_pipe, gold_x, gold_y, SENTIMENT_CLASSES)

    champ_bundle = joblib.load(SENTIMENT_MODEL_PATH) if SENTIMENT_MODEL_PATH.exists() else None
    if champ_bundle:
        champ_eval = _eval_pipeline(champ_bundle["pipeline"], gold_x, gold_y, SENTIMENT_CLASSES)
    else:
        champ_eval = {"macro_f1": 0.0, "per_class": {}}

    promote, reasons = should_promote(champ_eval, chall_eval)
    if promote:
        meta = dict((champ_bundle or {}).get("metadata") or {})
        meta.update(chall_eval)
        meta["promoted_from_retrain"] = True
        joblib.dump({"pipeline": chall_pipe, "metadata": meta}, SENTIMENT_MODEL_PATH)

    if log_mlflow:
        log_mlflow_run(
            run_name="phase4_challenger_retrain",
            params={"task": task, "verified_new": len(verified_rows), "llm_pseudo": len(llm_pseudo), "promoted": promote},
            metrics={"champion_macro_f1": champ_eval["macro_f1"], "challenger_macro_f1": chall_eval["macro_f1"]},
        )

    return {
        "status": "promoted" if promote else "kept_champion",
        "promoted": promote,
        "reasons": reasons,
        "champion_eval": champ_eval,
        "challenger_eval": chall_eval,
        "verified_new_used": len(verified_rows),
        "llm_pseudo_used": len(llm_pseudo),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="BrandPulse Challenger Retrain & Promotion Gate")
    parser.add_argument("--task", default="sentiment")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    res = run_retrain(task=args.task, force=args.force)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
