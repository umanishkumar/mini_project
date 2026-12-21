"""Hook-type classifier (8 classes) and within-account normalized hook performance analysis."""

from __future__ import annotations

import logging
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from .datasets import DOMAINS
from .mlflow_utils import log_mlflow_run

logger = logging.getLogger("brandpulse.ml.hooks")

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
HOOK_MODEL_PATH = ARTIFACTS_DIR / "hook_v1.0.0.joblib"
HOOK_MODEL_VERSION = "1.0.0"

HOOK_CLASSES: tuple[str, ...] = (
    "question",
    "bold_claim",
    "story",
    "how_to",
    "list_number",
    "curiosity_teaser",
    "challenge_pov",
    "other",
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def extract_hook(caption: str, max_len: int = 125) -> str:
    """Extract first line / first sentence of a caption, capped at max_len chars."""
    text = (caption or "").strip()
    if not text:
        return ""
    first_line = text.splitlines()[0].strip()
    parts = _SENTENCE_SPLIT_RE.split(first_line, maxsplit=1)
    hook = parts[0].strip() if parts else first_line
    return hook[:max_len].strip()


def keyword_hook_predict(hooks: list[str]) -> list[str]:
    """Deterministic keyword baseline for hook types."""
    preds: list[str] = []
    for h in hooks:
        low = (h or "").lower().strip()
        if "?" in low or low.startswith(("why ", "what ", "which ", "are you", "have you", "do you", "is this")):
            preds.append("question")
        elif low.startswith(("pov", "24-hour", "challenge")) or "pov:" in low or "challenged myself" in low:
            preds.append("challenge_pov")
        elif re.match(r"^\d+\s", low) or any(k in low for k in ("top 3", "top 5", "3 mistakes", "5 ", "7 ", "4 ")):
            preds.append("list_number")
        elif low.startswith(("how to", "step-by-step", "learn how")):
            preds.append("how_to")
        elif any(k in low for k in ("wait until", "nobody talks", "hidden", "did not expect", "secret", "one setting")):
            preds.append("curiosity_teaser")
        elif any(k in low for k in ("stop ", "never ", "only ", "ninety percent", "beats ", "myth")):
            preds.append("bold_claim")
        elif any(k in low for k in ("years ago", "last week", "when i ", "i tested", "we packed", "my journey")):
            preds.append("story")
        else:
            preds.append("other")
    return preds


def _domain_items(domain: str) -> list[str]:
    mapping = {
        "tech_gadgets": ["wireless earbuds", "mechanical keyboard", "smartwatch", "budget phone", "power bank"],
        "beauty_skincare": ["vitamin C serum", "mineral sunscreen", "lip tint", "barrier cream", "hair oil"],
        "fashion_apparel": ["linen shirt", "cotton kurta", "oversized blazer", "denim jacket", "canvas tote"],
        "food_beverage": ["cold brew", "matcha latte", "protein bar", "chili crunch", "roasted makhana"],
        "fitness_wellness": ["yoga mat", "resistance band", "electrolyte mix", "massage gun", "running shoes"],
    }
    return mapping.get(domain, ["daily essential"])


def build_hook_datasets(
    n_train: int = 1200,
    n_gold: int = 300,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build disjoint train and gold hook datasets (never sharing templates)."""
    rng = random.Random(seed)

    train_templates = {
        "question": [
            "Are you still using the wrong {item} every morning?",
            "Which {item} actually lasts through a busy workday?",
            "Why do most people pick the wrong {item}?",
        ],
        "bold_claim": [
            "Stop wasting money on overpriced {item} right now.",
            "This affordable {item} outperforms every luxury alternative.",
            "Ninety percent of buyers overlook this {item} detail.",
        ],
        "story": [
            "Two years ago we launched our first {item} from a tiny studio.",
            "Last week a customer told us how this {item} helped her.",
            "When I first tried making {item}, everything went wrong.",
        ],
        "how_to": [
            "How to get the best results from your {item} in minutes.",
            "Step-by-step guide to maintaining your {item} properly.",
            "Learn how to pair {item} with your daily routine.",
        ],
        "list_number": [
            "3 common mistakes ruining your {item} experience.",
            "5 reasons our community swears by this {item}.",
            "4 quick upgrades to level up your {item} setup.",
        ],
        "curiosity_teaser": [
            "Wait until you see what happens when we test this {item}.",
            "Nobody talks about the hidden catch with cheap {item}.",
            "I tried this {item} for a week and did not expect this.",
        ],
        "challenge_pov": [
            "POV: You finally find a {item} that actually works.",
            "24-hour challenge: testing this {item} nonstop.",
            "POV: Your friend borrows your {item} and loves it.",
        ],
        "other": [
            "Weekend restock for our {item} is now live.",
            "Happy Friday from the team behind {item}.",
            "New {item} colorways arriving in store tomorrow.",
        ],
    }

    gold_templates = {
        "question": [
            "Have you ever wondered why your {item} wears out fast?",
            "What is the single biggest upgrade for a daily {item}?",
            "Do you check the label before buying {item}?",
        ],
        "bold_claim": [
            "Never settle for a mediocre {item} ever again.",
            "This single {item} replaces half the clutter in your bag.",
            "Most {item} advice online is completely backwards.",
        ],
        "story": [
            "I tested this {item} across a rainy Mumbai commute.",
            "Here is what happened after switching my {item} for a month.",
            "Behind the scenes: crafting our newest {item} batch.",
        ],
        "how_to": [
            "How to clean and store your {item} so it lasts longer.",
            "Beginner walkthrough: choosing the right {item} size.",
            "How to fix the most annoying {item} issue at home.",
        ],
        "list_number": [
            "7 signs it is time to upgrade your old {item}.",
            "Top 3 features to check before ordering {item}.",
            "6 creative ways to use your {item} every day.",
        ],
        "curiosity_teaser": [
            "The one secret detail inside this {item} surprised everyone.",
            "Watch closely at the 5-second mark with this {item}.",
            "There is a reason this {item} keeps selling out.",
        ],
        "challenge_pov": [
            "I challenged myself to use only this {item} all week.",
            "POV: Opening your {item} parcel after waiting all month.",
            "Can this {item} survive our extreme durability dare?",
        ],
        "other": [
            "Thank you for 50k followers supporting our {item} studio.",
            "Store timings update for our {item} pop-up event.",
            "Good morning everyone, fresh {item} batch just landed.",
        ],
    }

    def _build(count: int, is_gold: bool) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        tmap = gold_templates if is_gold else train_templates
        for idx in range(count):
            domain = DOMAINS[idx % len(DOMAINS)]
            item = rng.choice(_domain_items(domain))
            label = HOOK_CLASSES[idx % len(HOOK_CLASSES)]
            txt = rng.choice(tmap[label]).format(item=item)[:125]
            rows.append({"text": txt, "label": label, "domain": domain})
        rng.shuffle(rows)
        return rows

    return _build(n_train, is_gold=False), _build(n_gold, is_gold=True)


def _build_hook_pipeline(seed: int = 42) -> Pipeline:
    return Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=8000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=8000, sublinear_tf=True)),
        ])),
        ("clf", LogisticRegression(max_iter=1500, C=2.0, random_state=seed)),
    ])


def train_hook_classifier(seed: int = 42, log_mlflow: bool = True) -> dict[str, Any]:
    """Train hook-type classifier, evaluate vs baselines, log to MLflow, save artifact."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    train_rows, gold_rows = build_hook_datasets(n_train=1200, n_gold=300, seed=seed)

    train_x = [r["text"] for r in train_rows]
    train_y = [r["label"] for r in train_rows]
    gold_x = [r["text"] for r in gold_rows]
    gold_y = [r["label"] for r in gold_rows]

    pipe = _build_hook_pipeline(seed=seed)
    pipe.fit(train_x, train_y)

    preds = list(pipe.predict(gold_x))
    acc = round(float(accuracy_score(gold_y, preds)), 4)
    macro_f1 = round(float(f1_score(gold_y, preds, average="macro", zero_division=0)), 4)

    majority_lbl = Counter(train_y).most_common(1)[0][0]
    maj_f1 = round(float(f1_score(gold_y, [majority_lbl] * len(gold_y), average="macro", zero_division=0)), 4)
    kw_preds = keyword_hook_predict(gold_x)
    kw_f1 = round(float(f1_score(gold_y, kw_preds, average="macro", zero_division=0)), 4)

    report = classification_report(gold_y, preds, labels=list(HOOK_CLASSES), output_dict=True, zero_division=0)
    per_class = {
        cls: {
            "precision": round(float(report[cls]["precision"]), 4),
            "recall": round(float(report[cls]["recall"]), 4),
            "f1": round(float(report[cls]["f1-score"]), 4),
            "support": int(report[cls]["support"]),
        }
        for cls in HOOK_CLASSES
        if cls in report
    }
    cm = confusion_matrix(gold_y, preds, labels=list(HOOK_CLASSES)).tolist()

    metadata = {
        "model_name": "hook_type",
        "version": HOOK_MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "train_size": len(train_x),
        "gold_size": len(gold_x),
        "classes": list(HOOK_CLASSES),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "majority_baseline_macro_f1": maj_f1,
        "keyword_baseline_macro_f1": kw_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
        "data_type": "template_disjoint",
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump({"pipeline": pipe, "metadata": metadata}, HOOK_MODEL_PATH)

    if log_mlflow:
        log_mlflow_run(
            run_name="phase4_hook_classifier_train",
            params={"version": HOOK_MODEL_VERSION, "classes": len(HOOK_CLASSES)},
            metrics={"hook_macro_f1": macro_f1, "hook_accuracy": acc, "hook_kw_f1": kw_f1},
            artifacts=[str(HOOK_MODEL_PATH)],
        )

    return metadata


def analyze_hook_performance(
    posts: list[dict[str, Any]],
    predict_fn,
    domain: Optional[str] = None,
    min_n: int = 30,
) -> dict[str, Any]:
    """Compute within-account percentile-normalized engagement per hook type (association only)."""
    # Group posts by account so large accounts do not dominate
    by_account: dict[str, list[dict[str, Any]]] = {}
    for p in posts:
        if domain and p.get("domain") and p.get("domain") != domain:
            continue
        acct = str(p.get("username") or p.get("ownerUsername") or "unknown").lower()
        by_account.setdefault(acct, []).append(p)

    # Compute within-account engagement percentile in [0, 1]
    hook_scores: dict[str, list[float]] = {cls: [] for cls in HOOK_CLASSES}
    for acct_posts in by_account.values():
        engs = [
            float(p.get("engagement") or (int(p.get("likes") or 0) + 2 * int(p.get("comments") or 0)))
            for p in acct_posts
        ]
        n_acct = len(engs)
        sorted_engs = sorted(engs)
        for p, eng in zip(acct_posts, engs):
            if n_acct <= 1:
                pct = 0.5
            else:
                rank = sorted_engs.index(eng)
                pct = rank / (n_acct - 1)
            hook_txt = extract_hook(p.get("caption") or p.get("clean_text") or "")
            if not hook_txt:
                continue
            pred = predict_fn(hook_txt, domain=domain)
            lbl = pred.get("label", "other")
            if lbl not in hook_scores:
                lbl = "other"
            hook_scores[lbl].append(pct)

    breakdown: list[dict[str, Any]] = []
    for cls in HOOK_CLASSES:
        vals = hook_scores[cls]
        n = len(vals)
        if n >= min_n:
            breakdown.append({
                "hook_type": cls,
                "n": n,
                "status": "sufficient",
                "mean_within_account_percentile": round(float(np.mean(vals)), 4),
            })
        else:
            breakdown.append({
                "hook_type": cls,
                "n": n,
                "status": "insufficient data",
                "mean_within_account_percentile": None,
            })

    sufficient = [b for b in breakdown if b["status"] == "sufficient"]
    sufficient.sort(key=lambda x: x["mean_within_account_percentile"] or 0.0, reverse=True)
    top_hooks = [b["hook_type"] for b in sufficient[:3]]

    return {
        "domain": domain or "all",
        "min_sample_per_hook": min_n,
        "top_hook_types": top_hooks,
        "breakdown": breakdown,
        "note": "Observed within-account normalized engagement association; correlation does not imply causation.",
    }
