"""Leakage gate: fail if any train row has TF-IDF cosine >= 0.85 with any gold/test row or exact duplicate."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))

from ml.datasets import build_post_datasets, build_sentiment_dataset  # noqa: E402
from ml.hooks import build_hook_datasets  # noqa: E402


class LeakageError(RuntimeError):
    """Raised when train/gold leakage exceeds threshold or exact duplicate is found."""


def _norm(text: str) -> str:
    return " ".join((text or "").lower().split())


def check_split_leakage(
    name: str,
    train_texts: list[str],
    gold_texts: list[str],
    threshold: float = 0.85,
) -> dict[str, Any]:
    if not train_texts or not gold_texts:
        return {"name": name, "exact_duplicates": 0, "near_duplicates": 0, "max_similarity": 0.0, "passed": True}

    train_norm = {_norm(t) for t in train_texts}
    exact_dups = [t for t in gold_texts if _norm(t) in train_norm]

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    mat = vec.fit_transform(train_texts + gold_texts)
    n_tr = len(train_texts)
    sim = cosine_similarity(mat[:n_tr], mat[n_tr:])
    max_per_gold = sim.max(axis=0) if sim.size else np.zeros(len(gold_texts))
    near_dups = int(np.sum(max_per_gold >= threshold))
    max_sim = float(np.max(max_per_gold)) if len(max_per_gold) else 0.0

    passed = (len(exact_dups) == 0) and (near_dups == 0)
    result = {
        "name": name,
        "train_size": len(train_texts),
        "gold_size": len(gold_texts),
        "exact_duplicates": len(exact_dups),
        "near_duplicates": near_dups,
        "max_similarity": round(max_sim, 4),
        "threshold": threshold,
        "passed": passed,
    }
    if not passed:
        raise LeakageError(
            f"Leakage gate FAILED for '{name}': exact_duplicates={len(exact_dups)}, "
            f"near_duplicates(cos>={threshold})={near_dups}, max_sim={max_sim:.4f}"
        )
    return result


def _load_texts_from_csv(path: Path) -> list[str]:
    import csv

    if not path.exists():
        return []
    out: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            txt = (row.get("text") or row.get("caption") or row.get("hook") or "").strip()
            if txt:
                out.append(txt)
    return out


def load_protected_texts(
    task: str,
    gold_dir: Path | None = None,
    audit_dir: Path | None = None,
) -> tuple[list[str], list[str]]:
    """Load gold and audit texts for a task so training never overlaps evaluation."""
    import os

    env_gold = os.environ.get("BRANDPULSE_GOLD_DIR", "").strip()
    g_dir = gold_dir or (Path(env_gold) if env_gold else ROOT / "data" / "gold")
    env_audit = os.environ.get("BRANDPULSE_AUDIT_DIR", "").strip()
    a_dir = audit_dir or (Path(env_audit) if env_audit else ROOT / "data" / "audit")

    t = (task or "").strip().lower()
    gold_files = []
    if g_dir.exists():
        if t == "sentiment":
            gold_files.append(g_dir / "real_comments.csv")
        elif t == "hook":
            gold_files.append(g_dir / "real_hooks.csv")
        else:
            gold_files.append(g_dir / "real_posts.csv")
    gold_texts: list[str] = []
    for fp in gold_files:
        gold_texts.extend(_load_texts_from_csv(fp))

    audit_texts: list[str] = []
    if a_dir.exists():
        audit_texts.extend(_load_texts_from_csv(a_dir / f"audit_{t}.csv"))
    return gold_texts, audit_texts


def check_against_gold_and_audit(
    task: str,
    train_texts: list[str],
    gold_dir: Path | None = None,
    audit_dir: Path | None = None,
    threshold: float = 0.85,
) -> dict[str, Any]:
    """Check training texts against BOTH gold and audit sets; raise LeakageError on overlap."""
    gold_texts, audit_texts = load_protected_texts(task, gold_dir=gold_dir, audit_dir=audit_dir)
    res_gold = check_split_leakage(f"{task}:gold", train_texts, gold_texts, threshold=threshold)
    res_audit = check_split_leakage(f"{task}:audit", train_texts, audit_texts, threshold=threshold)
    return {"task": task, "gold": res_gold, "audit": res_audit, "passed": True}


def run_leakage_gate(threshold: float = 0.85) -> list[dict[str, Any]]:
    sent_tr, sent_gold = build_sentiment_dataset()
    post_tr, post_gold = build_post_datasets()
    hook_tr, hook_gold = build_hook_datasets()

    checks = [
        check_split_leakage(
            "sentiment",
            [r["text"] for r in sent_tr],
            [r["text"] for r in sent_gold],
            threshold=threshold,
        ),
        check_split_leakage(
            "posts_category_format",
            [r["text"] for r in post_tr],
            [r["text"] for r in post_gold],
            threshold=threshold,
        ),
        check_split_leakage(
            "hooks",
            [r["text"] for r in hook_tr],
            [r["text"] for r in hook_gold],
            threshold=threshold,
        ),
    ]
    return checks


def main() -> None:
    try:
        results = run_leakage_gate(threshold=0.85)
        for r in results:
            print(
                f"[LEAKAGE OK] {r['name']}: exact={r['exact_duplicates']}, "
                f"near(>={r['threshold']})={r['near_duplicates']}, max_sim={r['max_similarity']}"
            )
    except LeakageError as exc:
        print(f"[LEAKAGE FAIL] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
