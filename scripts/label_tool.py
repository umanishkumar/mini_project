"""CLI labelling tool for BrandPulse Phase 2 gold sets with 30% dual-annotator overlap & Cohen's kappa."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))
DEFAULT_OUT = ROOT / "data" / "labels" / "gold_labels.jsonl"
REAL_GOLD_FILES = {
    "sentiment": ROOT / "data" / "gold" / "real_comments.csv",
    "category": ROOT / "data" / "gold" / "real_posts.csv",
    "format": ROOT / "data" / "gold" / "real_posts.csv",
    "hook": ROOT / "data" / "gold" / "real_hooks.csv",
}
REAL_COMPETITORS_CSV = ROOT / "data" / "eval" / "competitors_real.csv"
TARGET_GOLD_MIN = 200
TARGET_GOLD_MAX = 300


def _norm_text(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def _training_texts_for_task(task: str) -> set[str]:
    from ml.datasets import build_post_datasets, build_sentiment_dataset
    from ml.hooks import build_hook_datasets

    t = task.strip().lower()
    if t == "sentiment":
        tr, _ = build_sentiment_dataset()
        return {_norm_text(r["text"]) for r in tr}
    if t in ("category", "format"):
        tr, _ = build_post_datasets()
        return {_norm_text(r["text"]) for r in tr}
    if t == "hook":
        tr, _ = build_hook_datasets()
        return {_norm_text(r["text"]) for r in tr}
    return set()


def sample_real_items(
    task: str,
    raw_posts_path: Optional[Path] = None,
    comments_path: Optional[Path] = None,
    max_items: int = 300,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample raw posts/comments stratified by domain (and class if available), excluding training texts."""
    posts_file = raw_posts_path or (ROOT / "brandpulse" / "data" / "raw_posts.json")
    comms_file = comments_path or (ROOT / "brandpulse" / "data" / "comments.json")

    raw_items: list[dict[str, Any]] = []
    if task == "sentiment":
        if comms_file.exists():
            try:
                data = json.loads(comms_file.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    for c in data:
                        txt = c.get("text") or c.get("comment") or ""
                        if txt.strip():
                            raw_items.append({
                                "text": txt.strip(),
                                "domain": c.get("domain") or "other",
                                "stratum": c.get("predicted_label") or c.get("label") or "unknown",
                            })
            except Exception:
                pass
    if posts_file.exists():
        try:
            posts = json.loads(posts_file.read_text(encoding="utf-8"))
            if isinstance(posts, list):
                for p in posts:
                    if task == "sentiment":
                        for c in p.get("comments") or []:
                            txt = c.get("text") if isinstance(c, dict) else str(c)
                            if txt and txt.strip():
                                raw_items.append({
                                    "text": txt.strip(),
                                    "domain": p.get("domain") or "other",
                                    "stratum": "unknown",
                                })
                    else:
                        txt = p.get("caption") or p.get("text") or ""
                        if task == "hook" and txt:
                            txt = txt.splitlines()[0].strip()[:125]
                        if txt.strip():
                            raw_items.append({
                                "text": txt.strip(),
                                "domain": p.get("domain") or "other",
                                "stratum": p.get(task) or p.get("predicted_label") or "unknown",
                            })
        except Exception:
            pass

    train_texts = _training_texts_for_task(task)
    seen: set[str] = set()
    by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for it in raw_items:
        norm = _norm_text(it["text"])
        if not norm or norm in seen or norm in train_texts:
            continue
        seen.add(norm)
        by_bucket[(str(it["domain"]), str(it["stratum"]))].append(it)

    rng = random.Random(seed)
    for bucket in by_bucket.values():
        rng.shuffle(bucket)

    # Round-robin across (domain, stratum) buckets for stratified sampling
    sampled: list[dict[str, Any]] = []
    keys = sorted(by_bucket.keys())
    idx = 0
    while len(sampled) < max_items and keys:
        active = False
        for k in keys:
            if idx < len(by_bucket[k]):
                sampled.append(by_bucket[k][idx])
                active = True
                if len(sampled) >= max_items:
                    break
        if not active:
            break
        idx += 1
    return sampled


def append_real_gold_row(
    out_csv: Path,
    task: str,
    text: str,
    label: str,
    domain: str,
    annotator_id: str,
    require_second_review: bool = False,
) -> dict[str, Any]:
    """Validate and append a single real-gold row to CSV (refuses training overlap and duplicates)."""
    from ml.monitoring import LabelRejected, allowed_labels

    classes = allowed_labels(task)
    if classes is None:
        raise LabelRejected(f"Unknown task '{task}'.")
    clean_label = (label or "").strip().lower()
    if clean_label not in classes:
        raise LabelRejected(f"Invalid label '{label}' for task '{task}'. Allowed: {sorted(classes)}")
    clean_ann = (annotator_id or "").strip()
    if not clean_ann:
        raise LabelRejected("annotator_id must not be blank.")
    norm = _norm_text(text)
    if not norm:
        raise LabelRejected("text must not be empty.")
    if norm in _training_texts_for_task(task):
        raise LabelRejected("Item is already present in training dataset.")

    existing_rows: list[dict[str, str]] = []
    if out_csv.exists():
        with out_csv.open("r", encoding="utf-8", newline="") as f:
            existing_rows = list(csv.DictReader(f))

    matching = [r for r in existing_rows if _norm_text(r.get("text", "")) == norm]
    if matching:
        annotators = {r.get("annotator_id", "").strip() for r in matching}
        if not require_second_review or len(matching) >= 2 or clean_ann in annotators:
            raise LabelRejected("Duplicate item in gold CSV (or same annotator).")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_csv.exists() or out_csv.stat().st_size == 0
    row = {"text": text.strip(), "label": clean_label, "domain": domain or "other", "annotator_id": clean_ann}
    with out_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label", "domain", "annotator_id"])
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return row


def run_real_gold_cli(
    task: str,
    annotator_id: str,
    out_csv: Optional[Path] = None,
    max_items: int = TARGET_GOLD_MAX,
    second_review_rate: float = 0.15,
    seed: int = 42,
) -> None:
    from ml.monitoring import LabelRejected, allowed_labels

    target_csv = out_csv or REAL_GOLD_FILES[task]
    items = sample_real_items(task=task, max_items=max_items, seed=seed)
    if not items:
        print(f"No real posts/comments found to label for task '{task}'. Collect live posts first.")
        return

    existing_rows: list[dict[str, str]] = []
    if target_csv.exists():
        with target_csv.open("r", encoding="utf-8", newline="") as f:
            existing_rows = list(csv.DictReader(f))

    by_text: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in existing_rows:
        by_text[_norm_text(r.get("text", ""))].append(r)

    rng = random.Random(seed)
    single_other = [
        {"text": rows[0]["text"], "domain": rows[0].get("domain", "other"), "second": True}
        for rows in by_text.values()
        if len(rows) == 1 and rows[0].get("annotator_id") != annotator_id
    ]
    rng.shuffle(single_other)
    n_overlap = int(len(items) * second_review_rate)
    unlabelled = [
        {"text": it["text"], "domain": it["domain"], "second": False}
        for it in items
        if _norm_text(it["text"]) not in by_text
    ]
    queue = single_other[:n_overlap] + unlabelled
    classes = sorted(allowed_labels(task) or set())
    print(f"Task={task} | Target={target_csv} | Queued={len(queue)} (target {TARGET_GOLD_MIN}-{TARGET_GOLD_MAX})")
    print(f"Allowed labels: {classes}. Type 'skip' or 'quit'.")

    for idx, it in enumerate(queue, 1):
        tag = " [2nd-review]" if it["second"] else ""
        print(f"\n[{idx}/{len(queue)}]{tag} ({it['domain']}): {it['text']}")
        ans = input(f"Label ({task})> ").strip().lower()
        if ans == "quit":
            break
        if ans == "skip" or not ans:
            continue
        try:
            append_real_gold_row(
                target_csv, task, it["text"], ans, it["domain"], annotator_id, require_second_review=it["second"]
            )
        except LabelRejected as exc:
            print(f"Rejected: {exc}")


def run_competitor_cli(annotator_id: str, out_csv: Optional[Path] = None) -> None:
    target_csv = out_csv or REAL_COMPETITORS_CSV
    comp_file = ROOT / "brandpulse" / "data" / "competitors.json"
    candidates: list[dict[str, Any]] = []
    if comp_file.exists():
        try:
            data = json.loads(comp_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                candidates = data
        except Exception:
            pass
    if not candidates:
        print("No competitor candidates found in brandpulse/data/competitors.json.")
        return

    target_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not target_csv.exists() or target_csv.stat().st_size == 0
    with target_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["brand_id", "brand_name", "domain", "candidate_handle", "caption", "is_relevant", "annotator"]
        )
        if write_header:
            writer.writeheader()
        for idx, c in enumerate(candidates, 1):
            print(f"\n[{idx}/{len(candidates)}] Brand={c.get('brand_name')} | Handle={c.get('handle')} | Caption={str(c.get('caption', ''))[:160]}")
            ans = input("Relevant? (1=yes, 0=no, skip, quit)> ").strip().lower()
            if ans == "quit":
                break
            if ans not in {"0", "1"}:
                continue
            writer.writerow({
                "brand_id": c.get("brand_id", ""),
                "brand_name": c.get("brand_name", ""),
                "domain": c.get("domain", "other"),
                "candidate_handle": c.get("handle", ""),
                "caption": str(c.get("caption", ""))[:300],
                "is_relevant": ans,
                "annotator": annotator_id,
            })


def compute_overlap_kappa(records: list[dict[str, Any]], task: str = "sentiment") -> dict[str, Any]:
    """Compute Cohen's kappa on items labelled by at least two distinct annotators."""
    by_item: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        if r.get("task") != task:
            continue
        by_item.setdefault(str(r["item_id"]), []).append(r)

    ann1: list[str] = []
    ann2: list[str] = []
    for item_id, rows in by_item.items():
        # Pick two distinct annotators if available
        seen: dict[str, str] = {}
        for row in rows:
            aid = str(row["annotator_id"])
            if aid not in seen:
                seen[aid] = str(row["label"])
        if len(seen) >= 2:
            vals = list(seen.values())
            ann1.append(vals[0])
            ann2.append(vals[1])

    total_items = len(by_item)
    overlap_count = len(ann1)
    overlap_pct = round(overlap_count / max(total_items, 1), 4)
    kappa = round(float(cohen_kappa_score(ann1, ann2)), 4) if overlap_count >= 2 else None
    return {
        "task": task,
        "total_items": total_items,
        "dual_annotated_items": overlap_count,
        "overlap_ratio": overlap_pct,
        "cohens_kappa": kappa,
    }


def select_items_for_annotator(
    items: list[dict[str, Any]],
    existing_records: list[dict[str, Any]],
    annotator_id: str,
    overlap_ratio: float = 0.30,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Ensure >=30% of items are routed to a second annotator for inter-annotator agreement."""
    rng = random.Random(seed)
    labelled_by: dict[str, set[str]] = {}
    for r in existing_records:
        labelled_by.setdefault(str(r["item_id"]), set()).add(str(r["annotator_id"]))

    # Items already labelled by 1 other annotator (candidates for 30% overlap)
    single_labelled = [
        it for it in items
        if len(labelled_by.get(str(it["item_id"]), set())) == 1
        and annotator_id not in labelled_by.get(str(it["item_id"]), set())
    ]
    unlabelled = [it for it in items if str(it["item_id"]) not in labelled_by]

    target_overlap = max(1, int(len(items) * overlap_ratio)) if single_labelled else 0
    rng.shuffle(single_labelled)
    queue = single_labelled[:target_overlap] + unlabelled
    return queue


def run_cli(input_csv: Path, output_jsonl: Path, annotator_id: str, task: str) -> None:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if output_jsonl.exists():
        for line in output_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing.append(json.loads(line))

    items: list[dict[str, Any]] = []
    with input_csv.open("r", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            raw_text = row.get("hook") or row.get("text") or row.get("caption") or row.get("comment") or ""
            if task == "hook":
                # First line / first sentence, max 125 chars
                first_line = raw_text.splitlines()[0] if raw_text.splitlines() else raw_text
                raw_text = first_line.strip()[:125]
            items.append({
                "item_id": row.get("id") or row.get("post_id") or f"{task}_{idx}",
                "text": raw_text,
                "domain": row.get("domain", "unknown"),
            })

    queue = select_items_for_annotator(items, existing, annotator_id=annotator_id)
    print(f"Loaded {len(items)} items; {len(queue)} queued for annotator '{annotator_id}' (task={task}).")
    print("Type label name, 'skip', or 'quit'. See docs/LABEL_GUIDE.md for definitions.")

    with output_jsonl.open("a", encoding="utf-8") as out:
        for it in queue:
            print(f"\n[{it['item_id']}] ({it['domain']}): {it['text']}")
            ans = input(f"Label ({task})> ").strip().lower()
            if ans == "quit":
                break
            if ans == "skip" or not ans:
                continue
            rec = {
                "item_id": it["item_id"],
                "task": task,
                "label": ans,
                "annotator_id": annotator_id,
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            existing.append(rec)

    stats = compute_overlap_kappa(existing, task=task)
    print("\nAgreement summary:", json.dumps(stats, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description="BrandPulse Gold Set Labelling CLI")
    parser.add_argument("--mode", default="legacy", choices=["legacy", "real_gold", "competitor"])
    parser.add_argument("--input", type=Path, help="Input CSV with id, text/caption/comment, domain")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT, help="Output file")
    parser.add_argument("--annotator", type=str, default="annotator_1", help="Annotator ID")
    parser.add_argument("--task", type=str, default="sentiment", choices=["sentiment", "category", "format", "hook"])
    parser.add_argument("--max-items", type=int, default=TARGET_GOLD_MAX)
    parser.add_argument("--stats-only", action="store_true", help="Only print Cohen's kappa stats")
    args = parser.parse_args()

    if args.mode == "real_gold":
        out = args.output if args.output != DEFAULT_OUT else None
        run_real_gold_cli(task=args.task, annotator_id=args.annotator, out_csv=out, max_items=args.max_items)
        return 0
    if args.mode == "competitor":
        out = args.output if args.output != DEFAULT_OUT else None
        run_competitor_cli(annotator_id=args.annotator, out_csv=out)
        return 0

    if args.stats_only:
        records = [
            json.loads(line)
            for line in args.output.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ] if args.output.exists() else []
        print(json.dumps(compute_overlap_kappa(records, task=args.task), indent=2))
        return 0

    if not args.input or not args.input.exists():
        print("Provide --input <csv_path> or --stats-only (or --mode real_gold|competitor).")
        return 1

    run_cli(args.input, args.output, args.annotator, args.task)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
