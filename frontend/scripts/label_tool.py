"""CLI labelling tool for BrandPulse Phase 2 gold sets with 30% dual-annotator overlap & Cohen's kappa."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "data" / "labels" / "gold_labels.jsonl"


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
    parser.add_argument("--input", type=Path, help="Input CSV with id, text/caption/comment, domain")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT, help="Output JSONL file")
    parser.add_argument("--annotator", type=str, default="annotator_1", help="Annotator ID")
    parser.add_argument("--task", type=str, default="sentiment", choices=["sentiment", "category", "format", "hook"])
    parser.add_argument("--stats-only", action="store_true", help="Only print Cohen's kappa stats")
    args = parser.parse_args()

    if args.stats_only:
        records = [
            json.loads(line)
            for line in args.output.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ] if args.output.exists() else []
        print(json.dumps(compute_overlap_kappa(records, task=args.task), indent=2))
        return 0

    if not args.input or not args.input.exists():
        print("Provide --input <csv_path> or --stats-only.")
        return 1

    run_cli(args.input, args.output, args.annotator, args.task)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
