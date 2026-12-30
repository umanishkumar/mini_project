"""One-time human audit set builder.

Draws 120 random real rows per task (stratified by domain) from the stored real
post pool (never overlapping llm_consensus training rows or data/gold/*.csv)
and writes data/audit/audit_<task>.csv with blank human_label_1 and human_label_2
columns for two independent annotators.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))
sys.path.insert(0, str(ROOT / "scripts"))

from labelling import get_consensus_path  # noqa: E402
from storage.store import store  # noqa: E402


def _norm(text: str) -> str:
    return " ".join((text or "").lower().split())


def _audit_dir(explicit: Optional[Path] = None) -> Path:
    if explicit is not None:
        return explicit
    env = os.environ.get("BRANDPULSE_AUDIT_DIR", "").strip()
    return Path(env) if env else (ROOT / "data" / "audit")


def _excluded_hashes(task: str, gold_dir: Optional[Path] = None) -> set[str]:
    excl: set[str] = set()
    # Exclude llm_consensus training rows
    c_path = get_consensus_path()
    if c_path.exists():
        for line in c_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                if str(r.get("task") or "").lower() == task.lower():
                    excl.add(_norm(str(r.get("text") or "")))
            except Exception:
                continue
    # Exclude data/gold/*.csv rows
    g_dir = gold_dir or Path(os.environ.get("BRANDPULSE_GOLD_DIR", "").strip() or (ROOT / "data" / "gold"))
    if g_dir.exists():
        for fp in sorted(g_dir.glob("*.csv")):
            with fp.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    for col in ("text", "caption", "hook"):
                        if row.get(col):
                            excl.add(_norm(row[col]))
    return excl


def _stratified_sample(rows: list[dict[str, Any]], target_n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_dom[str(r.get("domain") or "other").lower()].append(r)
    for dom in by_dom:
        rng.shuffle(by_dom[dom])

    selected: list[dict[str, Any]] = []
    dom_keys = sorted(by_dom.keys())
    while len(selected) < target_n and any(by_dom[k] for k in dom_keys):
        for k in dom_keys:
            if by_dom[k] and len(selected) < target_n:
                selected.append(by_dom[k].pop())
    return selected


def build_audit_set(
    task: str,
    target_n: int = 120,
    seed: int = 42,
    posts: Optional[list[dict[str, Any]]] = None,
    audit_dir: Optional[Path] = None,
    gold_dir: Optional[Path] = None,
) -> dict[str, Any]:
    t = task.strip().lower()
    source_rows = posts if posts is not None else store.find("processed_posts", limit=0)
    excluded = _excluded_hashes(t, gold_dir=gold_dir)

    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for p in source_rows:
        if not isinstance(p, dict):
            continue
        if str(p.get("data_origin") or "real").lower() != "real":
            continue
        txt = str(p.get("caption") or p.get("clean_text") or p.get("text") or "").strip()
        if not txt:
            continue
        norm = _norm(txt)
        if norm in excluded or norm in seen:
            continue
        seen.add(norm)
        candidates.append({
            "id": str(p.get("post_id") or p.get("id") or f"aud_{len(candidates)+1}"),
            "domain": str(p.get("domain") or "other").lower(),
            "text": txt[:600],
            "llm_label": str(p.get(t if t != "hook" else "hook_type") or "").strip().lower(),
            "human_label_1": "",
            "human_label_2": "",
        })

    picked = _stratified_sample(candidates, target_n=target_n, seed=seed)
    out_dir = _audit_dir(audit_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"audit_{t}.csv"
    fieldnames = ["id", "domain", "text", "llm_label", "human_label_1", "human_label_2"]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in picked:
            w.writerow(row)
    return {"task": t, "path": str(out_path), "rows_written": len(picked), "target_n": target_n, "candidates_available": len(candidates)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Create one-time stratified human audit CSVs (120 real rows/task).")
    parser.add_argument("--tasks", nargs="+", default=["category", "format", "hook"])
    parser.add_argument("--n", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = [build_audit_set(t, target_n=args.n, seed=args.seed) for t in args.tasks]
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
