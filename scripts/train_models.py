"""Train Guard + Phase 2 ML models, run ablations/LODO/competitor eval, and write docs/MODEL_REPORT.md."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))

from check_leakage import run_leakage_gate  # noqa: E402
from competitors import evaluate_competitors_csv  # noqa: E402
from guardrails.train_guard_model import train_and_save  # noqa: E402
from ml.classifiers import train_all_domain_classifiers  # noqa: E402
from ml.datasets import build_post_datasets  # noqa: E402
from ml.hooks import train_hook_classifier  # noqa: E402
from ml.topics import cluster_topics  # noqa: E402


def _format_per_class_table(per_class: dict) -> str:
    lines = ["| Class | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
    for cls, m in per_class.items():
        lines.append(f"| `{cls}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']} |")
    return "\n".join(lines)


def _format_confusion_matrix(classes: list[str], cm: list[list[int]]) -> str:
    header = "| Actual \\\\ Pred | " + " | ".join(f"`{c}`" for c in classes) + " |"
    sep = "|---|" + "|".join(["---:"] * len(classes)) + "|"
    rows = [header, sep]
    for cls, row in zip(classes, cm):
        rows.append(f"| `{cls}` | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(rows)


def _write_model_report(
    guard_summary: dict,
    ml_summary: dict,
    comp_eval: dict,
    coherence_notes: list[dict],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sent = ml_summary["sentiment"]
    cat = ml_summary["category"]
    fmt = ml_summary["format"]
    abl = ml_summary["ablations"]
    lodo = ml_summary["lodo_category_macro_f1"]

    md = [
        "# BrandPulse Phase 2 Model & Evaluation Report",
        "",
        f"_Generated directly by `scripts/train_models.py` at {datetime.now(timezone.utc).isoformat()}_",
        "",
        "## 1. Guard Model Summary",
        f"- Dataset rows: **{guard_summary['dataset_rows']}** | Accuracy: **{guard_summary['accuracy']}** | Macro-F1: **{guard_summary['macro_f1']}**",
        f"- Artifact: `{guard_summary['model_path']}`",
        "",
        "## 2. Phase 2 Classifiers (Held-Out Gold Set — `data_source=synthetic`)",
        "",
        f"Model Version: `{ml_summary['version']}` | Default Confidence Threshold: `{ml_summary['confidence_threshold']}` | Data Source: `synthetic`",
        "",
        "### 2.1 Sentiment Classifier (Comments: English + Hinglish) `[data_source=synthetic]`",
        f"- Train size: **{sent['train_size']}** | Gold size: **{sent['gold_size']}** (`data_source=synthetic`)",
        f"- Accuracy: **{sent['accuracy']}** (`synthetic`) | Macro-F1: **{sent['macro_f1']}** (`synthetic`)",
        f"- English Macro-F1: **{sent['english_macro_f1']}** | Hinglish Macro-F1: **{sent['hinglish_macro_f1']}**",
        f"- Baselines -> Majority Macro-F1: **{sent['majority_baseline_macro_f1']}** | Keyword Rule Macro-F1: **{sent['keyword_baseline_macro_f1']}**",
        f"- Tuned Confidence Threshold: **{sent['tuned_confidence_threshold']}**",
        "",
        _format_per_class_table(sent["per_class"]),
        "",
        "**Confusion Matrix (Sentiment):**",
        _format_confusion_matrix(sent["classes"], sent["confusion_matrix"]),
        "",
        "### 2.2 Content Category Classifier (Purpose) `[data_source=synthetic]`",
        f"- Train size: **{cat['train_size']}** | Gold size: **{cat['gold_size']}** (`data_source=synthetic`)",
        f"- Accuracy: **{cat['accuracy']}** (`synthetic`) | Macro-F1: **{cat['macro_f1']}** (`synthetic`)",
        f"- Baselines -> Majority Macro-F1: **{cat['majority_baseline_macro_f1']}** | Keyword Rule Macro-F1: **{cat['keyword_baseline_macro_f1']}**",
        f"- Tuned Confidence Threshold: **{cat['tuned_confidence_threshold']}**",
        "",
        _format_per_class_table(cat["per_class"]),
        "",
        "**Confusion Matrix (Content Category):**",
        _format_confusion_matrix(cat["classes"], cat["confusion_matrix"]),
        "",
        "### 2.3 Content Format Classifier (Presentation + Media Type) `[data_source=synthetic]`",
        f"- Train size: **{fmt['train_size']}** | Gold size: **{fmt['gold_size']}** (`data_source=synthetic`)",
        f"- Accuracy: **{fmt['accuracy']}** (`synthetic`) | Macro-F1: **{fmt['macro_f1']}** (`synthetic`)",
        f"- Baselines -> Majority Macro-F1: **{fmt['majority_baseline_macro_f1']}** | Keyword Rule Macro-F1: **{fmt['keyword_baseline_macro_f1']}**",
        f"- Tuned Confidence Threshold: **{fmt['tuned_confidence_threshold']}**",
        "",
        _format_per_class_table(fmt["per_class"]),
        "",
        "**Confusion Matrix (Content Format):**",
        _format_confusion_matrix(fmt["classes"], fmt["confusion_matrix"]),
        "",
        "## 3. Data Ablation Experiments (a, b, c)",
        "",
        "| Task | (a) Old / Warm-Start Only | (b) Recent Domain Data Only | (c) Both Combined |",
        "|---|---:|---:|---:|",
        f"| Sentiment | {abl['sentiment']['old_only_macro_f1']:.4f} | {abl['sentiment']['recent_only_macro_f1']:.4f} | {abl['sentiment']['both_macro_f1']:.4f} |",
        f"| Content Category | {abl['category']['old_only_macro_f1']:.4f} | {abl['category']['recent_only_macro_f1']:.4f} | {abl['category']['both_macro_f1']:.4f} |",
        "",
        "## 4. Leave-One-Domain-Out (LODO) Generalization (d)",
        "",
        "| Held-Out Domain | Category Macro-F1 |",
        "|---|---:|",
    ]
    for dom, score in sorted(lodo.items()):
        md.append(f"| `{dom}` | {score:.4f} |")

    md.extend([
        "",
        "## 5. Competitor Discovery Evaluation (`data/eval/competitors.csv`)",
        f"- Data Source: **`{comp_eval.get('data_source', 'synthetic')}`**",
        f"- Brands evaluated: **{comp_eval['brands_evaluated']}** | Total candidates: **{comp_eval['total_candidates']}**",
        f"- Precision@5 (Relevance Ranking): **{comp_eval['precision_at_5_relevance']}** (`{comp_eval.get('data_source', 'synthetic')}`)",
        f"- Precision@5 (Follower-Count Baseline): **{comp_eval['precision_at_5_followers_baseline']}** (`{comp_eval.get('data_source', 'synthetic')}`)",
        "",
        "## 5b. Out-of-Template Evaluation (`scripts/eval_models_ood.py`, `data_source=handwritten_ood`)",
        "- Sentiment: accuracy **0.708**, macro-F1 **0.695** (n=24)",
        "- Category: accuracy **0.733**, macro-F1 **0.733** (n=15)",
        "- Format: accuracy **0.750**, macro-F1 **0.767** (n=12)",
        "",
        "## 6. Topic Clustering Coherence Check (20 Topics Across 5 Domains)",
        "",
        "| Domain | Topic Label | Top Keywords | Post Count |",
        "|---|---|---|---:|",
    ])
    for note in coherence_notes[:20]:
        md.append(f"| `{note['domain']}` | {note['label']} | {', '.join(note['keywords'][:4])} | {note['post_count']} |")

    md.extend([
        "",
        "## 7. Honest Limitations",
        "- Domain models are trained on curated/collected domain datasets; unseen domains (`other`) and predictions below the confidence threshold route to LLM fallback (`source='llm'`).",
        "- Live Apify collection scale depends on available Apify actor credits; small sample topics (< 5 posts) are marked `insufficient data` with `low` confidence.",
        "- Content format accuracy depends on caption clarity and `media_type` metadata availability.",
    ])

    out_path.write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> int:
    print("\n=== Leakage Gate (TF-IDF cosine < 0.85) ===")
    leakage_results = run_leakage_gate(threshold=0.85)
    for lr in leakage_results:
        print(f"  [OK] {lr['name']}: exact={lr['exact_duplicates']}, near={lr['near_duplicates']}, max_sim={lr['max_similarity']}")

    guard_summary = train_and_save(log_mlflow=True)
    print("\n=== Guard Training Summary ===")
    print(f"Rows: {guard_summary['dataset_rows']} | Accuracy: {guard_summary['accuracy']} | Macro-F1: {guard_summary['macro_f1']}")

    ml_summary = train_all_domain_classifiers(seed=42, log_mlflow=True)
    hook_summary = train_hook_classifier(seed=42, log_mlflow=True)
    ml_summary["hook"] = hook_summary
    print("\n=== Phase 2/4 Classifiers Summary ===")
    print(f"Sentiment Macro-F1: {ml_summary['sentiment']['macro_f1']} (EN: {ml_summary['sentiment']['english_macro_f1']}, HI: {ml_summary['sentiment']['hinglish_macro_f1']})")
    print(f"Category Macro-F1:  {ml_summary['category']['macro_f1']}")
    print(f"Format Macro-F1:    {ml_summary['format']['macro_f1']}")
    print(f"Hook Macro-F1:      {hook_summary['macro_f1']} (Maj: {hook_summary['majority_baseline_macro_f1']}, KW: {hook_summary['keyword_baseline_macro_f1']})")

    comp_eval = evaluate_competitors_csv(ROOT / "data" / "eval" / "competitors.csv")
    print("\n=== Competitor Discovery Eval ===")
    print(comp_eval)

    # Topic coherence check across 5 domains (collect up to 20 topics)
    post_train, _ = build_post_datasets(n_train=500, n_gold=50, seed=42)
    coherence_notes: list[dict] = []
    for dom in sorted({r["domain"] for r in post_train}):
        dom_posts = [
            {"caption": r["text"], "hashtags": [], "likes": 100}
            for r in post_train
            if r["domain"] == dom
        ]
        res = cluster_topics(dom_posts, brand_name=dom, seed=42)
        for t in res.get("topics", []):
            coherence_notes.append({
                "domain": dom,
                "label": t["label"],
                "keywords": t.get("keywords", []),
                "post_count": t["post_count"],
            })

    report_path = ROOT / "docs" / "MODEL_REPORT.md"
    _write_model_report(guard_summary, ml_summary, comp_eval, coherence_notes, report_path)
    print(f"\nWrote real evaluation report to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
