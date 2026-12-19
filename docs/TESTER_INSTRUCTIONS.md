# BrandPulse Tester Instruction Sheet

Thank you for helping validate BrandPulse with real user feedback and real-data annotations.

## 1. Collecting Real Personalisation Feedback (>= 20 Events per Brand)
1. Sign up or log in with your brand account at `http://localhost:3000`.
2. Complete **Brand Onboarding** (or **Brand Setup**) so your 9-field Brand DNA is saved.
3. Open **Ideas** or **Script Studio** (Creator Studio) and generate at least 10-20 ideas/scripts.
4. For each generated idea or script, click **Approve**, **Save**, or **Reject** (or edit the tone/format and save).
   - Every action sends `POST /api/feedback` or `POST /api/studio/feedback` and logs a real event to `brandpulse/ml/data/feedback.jsonl`.
5. Once at least 10 real users have >= 10 events each (target: >= 20 per brand), run:
   ```bat
   python scripts\evaluate_all.py
   ```
   to compute real-only `Approval@5` and `NDCG@5` in `docs/EVALUATION.md`.

## 2. Labelling Real Gold Sets (300 Posts, 300 Hooks, 300 Comments)
1. Review class definitions and examples in `docs/LABEL_GUIDE.md`.
2. Run the CLI labelling tool with 2 annotators (30% overlap for Cohen's kappa):
   ```bat
   python scripts\label_tool.py --input data\gold\real_posts.csv --task category --annotator ann1
   python scripts\label_tool.py --input data\gold\real_posts.csv --task category --annotator ann2
   python scripts\label_tool.py --input data\gold\real_hooks.csv --task hook --annotator ann1
   python scripts\label_tool.py --stats-only --task hook
   ```
3. Never use `data/gold/real_*.csv` rows in training; `scripts/check_leakage.py` enforces separation.
