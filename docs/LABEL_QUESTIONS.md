# BrandPulse Real-Gold Labelling Ambiguities & Edge Cases

Documented while independently labelling real Apify-collected Instagram posts (`data/gold/real_posts.csv`) and hooks (`data/gold/real_hooks.csv`) against [docs/LABEL_GUIDE.md](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/docs/LABEL_GUIDE.md) and [brandpulse/ml/hooks.py](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/brandpulse/ml/hooks.py).

## 1. Content Format (`real_posts.csv`) Ambiguities
1. **Missing `media_type` (`UNKNOWN`) and Audio/Visual Context:** Real scraped posts in `processed_posts.json` frequently have `media_type: "UNKNOWN"` and short captions (e.g., `"Comment for link"`, `"#streetwear #ootd"`, or `"skincare tips that are realistic"`). Without viewing the video/image, distinguishing `talking_head_review` vs. `demonstration` vs. `other` from text alone is ambiguous.
2. **Workout/Recipe Lists Without Explicit "Tutorial" Phrasing:** Captions listing sets/reps or ingredients (e.g., `"4 beginner-friendly yoga practices: 1. Puppy Pose..."`) overlap between `tutorial` (step-by-step instruction) and `demonstration` (showing movements).
3. **Product Showcases with Links:** Captions like `"Watch 11 features + price"` or `"ST15 5G Android Smartwatch"` promote a product without describing a video presentation style, forcing heavy reliance on `other`.

## 2. Hook Type (`real_hooks.csv`) Ambiguities
1. **CTA-First Openers (`"Comment 'X' for..."` / `"Follow & comment..."`):** Many real Instagram captions start directly with an engagement CTA rather than a narrative hook. `LABEL_GUIDE.md` does not explicitly specify whether CTA-first openers belong in `other` or `curiosity_teaser`.
2. **Hashtag-Only or Emoji-Only First Lines:** Several scraped posts have no prose sentence in line 1 (e.g., `"#music #party #cafe #dance"` or `"#usa #recipe"`). These were labelled `other`, though they may represent missing hook extraction rather than an intentional hook type.
3. **Hybrid `how_to` + `list_number` or `story` + `challenge_pov`:** Openers such as `"10 NEW YORK CITY FOOD SPOTS..."` (`list_number` vs `bold_claim`) or `"He really thought this was a joke gift 😭🎄 60 days later..."` (`story` vs `curiosity_teaser`) require a tie-breaking precedence rule not yet defined in `LABEL_GUIDE.md`.
4. **Non-English Captions:** Real scraped posts include Korean, Japanese, Hindi/Hinglish, Turkish, Spanish, German, Russian, Arabic, Persian, Vietnamese, and Bengali hooks, whereas `keyword_hook_predict` in `brandpulse/ml/hooks.py` only checks English rules.

## 3. Sentiment (`real_comments.csv`) Data Gap
- `brandpulse/data/comments.json` does not exist in the repository (`raw_posts.json` stores integer comment counts only, not comment text). The `120` pending `sentiment` items in `data/monitoring/review_queue.jsonl` are **post captions**, not user comments, so they were not added to `real_comments.csv`.
