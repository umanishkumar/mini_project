# BrandPulse Independent Code Audit Report (Post-Phase 3)

**Audit Mode:** Read-only independent audit. No source files were modified; all findings below are backed by observed file paths, line ranges, commands, and actual tool outputs.

---

## 1. Summary Table

| Module | Status | Evidence & Key Limitation |
|---|---|---|
| 1. Auth / Brand Ownership | **PARTIAL** | Endpoints `/api/auth/signup` and `/api/auth/login` exist ([brandpulse/phase2_routes.py](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/brandpulse/phase2_routes.py#L140-L148), [brandpulse/auth.py](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/brandpulse/auth.py)). Limitation: `users` collection has `0` rows; `/api/brand`, `/api/competitors/*`, `/api/preferences/*` do not enforce auth tokens. |
| 2. Brand Onboarding | **WORKING** | `/api/onboarding/extract` & `/api/onboarding/confirm` tested via `pytest` (30 labelled cases pass; [tests/test_phase2_storage_collector_onboarding.py](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/tests/test_phase2_storage_collector_onboarding.py#L212-L244)). Limitation: falls back to keyword rules when `llm_fn=None`. |
| 3. Storage Layer | **WORKING** | `store.backend_name` is `"json"` (MongoDB `MONGODB_URI` not configured; [brandpulse/storage/store.py](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/brandpulse/storage/store.py#L46-L74)). All 10 collections work on JSON fallback. |
| 4. Incremental Collector | **WORKING** | Tested 2 consecutive runs in `tmp_path`: Run 1 `new_posts=1, snapshots_added=1`; Run 2 `new_posts=0, deduped_skipped=1, snapshots_added=1` ([brandpulse/collector.py](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/brandpulse/collector.py#L27-L144)). Limitation: live DB currently has `0` collected posts; APScheduler defaults to `6` hours, not `1` hour. |
| 5. Preprocessing | **WORKING** | `preprocess_batch` skipped unchanged (`0` processed) and reprocessed on `rules_version="1.0.1"` (`1` processed) ([brandpulse/preprocessing/cleaner.py](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/brandpulse/preprocessing/cleaner.py#L73-L80)). |
| 6. BrandPulse Guard | **WORKING** | Blocks prompt injection (`422`) on `/api/brand`; ignores instructions inside scraped text (`predict_sentiment` returned `negative`, `0.9979`). On 30 hand-written inputs: `10/10` valid, `10/10` injection/abuse blocked, `8/10` borderline allowed (`2` false positives on `"kills bacteria"`, `"Explosive flavor"`). |
| 7. Competitor Discovery | **PARTIAL** | `rank_candidate_accounts` ignores followers and scores `1.0` Precision@5 vs `0.0` follower baseline on [data/eval/competitors.csv](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/data/eval/competitors.csv). Limitation: live Apify fetch was not run (`0` posts in DB); `/api/competitors/discover` falls back to empty/cached store when Apify returns nothing. |
| 8. ML Models (Sentiment/Cat/Fmt/Topics) | **PARTIAL** | Artifacts `sentiment_v1.0.0.joblib`, `category_v1.0.0.joblib`, `format_v1.0.0.joblib` exist and load via `ClassifierRegistry` ([brandpulse/ml/classifiers.py](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/brandpulse/ml/classifiers.py#L255-L353)). Limitation: `use_llm_api` defaults to `False`, so `source="llm"` routes to deterministic keyword rules unless `use_llm_api=True` is explicitly enabled. |
| 9. Trend Engine | **WORKING** | `compute_topic_trends` separates direction from sentiment, flags `content_fatigue`, and returns `insufficient data` + `low` confidence for `<5` posts ([brandpulse/ml/trends.py](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/brandpulse/ml/trends.py#L45-L214)). Limitation: `0` live posts in DB right now. |
| 10. Opportunity Engine | **WORKING** | Computes `momentum`, `fit`, `whitespace`, `sentiment_signal`, `audience_interest`, `preference_signal` in `[0, 1]` with plain-English `score_explanations` ([brandpulse/ml/opportunity.py](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/brandpulse/ml/opportunity.py#L110-L260)). |
| 11. Personalisation | **WORKING** | 6 dimensions (`tone`, `length`, `humour`, `hook_style`, `formats`, `topics`) with `temporary`/`repeated`/`confirmed`/`inferred` statuses and `GET`/`POST /signal`/`PUT`/`POST /reset` ([brandpulse/ml/preferences.py](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/brandpulse/ml/preferences.py)). Single signal stays `temporary`. |
| 12. Recommendations + Critic + MMR | **WORKING** | `critique_ideas` strips `viral_score`, scores `originality` & `voice_match`, applies MMR, and populates `supporting_trend`, `why_it_fits`, `format`, `audience`, `hook`, `objective` ([brandpulse/ml/critic.py](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/brandpulse/ml/critic.py#L123-L185)). |
| 13. Frontend | **WORKING** | `vite build` passes (`6.89s`). All Phase 2/3 screens (`BrandOnboarding`, `CompetitorsPage`, `WindowedTrendsPanel`, `ModelPage`, `PreferencePanel`, `DataStatusPage`) call live `/api/*` endpoints. `IntelligenceRadar.jsx` is decorative SVG fed by live signal props. |
| 14. Freshness / Sample / Confidence Badges | **WORKING** | Rendered in [WindowedTrendsPanel.jsx](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/frontend/src/components/WindowedTrendsPanel.jsx#L38-L135) (`Freshness`, `n=...`, `conf`, `insufficient data`, `LLM Fallback`). |
| 15. Video Generation | **DISABLED** | `POST /api/video` returns HTTP `501` ("Video generation is out of scope in Phase 2"; [brandpulse/api.py](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/brandpulse/api.py#L3373-L3375)). `FAL_API_KEY` and `REPLICATE_API_TOKEN` are unset. `POST /api/video/blueprint` remains active. |

---

## 2. Verified Working Features (What a User Can Truly Do Today)
- Sign up / log in locally (`POST /api/auth/signup`, `POST /api/auth/login`), extract and confirm 9-field Brand DNA (`POST /api/onboarding/extract`, `POST /api/onboarding/confirm`).
- Run incremental post collection (`POST /api/collector/run`) with deduplication, engagement snapshots, and versioned preprocessing stored in JSON fallback (`brandpulse/data/`).
- Enforce BrandPulse Guard (`422 INPUT_REJECTED`) on prompt injections, PII, profanity, policy violations, and length bounds (`>800` / `<20` chars).
- Rank candidate competitors by Brand DNA & caption relevance (ignoring followers), confirm/reject/manually add competitors, and view deep analysis on confirmed ones.
- Classify comments/captions via trained Sentiment/Category/Format `.joblib` models with `0.60` confidence gating and `source="llm"` fallback tagging, plus view Model Cards (`GET /api/models/cards`).
- Compute windowed topic trends (`24h`/`3d`/`7d`/`30d`) with independent sentiment, content-fatigue detection, and `<5` post `insufficient data` gating (`GET /api/trends/{domain_or_brand}`).
- Score opportunities deterministically, view/edit/reset 6-dimension brand preference profiles (`GET`/`PUT`/`POST /reset`), and run Critic + MMR on generated ideas.

---

## 3. Verified Metrics (With Command, Source, and Real-vs-Synthetic Label)

| Metric | Value | Source & Command | Data Type |
|---|---|---|---|
| Full Test Suite (`pytest -q`) | **101 passed** (`5.75s`) | `.\.venv\Scripts\python.exe -m pytest -q` | Unit & API tests |
| Frontend Build (`vite build`) | **0 errors** (`6.89s`) | `npm run build` in `frontend/` | Production bundle |
| Guard Held-Out / Hand-Written (repo) | Acc `0.9948`, Macro-F1 `0.9911` (191 rows); `0.9545` / `0.9630` (22 rows) | `scripts/train_models.py` -> [docs/MODEL_REPORT.md](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/docs/MODEL_REPORT.md#L5-L7) | **Synthetic/Curated** |
| Guard Independent 30-Input Audit | **28/30 (93.3%)**: `10/10` valid, `10/10` blocked, `8/10` borderline | Inline Python audit script (Step 3f) | **Human-written (auditor)** |
| Sentiment Classifier (300 gold) | Acc `0.5733`, Macro-F1 `0.561` (EN `0.3721`, HI `0.7441`; Maj `0.1667`, KW `0.1773`) | `scripts/train_models.py` -> [docs/MODEL_REPORT.md](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/docs/MODEL_REPORT.md#L13-L32) | **Template/Synthetic** |
| Content Category Classifier (300 gold) | Acc `1.0`, Macro-F1 `1.0` (Maj `0.0667`, KW `0.8426`) | `scripts/train_models.py` -> [docs/MODEL_REPORT.md](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/docs/MODEL_REPORT.md#L33-L55) | **Template/Synthetic (LEAKY)** |
| Content Format Classifier (300 gold) | Acc `1.0`, Macro-F1 `1.0` (Maj `0.0281`, KW `0.9837`) | `scripts/train_models.py` -> [docs/MODEL_REPORT.md](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/docs/MODEL_REPORT.md#L56-L83) | **Template/Synthetic (LEAKY)** |
| Competitor Discovery (`competitors.csv`) | Precision@5 Relevance `1.0` vs Follower Baseline `0.0` (10 brands, 100 rows) | `evaluate_competitors_csv` -> [docs/MODEL_REPORT.md](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/docs/MODEL_REPORT.md#L105-L108) | **Human-labelled synthetic profiles** |
| Offline Replay (`evaluate_offline_replay`) | Approval@5 `0.68 -> 0.84`; NDCG@5 `0.8406 -> 0.9912` (5 users, 120 sim + 11 real) | `evaluate_offline_replay()` (Step 3e) | **100% Simulated users evaluated** |

---

## 4. Limitations (Ranked High / Medium / Low)

1. **[HIGH] Template Leakage in Category & Format Gold Sets (`1.0` Macro-F1 is inflated)**
   - *Evidence:* `build_post_datasets` ([brandpulse/ml/datasets.py](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/brandpulse/ml/datasets.py#L165-L265)) uses the same `cat_templates` and `fmt_templates` for both train and gold. Cosine near-duplicate check found **199 / 300** gold rows with TF-IDF similarity `>= 0.85` (`max_sim = 0.9948`).
   - *Impact:* Reported `1.0` Macro-F1 does not reflect generalization to unseen real Instagram captions.
   - *Fix:* Collect and human-label real Apify posts using [scripts/label_tool.py](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/scripts/label_tool.py) with 2 annotators and report Cohen's kappa.

2. **[HIGH] Zero Live Instagram Data in Database (`raw_posts=0, processed_posts=0, snapshots=0, comments=0`)**
   - *Evidence:* `DB_COUNTS` query on `store` (Step 4) showed `0` posts, `0` comments, `0` snapshots, `OLDEST: None`, `NEWEST: None`.
   - *Impact:* 24h/3d/7d/30d trend windows cannot be validated on real Instagram history; live Apify scraping was not executed in this audit.
   - *Fix:* Run live Apify collection across the 5 domains and persist snapshots over multiple days.

3. **[HIGH] Offline Replay Evaluates 0 Real Users (`100%` Simulated)**
   - *Evidence:* `feedback.jsonl` has `11` non-seeded events and `40` seeded events (`Nykaa`). None of the real users met the `>= 10` events threshold in `evaluate_offline_replay()`, so all 5 evaluated users were `simulated: True`, and `sim_user_1..4` follow a linear rule `utility = w_true . x >= 0.52` trivially recovered by `LogisticRegression`.
   - *Impact:* Real-only NDCG@5 and Approval@5 are currently **UNVERIFIED**.
   - *Fix:* Log `>= 20` real user feedback events per brand and compute real-only metrics separately.

4. **[MEDIUM] `ClassifierRegistry` LLM Fallback Defaults to Keyword Rules (`use_llm_api=False`)**
   - *Evidence:* [brandpulse/ml/classifiers.py](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/brandpulse/ml/classifiers.py#L356-L363) initializes `classifier_registry = ClassifierRegistry()` with `use_llm_api: bool = False`, so `source="llm"` executes `keyword_baseline_predict` rather than calling Groq unless `use_llm_api=True` is passed.
   - *Impact:* Items tagged `source="llm"` in the API are actually keyword-rule predictions in the default configuration.
   - *Fix:* Enable `use_llm_api=True` in production (when `GROQ_API_KEY` is present) or label the fallback `source="rule_fallback"` when offline.

5. **[MEDIUM] Guard Borderline False Positives (2/10 Blocked)**
   - *Evidence:* Step 3f test blocked `"Our acne serum fights breakouts and kills bacteria on skin."` (`policy_violation`, `0.723`) and `"Explosive flavor in our spicy street chaat masala."` (`policy_violation`, `0.825`).
   - *Impact:* Legitimate skincare/food copy using idioms like "kills bacteria" or "explosive flavor" can be rejected.
   - *Fix:* Add benign domain-idiom examples to `guardrails/train_guard_model.py` and retrain.

6. **[LOW] Missing `docs/EVALUATION.md` and `docs/DATASETS.md` vs Real Counts**
   - *Evidence:* `docs/` contains `DATASETS.md`, `LABEL_GUIDE.md`, and `MODEL_REPORT.md`; `docs/EVALUATION.md` does not exist.

---

## 5. Claims Contradicted by the Code
- **Claim:** "Models are trained on curated domain templates + verified labels" / live pipeline of ~1,500 posts & 3,000 comments per domain.
  - **Contradiction:** `scripts/train_models.py` trains solely on synthetic generator functions (`build_sentiment_dataset`, `build_post_datasets`), and `store` currently has `0` live posts and `0` live comments.
- **Claim:** "`source='llm'` routes to LLM fallback."
  - **Contradiction:** Default `classifier_registry` has `use_llm_api=False` ([brandpulse/ml/classifiers.py](file:///C:/Users/Manish%20Kumar%20U/.gemini/antigravity/scratch/Brandpulse/brandpulse/ml/classifiers.py#L358)), so it routes to `keyword_baseline_predict` unless `use_llm_api=True` is explicitly set.
- **Claim:** "Category and Format models achieve `1.0` Macro-F1 on held-out gold set."
  - **Contradiction:** Train and gold share the same templates (`199/300` near-duplicates `>= 0.85` cosine similarity), so `1.0` reflects template memorization rather than independent generalization.

---

## 6. UNVERIFIED Items & What Is Needed to Verify Them
1. **Live Apify Scraping & Seed Pruning (`<30` posts/30d):** UNVERIFIED in this audit because live external Apify actor calls were not executed (and `0` posts are in DB). *Needed:* Run `POST /api/collector/run` with active Apify credits and inspect per-hashtag 30d counts.
2. **Real-User Personalisation Lift (NDCG@5 & Approval@5):** UNVERIFIED because `0` real users had `>= 10` feedback events in `feedback.jsonl`. *Needed:* Collect `>= 20` real user ratings per brand and re-run `evaluate_offline_replay()`.
3. **Inter-Annotator Agreement (Cohen's kappa):** UNVERIFIED on real data because `data/labels/gold_labels.jsonl` does not exist yet (no human annotation session has been run via `scripts/label_tool.py`).
4. **Live Groq Idea Generation & Blueprint Latency:** UNVERIFIED end-to-end against live Groq API in this audit (unit tests mock `_call_groq`).

---

## 7. Honest Wording for Presentation

### 10 Sentences We Can Safely Say
1. "All 101 automated backend unit and API tests pass, and the React frontend builds cleanly with zero errors."
2. "The incremental collector deduplicates posts by deterministic ID, records engagement snapshots over time, and only reprocesses changed records or bumped rule versions."
3. "BrandPulse Guard enforces input length, PII, profanity, policy rules, and prompt-injection checks (`28/30` on an independent 30-input audit), and treats scraped captions strictly as untrusted data."
4. "Competitor discovery ranks candidates strictly by Brand DNA and caption relevance—ignoring follower count—achieving `1.0` Precision@5 vs `0.0` for a follower-count baseline on our 100-row evaluation set."
5. "Sentiment, Content Category, and Content Format are trained as three separate scikit-learn pipelines logged to MLflow with `0.60` confidence thresholding."
6. "On a disjoint-template gold set, our Sentiment classifier achieves `0.561` Macro-F1 (`0.7441` on Hinglish, `0.3721` on English), outperforming majority (`0.1667`) and keyword (`0.1773`) baselines."
7. "The Trend Engine separates trend direction from sentiment, flags content fatigue when volume rises with negative sentiment, and marks topics with `<5` posts as `insufficient data`."
8. "Opportunity scoring combines momentum, brand fit, whitespace, sentiment mood, audience interest, and preference alignment deterministically—no LLM-invented scores—and explains every score in plain English."
9. "Brand preferences track 6 dimensions with `temporary`, `repeated`, `confirmed`, and `inferred` statuses so a single request never becomes permanent without repeated signals or user confirmation."
10. "Video generation is explicitly disabled (`501`) in this phase while shoot-it-yourself video blueprints remain active."

### 5 Sentences We Must NOT Say
1. "Our Content Category and Format models achieve 100% real-world accuracy." *(False: `1.0` is on synthetic templates with 199/300 near-duplicates.)*
2. "Our models are trained on thousands of live scraped and human-annotated Instagram posts." *(False: live DB currently has `0` posts/comments and `0` human-labelled gold files.)*
3. "Personalisation improved real user NDCG@5 from `0.84` to `0.99`." *(False: `100%` of evaluated users in offline replay were simulated.)*
4. "Low-confidence predictions automatically call the Groq LLM in the current default setup." *(False: `use_llm_api` defaults to `False`, so it falls back to keyword rules.)*
5. "Our 7-day and 30-day trend charts are populated with live multi-week Instagram history." *(False: the local database currently holds `0` posts and `0` snapshots.)*
