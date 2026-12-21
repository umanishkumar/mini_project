# BrandPulse: V1 vs V2

## What Version 1 Was
Version 1 was a full-stack marketing intelligence prototype with:
- FastAPI backend + React/Vite dashboard (`Overview`, `Brand`, `Trends`, `Ideas`, `Script Studio`, `Data Status`, `Competitors`, `Models`).
- Four TF-IDF + LogisticRegression/CalibratedClassifierCV models (`sentiment`, `category`, `format`, `hook`) plus a guardrails classifier, all trained and evaluated on **synthetic/template data**.
- A one-shot Apify collector and Groq LLM idea/script generator without continuous budget pacing, real-gold evaluation data, or an admin-only pipeline monitor.

## What Version 2 Adds
1. **Apify-Only Live Data + Budget Governor (`brandpulse/budget.py`, `brandpulse/live_pipeline.py`)**
   - Enforces a **$4.00 monthly safety cap** (`APIFY_MONTHLY_CAP_USD=4.0`) on the $5.00 Apify Free plan.
   - Queries `GET /v2/users/me/limits` before every run, computes per-domain daily pace from **measured** run cost (`usageTotalUsd / items_returned`), passes `maxItems` & `maxTotalChargeUsd`, and records every run in `apify_budget_ledger.json`.
   - Round-robins across the 5 domains (`tech_gadgets`, `beauty_skincare`, `fashion_apparel`, `food_beverage`, `fitness_wellness`) with 2-minute slots (`LIVE_SLOT_SECONDS=120`), restart-safe state, rotating logs, and `STOP` file / Ctrl+C handling.
   - Keeps missing Apify fields as `None` (never `0`) and tags stored posts with `source="apify"` and `data_origin="real"`.
2. **LLM + Human Labelling Bridge (`brandpulse/labelling.py`)**
   - Rate-limited, cached Groq LLM auto-labeller: keeps `confidence >= 0.80` as pseudo-labels (capped at 20% of verified data) and routes low-confidence items to the review queue.
   - Human verification writes to `verified_new.jsonl` and stratified-samples `data_origin="real"` rows into `data/gold/real_*.csv` until each task reaches 100 rows.
3. **Real-Only Evaluation with 95% Confidence Ranges**
   - Real-gold scores use Wilson 95% CI (accuracy) and bootstrap 95% CI (macro-F1). When `n < 100`, the UI displays `Not enough real data (n/100)`.
   - Synthetic scores are displayed in a separate, clearly labelled block.
   - `scripts/synthetic_ratio_experiment.py` tests 0% / 25% / 50% / 75% synthetic shares against the real gold set and warns on train-vs-real gaps > 0.15.
4. **Honest `data_mode` Labelling**
   - Trend and idea outputs carry `data_mode`: `"live"` (>= 30 real posts), `"limited"` (1–29 real posts), or `"llm_estimated"` (0 real posts).
5. **Admin-Only Pipeline Dashboard (`/admin/pipeline`) & Security Fixes**
   - Rejects public signup for `ADMIN_EMAILS`, adds CLI `seed-admin`, rate-limits `/api/auth/login` & `/api/auth/signup` (5 failures / 15 min per account & IP), trusts `X-Forwarded-For` only when `TRUSTED_PROXY=true`, and fixes `/api/guard/status` (`guard_model._load()`).

## What Is Not Built Yet
- Automated multi-reviewer assignment UI (2-reviewer kappa check runs in backend; UI currently submits single-reviewer verifications).
- Automated cloud deployment / external secrets manager (designed for localhost admin use).
- Video rendering (removed stale `/api/video` and `/api/script/direct` UI).

## Known Limits
- **Free-tier volume**: At ~$2.30–$2.70 per 1,000 results, a $4.00 cap yields roughly 1,500–1,750 posts/month total (~300–350 per category).
- **Confidence intervals**: With ~100–300 real gold rows, macro-F1 ranges are rough (±0.06 to ±0.10).
- **Human review bottleneck**: Models only retrain when `new_verified_since_last_train >= 200` (or drift alert) and only promote when `real_gold >= 100` rows.
