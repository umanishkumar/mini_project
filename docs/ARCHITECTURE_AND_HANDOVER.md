# BrandPulse — Complete Architecture & Engineering Handover Guide

> **Purpose of this document**: A scratch-to-top technical reference for teammates and future AI coding assistants. It explains how the backend, frontend, ML pipeline, budget governor, security model, and data flow work, what is strong, and what flaws or limitations remain.

---

## 1. Repository Map

```text
brandpulse/                         # Python FastAPI backend + ML + Live Pipeline
├── api.py                          # Main FastAPI app, Apify scraper, /api/brand, /api/trends, /api/generate
├── auth.py                         # JWT auth, PBKDF2 passwords, admin seeding, IP extraction, rate limiter
├── budget.py                       # Apify free-tier budget governor ($4.00 cap) & JSON usage ledger
├── collector.py                    # Incremental collection, post_id/content_hash dedupe, snapshots, APScheduler
├── competitors.py                  # Competitor discovery & confirmation
├── config.py                       # Env-backed constants + compute_data_mode()
├── domains.py                      # Loads config/domains.yaml (5 trained domains + "other")
├── intelligence.py                 # Windowed trend scoring, opportunity ranking, topic clustering
├── labelling.py                    # Rate-limited Groq auto-labeller, real-gold isolation, Wilson/bootstrap CIs
├── live_pipeline.py                # Continuous restart-safe round-robin loop (collect -> clean -> label -> retrain)
├── onboarding.py                   # Brand DNA extraction from free-text description
├── phase2_routes.py                # Guard, Auth, Feedback, Data Status, Competitors, Windowed Trends, Models
├── admin_routes.py                 # Admin-only /api/admin/pipeline/* monitoring & control endpoints
├── worker.py                       # Legacy scheduled worker + worker_status.json helper
├── config/domains.yaml             # 5 core verticals + seed hashtags + sub-niches
├── creator_studio/                 # Script generation, brief builder, policy/rule verification
├── guardrails/                     # Input safety classifier (TF-IDF + LogReg) & policy dependency
├── ml/                             # 4 classifiers (sentiment, category, format, hook), drift, review queue
├── preprocessing/cleaner.py        # Deterministic text cleaning, None-preserving metrics, source/origin tagging
└── storage/store.py                # BrandPulseStore (JSON files under brandpulse/data/ or MongoDB)

frontend/                           # React 18 + Vite + Tailwind CSS
├── src/
│   ├── App.jsx                     # Shell, Sidebar, Topbar, session state, route /admin/pipeline
│   ├── api.js                      # Fetch wrapper with Bearer JWT & 401 auto-logout
│   └── components/
│       ├── LoginScreen.jsx         # Sign In / Sign Up + workspace mode selector
│       ├── BrandSetup.jsx          # Brand profile form
│       ├── BrandOnboarding.jsx     # Guided onboarding DNA extractor
│       ├── TrendFeed.jsx           # 30-day trends, data_mode badge, IntelligenceRadar, OpportunityMap
│       ├── IdeaCards.jsx           # AI content concepts + feedback + data_mode badge
│       ├── CreatorStudioPanel.jsx  # Production script generator & management
│       ├── DataStatusPage.jsx      # Collection counts & worker freshness
│       ├── CompetitorsPage.jsx     # Competitor discovery & comparison
│       ├── ModelPage.jsx           # Model cards, live prediction tester, drift & review queue
│       └── AdminPipelinePage.jsx   # Admin-only 5s auto-refresh pipeline, budget, & real-gold monitor
└── dist/                           # Production Vite build output

scripts/
├── train_models.py                 # Trains guard + 4 base classifiers on synthetic/template data
├── retrain.py                      # Gated challenger training & real-gold champion-vs-challenger promotion
├── synthetic_ratio_experiment.py   # Evaluates 0/25/50/75% synthetic share against real gold set
└── collect_and_train.py            # One-shot label + train script (legacy helper)

data/
├── gold/                           # real_posts.csv, real_comments.csv, real_hooks.csv (real data ONLY)
├── labels/                         # verified_new.jsonl, llm_label_cache.json, promotion_history.jsonl
└── monitoring/                     # predictions.jsonl, review_queue.jsonl

tests/                              # 150+ pytest tests (unit, integration, security, V2 pipeline)
docs/
├── V1_VS_V2.md                     # Honest V1 vs V2 summary & limits
└── ARCHITECTURE_AND_HANDOVER.md    # This document
```

---

## 2. Backend Architecture (Deep Dive)

### 2.1 API Entry Point & Routers (`brandpulse/api.py`, `phase2_routes.py`, `admin_routes.py`, `creator_studio/routes.py`)
- **`api.py`** instantiates `FastAPI(title="BrandPulse API", version="5.0.0")`, mounts 4 routers (`intelligence_router`, `phase2_router`, `studio_router`, `admin_router`), and exposes core endpoints:
  - `POST /api/brand`, `GET /api/brand`
  - `POST /api/trends` (live Apify fetch + preprocessing + clustering + `data_mode`)
  - `POST /api/generate` (Groq LLM idea generation grounded in trends + critic scoring)
  - `GET /`, `GET /api/health`
- **`phase2_routes.py`** exposes:
  - Guardrails: `/api/guard/policy`, `/api/guard/status`, `/api/guard/check`
  - Auth: `/api/auth/signup`, `/api/auth/login`
  - Feedback & Weights: `/api/feedback`, `/api/model/weights`
  - Onboarding: `/api/onboarding/extract`, `/api/onboarding/confirm`
  - Data & Collector: `/api/data/status` (admin), `/api/data/freshness` (user), `/api/collector/run` (admin)
  - Domains & Competitors: `/api/domains`, `/api/competitors/discover`, `/api/competitors/confirm`, `/api/competitors`
  - Windowed Trends & Models: `/api/trends/{domain_or_brand}`, `/api/trends/serve-refresh`, `/api/models/cards`, `/api/models/review-queue`, `/api/models/drift`, `/api/models/predict`
- **`admin_routes.py`** exposes `/api/admin/pipeline/*` (all protected by `Depends(require_admin)`):
  - `GET /overview`: pipeline status/logs, 5-domain post & category segregation counts, budget status, model REAL-GOLD vs SYNTHETIC metrics, drift, promotion history, synthetic ratio results, and pending review queue.
  - `POST /start`, `POST /stop`, `POST /run-slot`, `POST /retrain`, `POST /review/{item_id}`.

### 2.2 Authentication, Authorization & Security (`brandpulse/auth.py`)
- **Passwords**: PBKDF2-HMAC-SHA256 with 100,000 iterations and per-user 16-byte random salt.
- **Tokens**: Custom HMAC-SHA256 JWT (`HS256`) with 7-day TTL (`sub`, `brand_id`, `brand_name`, `email_or_username`, `is_admin`, `iat`, `exp`).
- **Admin Isolation**:
  - `is_admin` is granted ONLY if the account email is listed in `ADMIN_EMAILS` (comma-separated env var).
  - Public `/api/auth/signup` **rejects (`403`)** any email in `ADMIN_EMAILS`. Admin accounts must be created via CLI (`python -m brandpulse.auth seed-admin --email ... --password ...`).
  - `require_admin` dependency returns `403` for non-admins and `401` for unauthenticated requests when `AUTH_REQUIRED=true`.
- **Rate Limiting & Proxy Safety**:
  - Sliding-window rate limiter: **5 failed attempts per 15 minutes** per account key AND per client IP on `/api/auth/login` and `/api/auth/signup` (`429` when exceeded).
  - `extract_client_ip` only reads `X-Forwarded-For` when `TRUSTED_PROXY=true`; otherwise it uses `request.client.host`.

### 2.3 Input Guardrails (`brandpulse/guardrails/`)
- Every user-submitted text endpoint depends on `guard_input_dependency`.
- Runs a 6-class TF-IDF + LogisticRegression classifier (`valid_brand_input`, `off_topic`, `gibberish`, `abusive`, `policy_violation`, `prompt_injection`) + rule checks.
- `/api/guard/status` checks `guard_model._load()` and returns the human-readable content policy.

### 2.4 Storage Layer (`brandpulse/storage/store.py`)
- **`BrandPulseStore`** abstracts persistence behind `find`, `find_one`, `insert_one`, `upsert_one`, and `get_data_status`.
- **JSON mode (default)**: Stores collections as JSON arrays in `brandpulse/data/*.json` (or `$BRANDPULSE_DATA_DIR/*.json` for test isolation), protected by a `threading.Lock`.
- **MongoDB mode (optional)**: Activated when `MONGO_URI` is set and `pymongo` connects.

### 2.5 Apify Collector & Budget Governor (`brandpulse/budget.py`, `collector.py`, `api.py`)
- **Single Live Source**: Uses `apify/instagram-scraper` (`APIFY_ACTOR_ID` in `config.py`).
- **Budget Governor (`budget.py`)**:
  - Reads `GET /v2/users/me/limits` before each Apify run and compares `current.monthlyUsageUsd` against `APIFY_MONTHLY_CAP_USD` (default `$4.00` on the `$5.00` free plan).
  - Computes per-domain daily pace: `(cap - spent) / days_left_in_cycle / 5 domains`, divided by the **measured** cost per item from `apify_budget_ledger.json` (`usageTotalUsd / items_returned`).
  - Passes `maxItems` and `maxTotalChargeUsd` to Apify so a single run cannot overspend.
  - Records every run to `apify_budget_ledger.json`.
  - If `spent >= cap`, returns `allowed=False` (`BUDGET EXHAUSTED until <reset date>`) and never crashes.
- **Deduplication & Snapshots (`collector.py`)**:
  - Derives deterministic `post_id` (`ig_<id/shortcode>` or URL/caption SHA-256 hash) and `content_hash`.
  - Skips unchanged posts, updates changed posts, and appends an engagement snapshot to `snapshots.json` on every fetch.
  - Retries up to 2 times with linear backoff on 429/timeout errors.
- **Missing Field Discipline (`api.py`, `preprocessing/cleaner.py`)**:
  - Fields Apify does not return (`likes`, `comments`, `shares`, `views`) remain `None`, never `0`. If all engagement fields are `None`, `engagement` is `None`.
  - Every collected post is tagged `source="apify"` and `data_origin="real"`.

### 2.6 Continuous Live Pipeline (`brandpulse/live_pipeline.py`)
- Runs forever until `Ctrl+C` or a `STOP` file is created under `BRANDPULSE_DATA_DIR` (or `brandpulse/data/STOP`).
- Round-robins over the 5 domains in `domains.yaml` with `LIVE_SLOT_SECONDS=120` per slot:
  1. **Collecting**: `check_run_budget` -> `collect_for_brand` (if allowed) -> `record_apify_run`.
  2. **Cleaning**: `preprocess_batch` on stored `raw_posts` for that domain.
  3. **Labelling**: `auto_label_posts` on unlabelled real `processed_posts`.
  4. **Training**: `retrain.run_retrain(task, force=False)` for `sentiment`, `category`, `format`, `hook`.
- State (`live_pipeline_state.json`) and rotating logs (`logs/live_pipeline.log`) are persisted after every slot so restarts resume cleanly, and one failing domain never stops the loop.

### 2.7 Labelling Bridge, Retrain Gate & Real-Gold Evaluation (`brandpulse/labelling.py`, `scripts/retrain.py`)
- **Auto-labelling**: Calls Groq (`GROQ_MODEL`) with rate limiting (`GROQ_LABEL_MIN_INTERVAL_SEC=2.0`, `GROQ_LABEL_MAX_PER_SLOT=10`) and disk caching (`llm_label_cache.json`).
  - `confidence >= 0.80`: logged to `predictions.jsonl` with `source="llm"` (eligible as pseudo-labels up to **20%** of verified data).
  - `confidence < 0.80`: routed to `review_queue.jsonl` for human verification.
- **Human Verification & Gold Isolation**:
  - Verifying a review item writes to `verified_new.jsonl` and stratified-samples `data_origin="real"` items into `data/gold/real_*.csv` until `100` rows exist per task.
  - **Hard Rule**: `append_to_real_gold_if_needed` raises `ValueError` if `data_origin != "real"`.
- **Retrain & Promotion Gate (`scripts/retrain.py`)**:
  - Retrains a task ONLY when `new_verified_since_last_train >= 200` OR `drift_alert` is active (tracked in `retrain_state.json`).
  - Evaluates champion vs challenger **only** on `data/gold/real_*.csv`. Requires `>= 100` real gold rows, macro-F1 gain `>= +0.01`, and no per-class F1 drop `> 0.05` before promoting and logging to `promotion_history.jsonl`.
- **Confidence Ranges**:
  - `wilson_interval` (accuracy) and `bootstrap_macro_f1_ci` (macro-F1) compute 95% CIs. If `n < 100`, the system displays `Not enough real data (n/100)`.

---

## 3. Frontend Architecture (Deep Dive)

- **Stack**: React 18 + Vite + Tailwind CSS + Lucide icons.
- **Authentication (`api.js`, `LoginScreen.jsx`, `App.jsx`)**:
  - `api.js` attaches `Authorization: Bearer <token>` from `localStorage.brandpulse_token` and dispatches `brandpulse:auth-expired` on `401`.
  - `LoginScreen.jsx` stores `is_admin: Boolean(res?.is_admin)` in `session` (`localStorage.brandpulse_session`).
- **Navigation (`App.jsx`)**:
  - Standard tabs: `Overview`, `Brand`, `Trends`, `Ideas`, `Script Studio`, `Data Status`, `Competitors`, `Models`.
  - Stale `Video Studio` and `DirectScriptStudio` (which called removed endpoints) are removed/hidden.
  - **Admin Pipeline (`/admin/pipeline`)**: Lazy-loaded (`AdminPipelinePage.jsx`), visible in the sidebar **only** when `session?.is_admin === true`.
- **Admin Dashboard (`AdminPipelinePage.jsx`)**:
  - Polls `/api/admin/pipeline/overview` every 5 seconds.
  - Displays live pipeline status/stage/domain/timer/uptime/log tail, Start/Stop/Run-One-Slot/Force-Retrain buttons (with confirmation dialog), Apify budget & 80%/exhausted alerts, 5-domain post & category segregation table, separated `REAL-GOLD` vs `SYNTHETIC` model cards, `rows needed until next training` progress bars, synthetic-ratio experiment results, promotion history, and inline human review queue verification.
- **Honest `data_mode` Badges (`TrendFeed.jsx`, `IdeaCards.jsx`)**:
  - Shows `LIVE DATA` when `data_mode === "live"` (`>= 30` real posts), `LIMITED DATA (BELOW THRESHOLD)` when `1–29`, and `SIMULATED / LLM ESTIMATED` when `0`.

---

## 4. What Is Good (Engineering Strengths)

1. **Strict Cost Safety**: Double-capped at Apify's API (`maxItems` + `maxTotalChargeUsd`) and pre-checked against `/v2/users/me/limits` so free credits cannot silently burn out.
2. **Honest Evaluation Separation**: Synthetic metrics and real-gold metrics are never mixed; non-real rows are hard-blocked from gold files; real scores show 95% CIs or `Not enough real data (n/100)`.
3. **Restart-Safe & Fault-Tolerant Loop**: A single domain failure or API 429/500 logs the error and advances `domain_index` without halting the pipeline.
4. **Clean Deduplication**: `post_id` + `content_hash` prevents reprocessing unchanged posts while still capturing engagement snapshots.
5. **Strong Local Security**: Admin signup is blocked at `/api/auth/signup`, auth endpoints are rate-limited, `X-Forwarded-For` is ignored unless `TRUSTED_PROXY=true`, and secrets are redacted from logs.

---

## 5. Honest Flaws, Bottlenecks & Technical Debt

1. **Empty Real Gold Sets (`0/100` rows)**: Until a human verifies at least 100 real posts per task via the review queue, no model can be promoted and real-gold accuracy cannot be measured.
2. **Human Review Bottleneck**: At ~$2.30–$2.70 per 1,000 Apify items, a `$4.00` cap yields ~1,500–1,750 posts/month (~300–350/domain). Reaching 200 verified labels per task for automatic retraining requires consistent human review.
3. **JSON File Storage Concurrency**: `BrandPulseStore` uses whole-file JSON reads/writes under a `threading.Lock`. This works well for single-process localhost use, but if you run `live_pipeline.py` as a **separate OS process** alongside `uvicorn`, concurrent writes to `processed_posts.json` could race. For multi-process production, switch `MONGO_URI` to MongoDB or run the pipeline via the `/api/admin/pipeline/start` background thread inside the API process.
4. **In-Memory Rate Limiter**: Auth rate limits (`_AUTH_FAIL_BY_IP` / `_AUTH_FAIL_BY_ACCOUNT`) reset when the server restarts.
5. **Single-Reviewer UI**: Backend `label_agreement` supports 2-reviewer Cohen's kappa checks, but the `/admin/pipeline` UI currently submits single-reviewer verifications (`annotator_id="admin"`).
6. **Large Monolith in `api.py`**: `brandpulse/api.py` is ~2,950 lines and mixes Apify scraping, prompt building, and route handlers. Future refactors should extract Apify scraping into `collector.py` or `apify_client.py`.
7. **Startup Import Latency**: Importing `sklearn` + `mlflow` + `joblib` on Windows takes ~6–10 seconds on cold start.

---

## 6. Quickstart for Teammates / Next AI Tool

```powershell
# 1. Activate venv
.\.venv\Scripts\activate.bat

# 2. Run all tests (currently 150 passed, 1 skipped)
pytest -q

# 3. Seed an admin account (public signup is blocked for ADMIN_EMAILS)
python -m brandpulse.auth seed-admin --email you@example.com --password "YourStrongPassword"

# 4. Start backend (localhost only)
cd brandpulse
python -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload

# 5. Start frontend (new terminal)
cd frontend
npm run dev
# Open http://localhost:3000 -> Sign in as admin -> open /admin/pipeline
```
