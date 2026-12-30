# BrandPulse Project Overview

BrandPulse helps small brands plan Instagram content using one trustworthy pipeline:

**1 Collect -> 2 Clean -> 3 Classify -> 4 Find trends -> 5 Generate ideas**

## Two Kinds of Intelligence
- **Stable (4 scikit-learn classifiers):** `sentiment`, `category`, `format`, `hook`. These learn how content is written (slowly changing). Retrained rarely using strict real-gold promotion gates (`scripts/retrain.py`) with 60-day recency `sample_weight`.
- **Fast-changing (trends):** **Never learned by a model.** Computed fresh from recent stored posts on every request (`7d` and `30d` windows vs the preceding window, 7-day recency half-life, minimum evidence `>= 5` posts and `>= 3` distinct authors).

## Architecture Diagram

```mermaid
flowchart LR
    A["1. Collect (Apify via budget.py)"] -->|Check 1: item schema<br/>Check 2: batch sanity| B["2. Clean (cleaner.py)"]
    A -.invalid / suspicious.-> Q1["Quarantine JSONL"]
    B -->|Check 1: non-empty, len, lang<br/>Check 2: idempotent + 2% audit| C["3. Classify (safe_predict.py)"]
    B -.dropped.-> Q2["Quarantine JSONL"]
    C -->|Check 1: class, conf>=0.60, margin>=0.10<br/>Check 2: Groq JSON fallback + 5% sample| D["4. Trends (ml/trends.py)"]
    D -->|Check 1: recompute assert<br/>Check 2: >=2 runs/days = confirmed| E["5. Ideas (Groq + idea_verifier.py)"]
    E -->|Check 1: schema, evidence, guard<br/>Check 2: verifier JSON + fallback| F["React + Vite UI"]
    G["Multi-Layer Guard"] --> A
    G --> E
    H["/admin/pipeline Dashboard"] --> A
    H --> B
    H --> C
    H --> D
    H --> E
```

## Folder Map
- `brandpulse/` — FastAPI backend (`api.py`, `auth.py`, `budget.py`, `collector.py`, `live_pipeline.py`, `admin_routes.py`, `phase2_routes.py`, `quality_checks.py`, `idea_verifier.py`, `feature_flags.py`)
  - `brandpulse/guardrails/` — Multi-layer input/output guard (kept unchanged)
  - `brandpulse/ml/` — 4 classifiers, `safe_predict.py`, `trends.py`, `monitoring.py`, `critic.py`
  - `brandpulse/preprocessing/` — Deterministic cleaner, dedupe, language tagger
  - `brandpulse/creator_studio/` — Script generation from an idea (kept active)
  - `brandpulse/config/domains.yaml` — 5 supported domains
- `frontend/` — React + Vite UI (`src/App.jsx`, `src/api.js`, `src/constants/tones.js`, `src/components/AdminPipelinePage.jsx`)
- `scripts/` — `retrain.py`, `export_openapi.py`, evaluation utilities
- `data/gold/` — Real held-out test sets (`real_posts.csv`, `real_hooks.csv`, `real_comments.csv`) — never trained on
- `tests/` — Pytest suite (Apify & Groq mocked)
- `docs/` — `GOLD_SET_PLAN.md`, `PAUSED_FEATURES.md`, `OPEN_QUESTIONS.md`, `HUMAN_AUDIT.md`, `LABEL_QUESTIONS.md`

## How to Run
```bash
# Backend
.venv\Scripts\python.exe -m uvicorn api:app --app-dir brandpulse --port 8000 --reload

# Seed admin user
.venv\Scripts\python.exe brandpulse/auth.py seed-admin --email admin@example.com --password YourPassword123

# Frontend
cd frontend
npm run dev
```

Required `.env` keys (never committed or printed): `APIFY_API_TOKEN`, `GROQ_API_KEY`, `APIFY_MONTHLY_CAP_USD` (default `4.0`). Optional flags: `PAUSED_FEATURES_ENABLED=false`, `VITE_ENABLE_PAUSED=false`, `COLLECT_COMMENTS=false`.

## What Each Check Does
| Stage | Check 1 (Rules) | Check 2 (Independent Cross-Check) |
|---|---|---|
| 1 Collect | Validate id, url, timestamp (not future), caption text, counts `>= 0`/None; quarantine invalid | Batch sanity (returned vs requested, hashtag match share, dup ratio, zero-result); flag suspicious runs |
| 2 Clean | Assert non-empty cleaned text, length bounds, language tag; record drop reasons | Idempotency (clean twice = same output) + random 2% audit sample log |
| 3 Classify | Allowed class, non-empty text, prob present, conf `>= 0.60`, top-2 margin `>= 0.10` | Groq strict-JSON fallback on failure + 5% random sample of confident predictions for disagreement rate |
| 4 Trends | Recompute counts from stored posts and assert match | Mark `confirmed` only if seen across `>= 2` days/runs; else `emerging (unconfirmed)` |
| 5 Ideas | Schema check, trim/dedupe hashtags (max 10), evidence reference, policy guard | Independent Groq strict-JSON verifier (`supported_by_evidence`); regenerate once, else fallback skeleton |

## Paused Features & How to Re-Enable
Competitor discovery, preference/weights panels, opportunity map, intelligence radar, Direct Script Studio, Video Studio, synthetic-ratio experiment, Reddit source, and legacy `worker.py` are hidden (not deleted). Set `PAUSED_FEATURES_ENABLED=true` and `VITE_ENABLE_PAUSED=true` to re-enable. See `docs/PAUSED_FEATURES.md`.

## Known Limits
- Real Instagram comments are not collected by default (`COLLECT_COMMENTS=false`); dashboard shows `sentiment: no real comments yet`.
- `data/gold/real_comments.csv` has 3 misaligned rows (see `docs/OPEN_QUESTIONS.md`); `real_posts.csv` `format` and `real_hooks.csv` `hook_type` have classes with `< 10` rows excluded from headline macro-F1 (see `docs/GOLD_SET_PLAN.md`).
- Free-tier Groq limits default conservatively (`RPM=10`, `RPD=100`, `TPM=8000`); override via env vars if your account tier differs.
