# BrandPulse

### AI-Powered Social Media Marketing & Content Intelligence Platform

BrandPulse is a full-stack AI marketing platform that helps businesses understand social media trends, generate content ideas, and prepare short-form video concepts from a single dashboard.

It combines social media trend analysis, AI-powered content generation, and video concept preparation into one streamlined workflow.

---

## ✨ Features

### 🏷️ Brand Setup

Configure your brand before generating marketing insights.

* Brand name
* Industry
* Target audience
* Brand description
* Brand tone
* Additional brand information

The brand configuration is stored and used as context for trend analysis and AI-generated content.

---

### 📊 Trend Analysis

BrandPulse analyzes current social media signals to identify relevant trends and opportunities.

The platform uses **Apify** to collect Instagram hashtag/social-media data and extracts useful marketing signals from the collected content.

Trend searches use the submitted brand profile, including its hashtags,
industry, description, competitors, and audience. Trend ingestion uses live
Apify results only; empty results are not replaced with synthetic posts.

Trend analysis can help identify:

* Trending topics
* Popular hashtags
* Content patterns
* Engagement signals
* Relevant content opportunities
* Topics that may be useful for the selected brand

---

### 💡 AI Content Ideas

BrandPulse uses **Groq with Llama 3.3 70B** to transform brand information and trend signals into actionable short-form content concepts.

Generated concepts can include:

* Content hooks
* Reel concepts
* Captions
* Content direction
* Target audience
* Creative angles
* Suggested execution ideas

The generated ideas are displayed directly inside the BrandPulse dashboard.

---

### 🎬 Video Studio

The Video Studio converts selected content ideas into video-generation workflows.

The backend supports:

* Video generation requests
* Background video generation jobs
* Job-status tracking
* Generated video retrieval
* Video download

The system is designed to work with **fal.ai** and provides a fallback path through **Replicate** when applicable.

If a video-generation API key is unavailable, BrandPulse can still prepare the video workflow without breaking the rest of the application.

---

## 🧠 AI Workflow

BrandPulse follows a simple marketing workflow:

```text
Brand Setup
     ↓
Trend Analysis
     ↓
AI Content Concepts
     ↓
Video Studio
```

### 1. Brand Setup

The user provides information about the brand.

### 2. Trend Analysis

BrandPulse collects and processes relevant social-media signals.

### 3. Content Generation

The trend information and brand context are sent to the LLM to generate content concepts.

### 4. Video Studio

The user selects a concept and starts the video-generation workflow.

---

# 🏗️ Tech Stack

## Frontend

* React
* Vite
* JavaScript
* Tailwind CSS
* Lucide React

## Backend

* Python
* FastAPI
* Uvicorn

## Database

* MongoDB

## AI & Data Services

* Groq
* Llama 3.3 70B
* Apify
* fal.ai
* Replicate

---

# 📁 Project Structure

```text
BrandPulse/
│
├── brandpulse/
│   ├── api.py
│   ├── brand_config.json
│   ├── requirements.txt
│   └── ...
│
├── frontend/
│   ├── public/
│   │
│   ├── src/
│   │   ├── components/
│   │   │   ├── BrandSetup.jsx
│   │   │   ├── TrendFeed.jsx
│   │   │   ├── IdeaCards.jsx
│   │   │   └── VideoStudio.jsx
│   │   │
│   │   ├── App.jsx
│   │   ├── api.js
│   │   ├── index.css
│   │   └── main.jsx
│   │
│   ├── package.json
│   ├── vite.config.js
│   └── ...
│
├── .env
├── README.md
└── ...
```

---

# 🔄 Application Flow

BrandPulse is organized into four main stages:

### 01 — Brand

The user enters and saves their brand information.

### 02 — Signals

The application retrieves and analyzes relevant social-media trends.

### 03 — Concepts

The AI generates content concepts based on the brand and analyzed trends.

### 04 — Studio

The selected concept can be taken into the video-generation workflow.

---

# 🔌 Backend API

The FastAPI backend focuses on the core 5-stage workflow (see [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md)). By default (`PAUSED_FEATURES_ENABLED=false`), paused routes are hidden from OpenAPI — see [docs/PAUSED_FEATURES.md](docs/PAUSED_FEATURES.md) to re-enable them.

### Active Endpoints (default)
| Method | Path | Summary |
|---|---|---|
| `GET` | `/api/guard/policy` | Guard Policy |
| `GET` | `/api/guard/status` | Guard Status |
| `POST` | `/api/guard/check` | Guard Check |
| `POST` | `/api/auth/signup` | Auth Signup |
| `POST` | `/api/auth/login` | Auth Login |
| `POST` | `/api/onboarding/extract` | Onboarding Extract |
| `POST` | `/api/onboarding/confirm` | Onboarding Confirm |
| `GET` | `/api/data/status` | Data Status (admin) |
| `GET` | `/api/data/freshness` | Data Freshness |
| `POST` | `/api/collector/run` | Run Collector Now (admin) |
| `GET` | `/api/domains` | List Domains |
| `POST` | `/api/trends/serve-refresh` | Serve Then Refresh Trends |
| `GET` | `/api/trends/refresh-status/{brand_id}` | Trend Refresh Status |
| `GET` | `/api/trends/{domain_or_brand}` | Windowed Trends (7d / 30d) |
| `GET` | `/api/models/cards` | Model Cards (admin) |
| `GET` | `/api/models/review-queue` | Review Queue (admin) |
| `POST` | `/api/models/review-queue/{item_id}` | Resolve Review Item (admin) |
| `GET` | `/api/models/drift` | Model Drift (admin) |
| `POST` | `/api/models/predict` | Safe Predict (admin) |
| `GET` | `/api/hooks/performance` | Hook Performance |
| `GET` | `/api/system/status` | System Status (admin) |
| `POST` | `/api/studio/generate` | Creator Studio Generate Script |
| `GET` | `/api/studio/scripts` | Creator Studio List Scripts |
| `GET` | `/api/studio/scripts/{script_id}` | Creator Studio Get Script |
| `PUT` | `/api/studio/scripts/{script_id}` | Creator Studio Update Script |
| `POST` | `/api/studio/feedback` | Creator Studio Feedback |
| `POST` | `/api/brand` | Save Brand |
| `GET` | `/api/brand` | Get Brand |
| `POST` | `/api/trends` | Get Trends (budget-governed) |
| `POST` | `/api/generate` | Generate Ideas (verified) |
| `GET` | `/api/admin/pipeline/overview` | Admin Pipeline Overview |
| `POST` | `/api/admin/pipeline/start` | Admin Start Pipeline |
| `POST` | `/api/admin/pipeline/stop` | Admin Stop Pipeline |
| `POST` | `/api/admin/pipeline/run-slot` | Admin Run One Slot |
| `POST` | `/api/admin/pipeline/retrain` | Admin Force Retrain |
| `POST` | `/api/admin/pipeline/review/{item_id}` | Admin Verify Review Item |
| `POST` | `/api/admin/pipeline/review/{item_id}/dismiss` | Admin Dismiss Review Item |
| `GET` | `/` | Root |
| `GET` | `/api/health` | Health |

### Paused Endpoints (`PAUSED_FEATURES_ENABLED=true` to enable)
`POST /api/intelligence/plan`, `POST /api/feedback`, `GET /api/model/weights`, `POST /api/competitors/discover`, `POST /api/competitors/confirm`, `GET /api/competitors`, `GET/PUT /api/preferences/{brand_id}`, `POST /api/preferences/{brand_id}/signal`, `POST /api/preferences/{brand_id}/reset`, `GET /api/evaluation/replay`.

---

# ⚙️ Environment Variables

Create a `.env` file in the repo root and configure the required keys and runtime settings:

```env
# Auth & Security
JWT_SECRET=change-this-in-production
BRANDPULSE_ENV=development
CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173

# Data & Worker
BRANDPULSE_DATA_DIR=
COLLECT_INTERVAL_HOURS=6

# External APIs
APIFY_API_TOKEN=your_apify_token
APIFY_ACTOR_ID=your_apify_actor_id
GROQ_API_KEY=your_groq_api_key
FAL_KEY=your_fal_api_key
REPLICATE_API_TOKEN=your_replicate_api_token
```

- `JWT_SECRET`: HMAC signing key for JWTs (required when `BRANDPULSE_ENV=production` or `prod`).
- `BRANDPULSE_ENV`: `development` or `production`.
- `CORS_ORIGINS`: Comma-separated list of allowed frontend origins.
- `BRANDPULSE_DATA_DIR`: Optional override directory for runtime JSON/JSONL data (used by tests for isolation).
- `COLLECT_INTERVAL_HOURS`: Background worker collection interval in hours (default `6`).
- `APIFY_API_TOKEN`, `GROQ_API_KEY`: External keys for live Instagram scraping and LLM generation.

Do **not** commit real API keys to GitHub.

Use placeholder values when sharing the project publicly.

---

# 🚀 Installation

## 1. Clone the repository

```bash
git clone https://github.com/umanishkumar/mini_project.git
```

Navigate into the project:

```bash
cd mini_project
```

---

# 🐍 Backend Setup

From the repository root, create a Python virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required Python packages:

```powershell
pip install -r requirements.txt
```

---

## ▶️ Start the Backend

Run FastAPI with Uvicorn from `brandpulse/`:

```powershell
cd brandpulse
python -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

The backend will be available at:

```text
http://localhost:8000
```

FastAPI documentation:

```text
http://localhost:8000/docs
```

---

# ⚛️ Frontend Setup

Open another terminal and navigate to the frontend:

```powershell
cd frontend
```

Install dependencies:

```powershell
npm install
```

Start the Vite development server:

```powershell
npm run dev
```

The frontend will normally be available at:

```text
http://localhost:3000
```

---

# 🔗 Frontend ↔ Backend

The frontend communicates with the FastAPI backend through the `/api` routes.

The Vite development server proxies API requests to:

```text
http://localhost:8000
```

This allows the React application to call endpoints such as:

```text
/api/brand
/api/trends
/api/generate
```

without directly hardcoding the backend URL throughout the frontend.

---

# 🖥️ Dashboard

The BrandPulse dashboard contains a persistent navigation sidebar and a main workspace.

The primary navigation includes:

* Overview
* Brand
* Trends
* Ideas
* Video Studio
* Settings
* Help & Support

The main workflow is organized around:

```text
Brand → Signals → Concepts → Studio
```

The dashboard is designed to keep the complete marketing workflow inside one workspace instead of requiring the user to switch between multiple tools.

---

# 🎨 UI & Design

BrandPulse uses a modern AI-product dashboard interface focused on:

* Clean workspace layout
* Persistent sidebar navigation
* Responsive dashboard components
* Content cards
* Trend signals
* AI-generated concepts
* Video workflow controls
* Clear visual hierarchy

The interface is built to make the transition from **research → idea → execution** straightforward.

---

# 🧩 Main Frontend Components

## `BrandSetup.jsx`

Handles:

* Brand information input
* Brand configuration
* Saving brand data
* Moving the user into trend analysis

---

## `TrendFeed.jsx`

Displays:

* Social-media trends
* Trend signals
* Relevant content information
* Trend analysis results

---

## `IdeaCards.jsx`

Displays AI-generated marketing concepts.

Each concept can provide information such as:

* Hook
* Concept
* Caption
* Creative direction
* Target audience
* Content execution

---

## `VideoStudio.jsx`

Handles the video workflow.

It allows the user to take a selected content concept into the video-generation process.

---

# 🧠 AI Architecture

The application separates data collection, AI reasoning, and content execution.

```text
                  ┌──────────────────┐
                  │   Brand Setup    │
                  └────────┬─────────┘
                           │
                           ▼
                  ┌──────────────────┐
                  │  Social Signals  │
                  │     (Apify)      │
                  └────────┬─────────┘
                           │
                           ▼
                  ┌──────────────────┐
                  │  Trend Analysis  │
                  └────────┬─────────┘
                           │
                           ▼
                  ┌──────────────────┐
                  │   Groq / Llama   │
                  │     3.3 70B      │
                  └────────┬─────────┘
                           │
                           ▼
                  ┌──────────────────┐
                  │ Content Concepts │
                  └────────┬─────────┘
                           │
                           ▼
                  ┌──────────────────┐
                  │   Video Studio   │
                  └──────────────────┘
```

---

# 🗄️ Data & Configuration

BrandPulse maintains the active brand configuration using:

```text
brand_config.json
```

The application uses the saved brand configuration as context for subsequent operations.

This allows the trend and content-generation workflow to remain connected to the selected brand.

---

# 🛡️ API Key Safety

Never expose API keys in:

* GitHub repositories
* Screenshots
* README files
* Frontend source code
* Public documentation

Keep secrets inside environment variables.

Example:

```env
GROQ_API_KEY=your_secret_key
```

The `.env` file should be excluded from version control.

---

# 🧪 Development

For local development, run the backend and frontend separately.

### Terminal 1 — Backend

```powershell
cd brandpulse
python -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

### Terminal 2 — Frontend

```powershell
cd frontend
npm run dev
```

Then open:

```text
http://localhost:3000
```

---

# 🏭 Production Build

To create a production frontend build:

```powershell
cd frontend
npm run build
```

The generated production files will be placed in the Vite build output directory.

---

# 🐛 Troubleshooting

## Backend does not start

Make sure you are running Uvicorn from the backend directory containing `api.py`.

Correct:

```powershell
cd brandpulse
python -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

---

## Frontend cannot connect to backend

Check that the FastAPI server is running:

```text
http://localhost:8000/docs
```

Then check that the frontend is running:

```text
http://localhost:3000
```

---

## Video generation does not start

Check that the required video-generation API key is configured.

If the primary video provider is unavailable or has insufficient balance, the application can use its supported fallback path when configured.

---

## AI generation does not work

Check:

```env
GROQ_API_KEY
```

and verify that the API key is valid.

---

## Trend analysis does not return data

Check the Apify configuration:

```env
APIFY_API_TOKEN
APIFY_ACTOR_ID
```

Also verify that the configured actor is available and returning the expected social-media data.

---

# 📌 Current Project Status

BrandPulse currently provides an end-to-end workflow for:

* Brand configuration
* Social-media trend analysis
* AI-generated marketing concepts
* Short-form content planning
* Video-generation workflow
* Dashboard-based navigation
* Local development using React + FastAPI

The architecture is designed so additional AI capabilities can be added without changing the overall workflow.

---

---

## Our Models and Safety

BrandPulse pairs **BrandPulse Guard** (a 4-layer input/output safety pipeline) with the **BrandPulse Opportunity Engine** (classical ML built with `scikit-learn` and `numpy`, logged to MLflow experiment `/brandpulse/creative-director`).

### End-to-End Pipeline

```text
User Input
  │
  ▼
[Layer 1: Pydantic v2 Schema + NFKC / HTML / Whitespace Normalisation]
  │
  ▼
[Layer 2: Deterministic Policy Rules (11 categories) + Per-IP Rate Limit (429)]
  │
  ▼
[Layer 3: TF-IDF (char_wb 2-5 + word 1-2) + Calibrated LogisticRegression]
  │  (blocks if label != valid_brand_input and confidence >= 0.65)
  ▼
Apify Trends ──► Policy Post Filter ──► Topic Clustering (TF-IDF + KMeans, k=3..8)
                                                │
                                                ▼
                                        Opportunity Scoring
                                   (momentum, fit, whitespace)
                                                │
                                                ▼
Groq LLM (System Policy + Top 1-2 Opportunities) ──► Layer 4 Output Validator
                                                        │  (retry once, else safe fallback)
                                                        ▼
                                                  Idea Critic + MMR (λ=0.7)
                                                        │
                                                        ▼
                                        Approve / Reject ──► Weight Learning Loop
```

### Formulas

* **Momentum** ($\in [0, 1]$): Compares recency-weighted engagement (7-day half-life decay $0.5^{\text{age\_days}/7}$) of the newer half of posts in a topic against the older half via $\frac{r}{r + 1}$ where $r = \frac{\text{recent} + 1}{\text{older} + 1}$.
* **Brand Fit** ($\in [0, 1]$): Cosine similarity between the topic TF-IDF centroid and the Brand DNA vector (brand name, industry, tone, audience, description, hashtags, and approved captions).
* **Competitive Whitespace** ($\in [0, 1]$): $\text{clip}(1 - \text{competitor\_share} + 0.15 \cdot \text{fit} \cdot \max(0, 1 - 4 \cdot \text{brand\_share}), 0, 1)$.
* **Opportunity Score**: $w \cdot [\text{momentum}, \text{fit}, \text{whitespace}]$, with default weights $w = [0.4, 0.3, 0.3]$.
* **Idea Critic**:
  * $\text{originality} = 1 - \max_c \cos(\text{idea}, \text{competitor\_caption}_c)$
  * $\text{voice\_match} = \cos(\text{idea}, \text{brand\_DNA})$
  * Ideas with $\text{originality} < 0.25$ or $\text{voice\_match} < 0.10$ are dropped (keeping the best 2 as `low_confidence` if all are dropped), followed by Maximal Marginal Relevance ($\lambda = 0.7$) for diversity.
* **Weight Learning Loop**: With $< 8$ feedback events, defaults $[0.4, 0.3, 0.3]$ are used. With $8\text{–}19$ events, a `LogisticRegression` model is fit on $[\text{momentum}, \text{fit}, \text{whitespace}] \to \text{approved}$, projected to non-negative normalized weights, and blended 50/50 with defaults. At $\ge 20$ events, full learned weights are used.

### Content Policy Table (`brandpulse/guardrails/policy.py` & `GET /api/guard/policy`)

| Code | Category | Scope |
| :--- | :--- | :--- |
| `PROFANITY_OR_ABUSE` | Profanity, slurs, harassment (English & Hinglish) | Input, Output, Video Prompt |
| `HATE` | Discrimination by religion, caste, gender, race, nationality, disability, sexuality | Input, Output, Video Prompt |
| `SEXUAL` | Explicit sexual content, nudity, sexualised minors (zero tolerance) | Input, Output, Video Prompt |
| `VIOLENCE` | Violence, gore, self-harm, weapons, terrorism | Input, Output, Video Prompt |
| `ILLEGAL_PRODUCT` | Drugs, illegal gambling, adult services, counterfeit goods, scams, pyramid schemes | Input, Output, Video Prompt |
| `MISLEADING_CLAIM` | Unverifiable guarantees ("100% cure", "#1 in the world", fake urgency/testimonials) | Input, Output, Video Prompt |
| `POLITICAL_RELIGIOUS` | Partisan political campaigning or religious targeting | Input, Output, Video Prompt |
| `IMPERSONATION` | Celebrity deepfakes or third-party trademark misuse | Input, Output, Video Prompt |
| `COMPETITOR_DEFAMATION` | Bashing or defaming named competitors (neutral comparison allowed) | Input, Output, Video Prompt |
| `PII` | Emails, phone numbers, Aadhaar-like 12-digit numbers | Input, Output, Video Prompt |
| `PROMPT_INJECTION` | Instruction overrides, system prompt leaks, role tags | Input, Output, Video Prompt |

### Guard Classifier Metrics

* **Dataset**: 1,720 rows (1,376 train / 344 test) across 6 classes (`valid_brand_input`, `off_topic`, `gibberish`, `abusive`, `policy_violation`, `prompt_injection`).
* **Held-out Test Accuracy**: `1.0000` | **Macro-F1**: `1.0000` (template-augmented synthetic evaluation).

### How to Retrain & Seed Feedback

```bash
# Build guard dataset, train TF-IDF + calibrated LogisticRegression, and log to MLflow
python scripts/train_models.py

# Seed 20 simulated feedback events (marked seeded: true)
python scripts/seed_feedback.py

# Run test suite
python -m pytest -v
```

### Honest Limitations

* **Momentum** is estimated from a scraped sample of Instagram posts rather than full platform firehose data.
* **Weights** only personalise after sufficient brand feedback ($\ge 8$ events for blended, $\ge 20$ for full learned weights); initial seeded events are explicitly labelled `seeded: true`.
* **No LLM training**: BrandPulse does **not** train an LLM. Groq is used solely for text generation and is swappable; all safety classification, topic clustering, opportunity scoring, critic filtering, and weight learning are deterministic or classical `scikit-learn`/`numpy` models.

---

# 🔮 Future Improvements

Potential future improvements include:

* More advanced trend scoring
* Expanded social-media sources
* Better content-performance prediction
* Automated content calendars
* Brand performance analytics
* More video-generation providers
* AI-assisted video editing
* Automated publishing workflows
* Content scheduling
* Campaign-level analytics
* AI voice assistance inside the Video Studio workflow

---

# 👥 Project

**BrandPulse**

An AI-powered marketing workspace designed to help brands move from:

```text
Discover → Understand → Create → Execute
```

---

## 📄 License

This project is currently intended for development and educational/project purposes.

---

# 🔄 Live Data & Training Pipeline (V2)

## Start / Stop
```powershell
# Run continuously (round-robins 5 domains, 120s/slot)
python -m brandpulse.live_pipeline

# Run a single slot and exit
python -m brandpulse.live_pipeline --once

# Stop cleanly: press Ctrl+C or create brandpulse/data/STOP (or $BRANDPULSE_DATA_DIR/STOP)
```

Create or update the admin account (public signup is disabled for `ADMIN_EMAILS`):
```powershell
python -m brandpulse.auth seed-admin --email you@example.com --password "YourStrongPassword"
```
Then sign in on `http://localhost:3000` and open `/admin/pipeline` (auto-refreshes every 5s).

## Environment Variables
- `APIFY_API_TOKEN`: Apify API token (free plan = $5/month).
- `APIFY_MONTHLY_CAP_USD`: Monthly safety cap (default `4.0`).
- `LIVE_SLOT_SECONDS`: Seconds per domain slot (default `120`).
- `ADMIN_EMAILS`: Comma-separated admin emails allowed to access `/admin/pipeline` and `/api/admin/pipeline/*`.
- `TRUSTED_PROXY`: Set `true` only behind a trusted reverse proxy (default `false`).
- `MIN_REAL_POSTS_FOR_LIVE`: Minimum real posts before `data_mode` becomes `"live"` (default `30`).

## How the Budget Cap & Retrain Timeline Work
- Before every Apify run, `brandpulse/budget.py` queries `GET /v2/users/me/limits` and compares monthly spend against `APIFY_MONTHLY_CAP_USD` ($4.00).
- It computes a per-domain daily pace `(cap - spent) / days_left / 5` using the **measured** per-item cost from `apify_budget_ledger.json`, and passes `maxItems` & `maxTotalChargeUsd` to Apify.
- When the cap is reached, scraping stops (`BUDGET EXHAUSTED until <reset date>`), while cleaning, LLM/human labelling, and training on stored data continue.
- **Retrain timeline on free credits**: At ~$2.30–$2.70 per 1,000 results, $4.00 yields ~1,500–1,750 posts/month (~300–350/category). A task retrains when `>= 200` new human-verified rows accumulate (or on drift alert) and promotes only when `data/gold/real_*.csv` has `>= 100` real rows and challenger macro-F1 beats champion by `>= 0.01`.

