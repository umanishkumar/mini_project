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

The FastAPI backend exposes 44 paths (47 operations, generated from `frontend/contract/openapi.json`):

| Method | Path | Summary |
|---|---|---|
| `POST` | `/api/intelligence/plan` | Create Intelligence Plan |
| `GET` | `/api/guard/policy` | Guard Policy |
| `GET` | `/api/guard/status` | Guard Status |
| `POST` | `/api/guard/check` | Guard Check |
| `POST` | `/api/auth/signup` | Auth Signup |
| `POST` | `/api/auth/login` | Auth Login |
| `POST` | `/api/feedback` | Submit Feedback |
| `GET` | `/api/model/weights` | Get Model Weights |
| `POST` | `/api/onboarding/extract` | Onboarding Extract |
| `POST` | `/api/onboarding/confirm` | Onboarding Confirm |
| `GET` | `/api/data/status` | Data Status |
| `POST` | `/api/collector/run` | Run Collector Now |
| `POST` | `/api/script/direct` | Generate Direct Script |
| `GET` | `/api/domains` | List Domains |
| `POST` | `/api/competitors/discover` | Api Discover Competitors |
| `POST` | `/api/competitors/confirm` | Api Confirm Competitor |
| `GET` | `/api/competitors` | Api List Competitors |
| `POST` | `/api/trends/serve-refresh` | Api Serve Then Refresh |
| `GET` | `/api/trends/refresh-status/{brand_id}` | Api Refresh Status |
| `GET` | `/api/trends/{domain_or_brand}` | Api Get Windowed Trends |
| `GET` | `/api/models/cards` | Api Model Cards |
| `GET` | `/api/models/review-queue` | Api Get Review Queue |
| `POST` | `/api/models/review-queue/{item_id}` | Api Resolve Review Item |
| `GET` | `/api/models/drift` | Api Model Drift |
| `POST` | `/api/models/predict` | Api Model Predict |
| `GET` | `/api/hooks/performance` | Api Hook Performance |
| `GET` | `/api/preferences/{brand_id}` | Api Get Preferences |
| `PUT` | `/api/preferences/{brand_id}` | Api Edit Preferences |
| `POST` | `/api/preferences/{brand_id}/signal` | Api Record Preference Signal |
| `POST` | `/api/preferences/{brand_id}/reset` | Api Reset Preferences |
| `GET` | `/api/system/status` | Api System Status |
| `GET` | `/api/evaluation/replay` | Api Offline Replay Evaluation |
| `POST` | `/api/studio/generate` | Api Studio Generate |
| `GET` | `/api/studio/scripts` | Api Studio List Scripts |
| `GET` | `/api/studio/scripts/{script_id}` | Api Studio Get Script |
| `PUT` | `/api/studio/scripts/{script_id}` | Api Studio Update Script |
| `POST` | `/api/studio/feedback` | Api Studio Feedback |
| `POST` | `/api/brand` | Save Brand |
| `GET` | `/api/brand` | Get Brand |
| `POST` | `/api/trends` | Get Trends |
| `POST` | `/api/generate` | Generate Ideas |
| `POST` | `/api/video` | Start Video Generation |
| `POST` | `/api/video/blueprint` | Generate Video Blueprint |
| `GET` | `/api/video/{job_id}` | Get Video Status |
| `GET` | `/api/download/{job_id}` | Download Video |
| `GET` | `/` | Root |
| `GET` | `/api/health` | Health |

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
git clone https://github.com/Nutan-31/Brandpulse.git
```

Navigate into the project:

```bash
cd Brandpulse
```

---

# 🐍 Backend Setup

Navigate to the backend directory:

```powershell
cd brandpulse
```

Create a Python virtual environment:

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

Install the required Python packages:

```powershell
pip install -r requirements.txt
```

---

## ▶️ Start the Backend

Run FastAPI with Uvicorn:

```powershell
python -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload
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
/api/video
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
cd D:\brandapp\brandpulse
python -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

### Terminal 2 — Frontend

```powershell
cd D:\brandapp\frontend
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
cd D:\brandapp\brandpulse
python -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload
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
