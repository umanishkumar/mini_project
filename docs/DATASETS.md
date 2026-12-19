# BrandPulse Phase 2 Datasets Inventory

> **Policy:** External/warm-start datasets are **optional** and are **NEVER** used for trend detection, competitor ranking, or content recommendations. Trends, competitor discovery, and opportunity scoring rely strictly on live/collected domain data.

## 1. Domain Training & Gold Evaluation Sets (Curated / Live Pipeline)

| Dataset | Scope | Train / Val Size | Held-out Gold Size | Source & Collection | Licence / Notes |
|---|---|---|---|---|---|
| `sentiment_domain_v1` | 5 domains (English + Hinglish comments) | 1,275 train / 225 val (1,500 total) | 300 (150 EN / 150 HI) | `brandpulse/ml/datasets.py` (`build_sentiment_dataset`) + live Apify comment pipeline | Internal project data; gold set never used in training |
| `post_category_format_v1` | 5 domains (Category + Format on captions + media_type) | 1,275 train / 225 val (1,500 total) | 300 | `brandpulse/ml/datasets.py` (`build_post_datasets`) + live Apify post pipeline | Internal project data; gold set never used in training |
| `competitors_eval_v1` | 10 sample brands (2 per domain x 10 candidates = 100 rows) | — | 100 labelled pairs | `data/eval/competitors.csv` | Internal human relevance labels (`1` = relevant, `0` = not relevant) |

## 2. Optional Warm-Start Reference Datasets (Ablation (a) Only)

| Dataset | Task | Size Used | Source & Period | Licence |
|---|---|---|---|---|
| TweetEval Sentiment (warm-start proxy) | Sentiment ablation `(a)` | 600 rows | Barbieri et al., 2020 (TweetEval) / `build_warm_start_sentiment_dataset` | Academic / Research (CC-BY / MIT) |
| TweetTopic / Purpose (warm-start proxy) | Category ablation `(a)` | 600 rows | Antypas et al., 2022 (`tweet_topic_single`) / `build_warm_start_category_dataset` | Academic / Research |
