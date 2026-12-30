# BrandPulse Phase 2 Model & Evaluation Report

_Generated directly by `scripts/train_models.py` at 2026-12-21T06:34:09.850398+00:00_

## 1. Guard Model Summary
- Dataset rows: **1262** | Accuracy: **0.996** | Macro-F1: **0.9926**
- Artifact: `C:\Users\Manish Kumar U\.gemini\antigravity\scratch\Brandpulse\brandpulse\guardrails\artifacts\guard_model.joblib`

## 2. Phase 2 Classifiers (Held-Out Gold Set — `data_source=synthetic`)

Model Version: `1.0.0` | Default Confidence Threshold: `0.6` | Data Source: `synthetic`

### 2.1 Sentiment Classifier (Comments: English + Hinglish) `[data_source=synthetic]`
- Train size: **1275** | Gold size: **300** (`data_source=synthetic`)
- Accuracy: **0.5733** (`synthetic`) | Macro-F1: **0.561** (`synthetic`)
- English Macro-F1: **0.3721** | Hinglish Macro-F1: **0.7441**
- Baselines -> Majority Macro-F1: **0.1667** | Keyword Rule Macro-F1: **0.1773**
- Tuned Confidence Threshold: **0.6**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `positive` | 0.4688 | 0.4500 | 0.4592 | 100 |
| `negative` | 0.4138 | 0.3600 | 0.3850 | 100 |
| `neutral` | 0.7778 | 0.9100 | 0.8387 | 100 |

**Confusion Matrix (Sentiment):**
| Actual \\ Pred | `positive` | `negative` | `neutral` |
|---|---:|---:|---:|
| `positive` | 45 | 51 | 4 |
| `negative` | 42 | 36 | 22 |
| `neutral` | 9 | 0 | 91 |

### 2.2 Content Category Classifier (Purpose) `[data_source=synthetic]`
- Train size: **1275** | Gold size: **300** (`data_source=synthetic`)
- Accuracy: **1.0** (`synthetic`) | Macro-F1: **1.0** (`synthetic`)
- Baselines -> Majority Macro-F1: **0.0667** | Keyword Rule Macro-F1: **0.0561**
- Tuned Confidence Threshold: **0.6**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `educational` | 1.0000 | 1.0000 | 1.0000 | 60 |
| `promotional` | 1.0000 | 1.0000 | 1.0000 | 60 |
| `entertainment` | 1.0000 | 1.0000 | 1.0000 | 60 |
| `opinion_review` | 1.0000 | 1.0000 | 1.0000 | 60 |
| `personal_story` | 1.0000 | 1.0000 | 1.0000 | 60 |

**Confusion Matrix (Content Category):**
| Actual \\ Pred | `educational` | `promotional` | `entertainment` | `opinion_review` | `personal_story` |
|---|---:|---:|---:|---:|---:|
| `educational` | 60 | 0 | 0 | 0 | 0 |
| `promotional` | 0 | 60 | 0 | 0 | 0 |
| `entertainment` | 0 | 0 | 60 | 0 | 0 |
| `opinion_review` | 0 | 0 | 0 | 60 | 0 |
| `personal_story` | 0 | 0 | 0 | 0 | 60 |

### 2.3 Content Format Classifier (Presentation + Media Type) `[data_source=synthetic]`
- Train size: **1275** | Gold size: **300** (`data_source=synthetic`)
- Accuracy: **0.67** (`synthetic`) | Macro-F1: **0.6498** (`synthetic`)
- Baselines -> Majority Macro-F1: **0.0281** | Keyword Rule Macro-F1: **0.0281**
- Tuned Confidence Threshold: **0.6**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `unboxing` | 0.4737 | 0.2432 | 0.3214 | 37 |
| `tutorial` | 0.9268 | 1.0000 | 0.9620 | 38 |
| `comparison` | 0.3333 | 0.2895 | 0.3099 | 38 |
| `demonstration` | 0.5652 | 0.7027 | 0.6265 | 37 |
| `talking_head_review` | 0.5472 | 0.7632 | 0.6374 | 38 |
| `reaction` | 0.8780 | 0.9730 | 0.9231 | 37 |
| `vlog_storytelling` | 0.5000 | 0.3784 | 0.4308 | 37 |
| `other` | 0.9744 | 1.0000 | 0.9870 | 38 |

**Confusion Matrix (Content Format):**
| Actual \\ Pred | `unboxing` | `tutorial` | `comparison` | `demonstration` | `talking_head_review` | `reaction` | `vlog_storytelling` | `other` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `unboxing` | 9 | 0 | 18 | 3 | 4 | 3 | 0 | 0 |
| `tutorial` | 0 | 38 | 0 | 0 | 0 | 0 | 0 | 0 |
| `comparison` | 7 | 0 | 11 | 16 | 0 | 1 | 2 | 1 |
| `demonstration` | 3 | 0 | 4 | 26 | 0 | 1 | 3 | 0 |
| `talking_head_review` | 0 | 0 | 0 | 0 | 29 | 0 | 9 | 0 |
| `reaction` | 0 | 0 | 0 | 1 | 0 | 36 | 0 | 0 |
| `vlog_storytelling` | 0 | 3 | 0 | 0 | 20 | 0 | 14 | 0 |
| `other` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 38 |

## 3. Data Ablation Experiments (a, b, c)

| Task | (a) Old / Warm-Start Only | (b) Recent Domain Data Only | (c) Both Combined |
|---|---:|---:|---:|
| Sentiment | 0.7397 | 0.5610 | 0.6673 |
| Content Category | 0.3345 | 1.0000 | 1.0000 |

## 4. Leave-One-Domain-Out (LODO) Generalization (d)

| Held-Out Domain | Category Macro-F1 |
|---|---:|
| `beauty_skincare` | 0.0000 |
| `fashion_apparel` | 0.0000 |
| `fitness_wellness` | 0.0000 |
| `food_beverage` | 0.0000 |
| `tech_gadgets` | 0.0000 |

## 5. Competitor Discovery Evaluation (`data/eval/competitors.csv`)
- Data Source: **`synthetic`**
- Brands evaluated: **10** | Total candidates: **100**
- Precision@5 (Relevance Ranking): **1.0** (`synthetic`)
- Precision@5 (Follower-Count Baseline): **0.0** (`synthetic`)

## 5b. Out-of-Template Evaluation (`scripts/eval_models_ood.py`, `data_source=handwritten_ood`)
- Sentiment: accuracy **0.708**, macro-F1 **0.695** (n=24)
- Category: accuracy **0.733**, macro-F1 **0.733** (n=15)
- Format: accuracy **0.750**, macro-F1 **0.767** (n=12)

## 6. Topic Clustering Coherence Check (20 Topics Across 5 Domains)

| Domain | Topic Label | Top Keywords | Post Count |
|---|---|---|---:|
| `beauty_skincare` | Tint & Matte Lip | tint, matte lip, matte, lip tint | 26 |
| `beauty_skincare` | Moisturizer & Barrier | moisturizer, barrier, barrier moisturizer, moisturizer bundle | 25 |
| `beauty_skincare` | Sunscreen & Mineral | sunscreen, mineral, mineral sunscreen, new mineral | 21 |
| `beauty_skincare` | Haircare Oil & Haircare | haircare oil, haircare, oil, new haircare | 18 |
| `beauty_skincare` | Vitamin Serum & Serum | vitamin serum, serum, vitamin, serum bundle | 10 |
| `fashion_apparel` | Tee & Oversized | tee, oversized, streetwear tee, streetwear | 24 |
| `fashion_apparel` | Thrift Denim & Denim | thrift denim, denim, denim jacket, thrift | 24 |
| `fashion_apparel` | Cotton Kurta & Cotton | cotton kurta, cotton, festive, festive cotton | 20 |
| `fashion_apparel` | Everyday Sneakers & Everyday | everyday sneakers, everyday, sneakers, sneakers returns | 17 |
| `fashion_apparel` | Handloom Saree & Handloom | handloom saree, handloom, saree, end handloom | 15 |
| `fitness_wellness` | Yoga Mat & Yoga | yoga mat, yoga, home yoga, mat | 24 |
| `fitness_wellness` | Protein & Shake | protein, shake, protein shake, whey protein | 23 |
| `fitness_wellness` | Resistance Bands & Bands | resistance bands, bands, resistance, bands scratch | 23 |
| `fitness_wellness` | Mobility Flow & Morning Mobility | mobility flow, morning mobility, mobility, flow | 17 |
| `fitness_wellness` | Training Split & Training | training split, training, strength, strength training | 13 |
| `food_beverage` | Bowl & High | bowl, high, paneer, paneer bowl | 25 |
| `food_beverage` | Blend & Tea | blend, tea, tea blend, masala | 19 |
| `food_beverage` | Bread & Sourdough | bread, sourdough, sourdough bread, review sourdough | 19 |
| `food_beverage` | Brew & Brew Coffee | brew, brew coffee, coffee, cold | 19 |
| `food_beverage` | Chaat & Street Chaat | chaat, street chaat, street, chaat vs | 18 |

## 7. Honest Limitations
- Domain models are trained on curated/collected domain datasets; unseen domains (`other`) and predictions below the confidence threshold route to LLM fallback (`source='llm'`).
- Live Apify collection scale depends on available Apify actor credits; small sample topics (< 5 posts) are marked `insufficient data` with `low` confidence.
- Content format accuracy depends on caption clarity and `media_type` metadata availability.
