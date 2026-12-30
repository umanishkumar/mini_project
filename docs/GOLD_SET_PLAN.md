# BrandPulse Gold Set Plan

> Status: Analysis only. No rows in `data/gold/*.csv` were modified, and no classes were merged.

## Current Real Gold Inventory

### 1. Sentiment (`data/gold/real_comments.csv`)
- **Total rows:** 3
- **Valid sentiment rows:** 0 (all 3 rows currently have misaligned columns: `sentiment="admin"`, `comment="positive"`, `language="<text>"` — see `docs/OPEN_QUESTIONS.md`).
- **Rule:** Sentiment models need real **comments** (never post captions). Until at least 100 real labelled comments exist (and at least 15 per class: `positive`, `neutral`, `negative`), the dashboard displays **"sentiment: no real comments yet"** / **"Not enough real data (0/100)"**.

### 2. Category (`data/gold/real_posts.csv`, column `category`)
- **Total rows:** 101 (0 empty labels)
| Class | Current Rows | Eval Status (<10 excluded from macro-F1) | Target (min 15) | Gap |
|---|---:|---|---:|---:|
| `promotional` | 36 | Included | 15+ | 0 |
| `educational` | 33 | Included | 15+ | 0 |
| `entertainment` | 18 | Included | 15+ | 0 |
| `opinion_review` | 9 | **Too few rows (n=9)** | 15+ | +6 |
| `personal_story` | 5 | **Too few rows (n=5)** | 15+ | +10 |

- **Headline macro-F1** is currently computed **only over**: `promotional`, `educational`, `entertainment` (3 of 5 classes).

### 3. Format (`data/gold/real_posts.csv`, column `format`)
- **Total rows:** 101 (1 empty label ignored -> 100 labelled)
| Class | Current Rows | Eval Status (<10 excluded from macro-F1) | Target (min 15) | Gap |
|---|---:|---|---:|---:|
| `other` | 49 (49%) | Included | 15+ | 0 (**over-represented**) |
| `tutorial` | 19 | Included | 15+ | 0 |
| `demonstration` | 14 | Included | 15+ | +1 |
| `vlog_storytelling` | 6 | **Too few rows (n=6)** | 15+ | +9 |
| `talking_head_review` | 4 | **Too few rows (n=4)** | 15+ | +11 |
| `unboxing` | 3 | **Too few rows (n=3)** | 15+ | +12 |
| `comparison` | 3 | **Too few rows (n=3)** | 15+ | +12 |
| `reaction` | 2 | **Too few rows (n=2)** | 15+ | +13 |

- **Headline macro-F1** is currently computed **only over**: `other`, `tutorial`, `demonstration` (3 of 8 classes).
- **Empty labels ignored:** 1 row in `real_posts.csv` has an empty `format` field.

### 4. Hook (`data/gold/real_hooks.csv`, column `hook_type`)
- **Total rows:** 100 (0 empty labels)
| Class | Current Rows | Eval Status (<10 excluded from macro-F1) | Target (min 15) | Gap |
|---|---:|---|---:|---:|
| `other` | 50 (50%) | Included | 15+ | 0 (**over-represented**) |
| `bold_claim` | 16 | Included | 15+ | 0 |
| `how_to` | 11 | Included | 15+ | +4 |
| `question` | 10 | Included | 15+ | +5 |
| `story` | 9 | **Too few rows (n=9)** | 15+ | +6 |
| `curiosity_teaser` | 3 | **Too few rows (n=3)** | 15+ | +12 |
| `list_number` | 1 | **Too few rows (n=1)** | 15+ | +14 |

- **Headline macro-F1** is currently computed **only over**: `other`, `bold_claim`, `how_to`, `question` (4 of 7 classes).

## Broad Classes & Merge/Split Proposals (for Human Decision)

1. **`format = "other"` (49% of real_posts.csv)**
   - **Why it is too broad:** Nearly half of all real posts fall into `other` (many are likely static product showcases, link-in-bio promos, outfit checks, or hashtag-only captions).
   - **Proposal A (Split):** Consider adding `showcase_promo` (product/offer announcement) and `lifestyle_photo` (non-tutorial visual posts), keeping `other` strictly for uncategorizable/ambiguous posts.
   - **Proposal B (Merge rare formats):** `unboxing` (3), `comparison` (3), `reaction` (2), `talking_head_review` (4) could be merged into a single `review_and_reaction` class (n=12) until more real posts are labelled.

2. **`hook = "other"` (50% of real_hooks.csv)**
   - **Why it is too broad:** Half of real captions start with emojis/hashtags, direct CTA ("Comment LINK", "Link in bio"), or foreign-language lines.
   - **Proposal A (Split):** Add a `cta_promo` hook class (captures "Comment X for link", "Link in bio", "DM for price") and optionally `no_hook_caption` (hashtag-only/emoji-only).
   - **Proposal B (Merge rare hooks):** `curiosity_teaser` (3) and `list_number` (1) lack statistical power for evaluation. Consider targeted sampling via the review queue to reach n>=15 each, or temporarily merging `curiosity_teaser` into `bold_claim` / `question` during v1 evaluation.

3. **`category` rare classes**
   - `opinion_review` (9) and `personal_story` (5) are close to threshold. Collect +6 `opinion_review` and +10 `personal_story` real posts via the review queue before merging.

4. **`real_comments.csv` column alignment**
   - Needs human inspection: existing 3 rows have `language`, `comment`, `sentiment` shifted. Collect real Instagram comments only when `COLLECT_COMMENTS=true` (separate budget cap).

## Next Labelling Targets (Minimum 15 Rows per Class)
- `sentiment`: 15+ each of `positive`, `neutral`, `negative` (and >= 100 total real comments)
- `category`: +6 `opinion_review`, +10 `personal_story`
- `format`: +9 `vlog_storytelling`, +11 `talking_head_review`, +12 `unboxing`, +12 `comparison`, +13 `reaction`, +1 `demonstration`
- `hook`: +6 `story`, +12 `curiosity_teaser`, +14 `list_number`, +4 `how_to`, +5 `question`
