# Open Questions

Items noticed during the focused rebuild that need human confirmation (not guessed):

1. **`data/gold/real_comments.csv` column misalignment**
   - All 3 existing rows have shifted columns: `language` holds comment text (e.g. `"Great product!"`), `comment` holds `"positive"`, and `sentiment` holds `"admin"`.
   - Rule 4 forbids editing existing rows in `data/gold/*.csv`. Please confirm whether those 3 rows should be corrected or replaced once real Instagram comments are collected with `COLLECT_COMMENTS=true`.

2. **Gold set class definitions (`format="other"` at 49%, `hook="other"` at 50%)**
   - See `docs/GOLD_SET_PLAN.md` for merge/split proposals. Please decide whether to split out `showcase_promo` / `cta_promo` or merge rare classes (`unboxing`, `comparison`, `reaction`, `talking_head_review`). No classes were merged automatically.

3. **Real Instagram comment collection actor & budget cap**
   - `COLLECT_COMMENTS` defaults to `false` with a separate small budget cap (`APIFY_COMMENTS_CAP_USD`, default `$0.50`). Please confirm the exact Apify actor/input schema you prefer for fetching Instagram post comments before enabling `COLLECT_COMMENTS=true`.

4. **Groq free-tier limits confirmation**
   - Current defaults use conservative values reported for `openai/gpt-oss-120b` free tier (RPM=10, TPM=8000, RPD=100, TPD=200000, env-overridable via `GROQ_FREE_RPM`, `GROQ_FREE_RPD`, `GROQ_FREE_TPM`, `GROQ_MIN_INTERVAL_SEC`). Please confirm your live account limits at https://console.groq.com/settings/limits and override env vars if your plan differs.

5. **Direct Script Studio vs Creator Studio**
   - Creator Studio (`CreatorStudioPanel.jsx`, `/api/studio/*`, generating a script from an idea) is kept active as required. Direct Script Studio (`DirectScriptStudio.jsx`, standalone script-only mode) is paused behind `VITE_ENABLE_PAUSED`.
