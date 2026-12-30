# Paused Features & Dependency Audit

By default, secondary features are paused (hidden, **not deleted**) so BrandPulse focuses on the single core story:

`1 Collect -> 2 Clean -> 3 Classify -> 4 Find trends -> 5 Generate ideas`

## Feature Flags
- **Backend:** `PAUSED_FEATURES_ENABLED=false` (default `false`). When `false`, paused routers are not registered on FastAPI (they do not appear in `/openapi.json`).
- **Frontend:** `VITE_ENABLE_PAUSED=false` (default `false`). When `false`, paused nav items and pages are not rendered and their components are lazy-imported behind the flag so Vite excludes them from the main bundle.

## Paused Features & How to Re-Enable Each

| Feature | Backend | Frontend | How to Re-Enable |
|---|---|---|---|
| Competitor discovery | `paused_router` in `brandpulse/phase2_routes.py` (`/api/competitors/*`) | `CompetitorsPage.jsx` (nav id 7) | Set `PAUSED_FEATURES_ENABLED=true` and `VITE_ENABLE_PAUSED=true` |
| Preference & learned-weights panels | `paused_router` in `brandpulse/phase2_routes.py` (`/api/preferences/*`, `/api/model/weights`, `/api/feedback`, `/api/evaluation/replay`) | Preference/weight UI controls | Same flags |
| Opportunity map & Intelligence radar | `intelligence_router` in `brandpulse/intelligence.py` | `IntelligenceRadar.jsx` | Same flags |
| Direct Script Studio | N/A (client-driven; Creator Studio from an idea stays active) | `DirectScriptStudio.jsx` (nav id 5 & Script-Only toggle) | Set `VITE_ENABLE_PAUSED=true` |
| Video Studio | N/A (video endpoint disabled) | `VideoStudio.jsx` (step 4) | Set `VITE_ENABLE_PAUSED=true` |
| Synthetic-ratio experiment | `scripts/synthetic_ratio_experiment.py` | Shown only if results file exists | Run script manually or enable flag |
| Reddit source | `RedditDataSource` in `brandpulse/collector.py` | N/A | Set `PAUSED_FEATURES_ENABLED=true` |
| Legacy `worker.py` | Replaced by `brandpulse/live_pipeline.py` | N/A | Keep running `live_pipeline.py`; `worker.py` retained for compat |

## Dependency Audit (Before Pausing)
- `brandpulse/api.py` `get_trends` and `generate_ideas`: work with an empty competitor list (`competitors=[]`) and default ranking (no learned weights).
- `brandpulse/creator_studio/brief.py` imports `ml.preferences.get_preferences` internally -> **kept** internal module intact; only public `/api/preferences/*` routes are paused.
- `brandpulse/creator_studio/routes.py` imports `ml.preferences.record_preference_signal` and `ml.weights.record_feedback` internally -> **kept** internal modules intact.
- `brandpulse/live_pipeline.py` imports `worker._save_worker_status` for compatibility -> **kept** `worker.py` file intact; pipeline writes `live_pipeline_state.json` as primary state.
- `brandpulse/intelligence.py`: paused only by skipping `app.include_router(intelligence_router)` when `PAUSED_FEATURES_ENABLED=false`. No core module imports `intelligence.py`.
- `brandpulse/phase2_routes.py` `/api/data/status`: checks `paused_features_enabled()` before loading legacy `worker.get_worker_status()`.

## Re-Running Tests for Paused Features
```bash
# Default (paused skipped with reason "paused feature"):
pytest -q

# Include paused features:
PAUSED_FEATURES_ENABLED=true pytest -q
```
