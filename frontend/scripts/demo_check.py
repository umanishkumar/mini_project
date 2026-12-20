"""Demo readiness check: verifies keys, trained models, domain post counts, newest post age, and last collection time."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))

# Load .env safely without printing values
env_path = ROOT / ".env"
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

from domains import load_domains  # noqa: E402
from guardrails.guard_model import MODEL_PATH as GUARD_MODEL_PATH  # noqa: E402
from ml.classifiers import CATEGORY_MODEL_PATH, FORMAT_MODEL_PATH, SENTIMENT_MODEL_PATH  # noqa: E402
from storage.store import store  # noqa: E402


def run_demo_check(max_age_hours: float = 24.0) -> tuple[bool, list[str], dict]:
    reasons: list[str] = []

    keys = {
        "GROQ_API_KEY": bool(os.environ.get("GROQ_API_KEY", "").strip()),
        "APIFY_API_TOKEN": bool(os.environ.get("APIFY_API_TOKEN", "").strip()),
    }
    for k, ok in keys.items():
        if not ok:
            reasons.append(f"Missing required env key: {k}")

    hook_model_path = ROOT / "brandpulse" / "ml" / "artifacts" / "hook_v1.0.0.joblib"
    models = {
        "guard": GUARD_MODEL_PATH.exists(),
        "sentiment": SENTIMENT_MODEL_PATH.exists(),
        "category": CATEGORY_MODEL_PATH.exists(),
        "format": FORMAT_MODEL_PATH.exists(),
        "hook": hook_model_path.exists(),
    }
    for m, ok in models.items():
        if not ok:
            reasons.append(f"Missing model artifact: {m}")

    domains = list(load_domains().keys())
    posts = store.find("processed_posts", limit=0)
    counts_per_domain = {d: 0 for d in domains}
    timestamps: list[datetime] = []

    for p in posts:
        d = p.get("domain") or "other"
        counts_per_domain[d] = counts_per_domain.get(d, 0) + 1
        ts_str = p.get("collected_at") or p.get("published_at")
        if ts_str:
            try:
                dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                timestamps.append(dt)
            except Exception:
                pass

    if len(posts) == 0:
        reasons.append("No processed posts in database (run collector / live_trace first).")

    newest_dt = max(timestamps) if timestamps else None
    age_hours = (
        round((datetime.now(timezone.utc) - newest_dt).total_seconds() / 3600.0, 2)
        if newest_dt
        else None
    )
    if age_hours is None:
        reasons.append("No collection timestamp found.")
    elif age_hours > max_age_hours:
        reasons.append(f"Newest post is {age_hours}h old (> {max_age_hours}h); refresh before demo.")

    ready = len(reasons) == 0
    summary = {
        "status": "READY" if ready else "NOT READY",
        "keys_present": keys,
        "models_present": models,
        "storage_backend": store.backend_name,
        "total_processed_posts": len(posts),
        "counts_per_domain": counts_per_domain,
        "last_collection_time": newest_dt.isoformat() if newest_dt else None,
        "newest_post_age_hours": age_hours,
        "reasons": reasons,
    }
    return ready, reasons, summary


def main() -> int:
    ready, reasons, summary = run_demo_check()
    print(f"=== BrandPulse Demo Check: {summary['status']} ===")
    print(f"Storage Backend   : {summary['storage_backend']}")
    print(f"Keys Present      : {summary['keys_present']}")
    print(f"Models Present    : {summary['models_present']}")
    print(f"Total Posts       : {summary['total_processed_posts']}")
    print(f"Counts per Domain : {summary['counts_per_domain']}")
    print(f"Last Collection   : {summary['last_collection_time']}")
    print(f"Newest Post Age   : {summary['newest_post_age_hours']}h")
    if reasons:
        print("Reasons:")
        for r in reasons:
            print(f"  - {r}")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
