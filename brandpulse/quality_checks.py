"""Per-stage Check 1 / Check 2 counter store and pass-rate tracker."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

_PKG_DIR = Path(__file__).resolve().parent
_LOCK = threading.Lock()

STAGES = (
    "stage1_collect",
    "stage2_clean",
    "stage3_classify",
    "stage4_trends",
    "stage5_ideas",
)


def _data_dir() -> Path:
    env_dir = os.environ.get("BRANDPULSE_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return _PKG_DIR / "data"


def get_checks_path() -> Path:
    return _data_dir() / "monitoring" / "stage_checks.json"


def get_quarantine_path(stage: str) -> Path:
    return _data_dir() / "quarantine" / f"{stage}_quarantine.jsonl"


def get_audit_sample_path(stage: str) -> Path:
    return _data_dir() / "monitoring" / f"{stage}_audit_sample.jsonl"


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _default_stage_entry() -> dict[str, Any]:
    return {
        "check1_passed": 0,
        "check1_failed": 0,
        "check2_passed": 0,
        "check2_failed": 0,
        "quarantined": 0,
        "suspicious_runs": 0,
        "fallback_count": 0,
        "disagreement_sampled": 0,
        "disagreement_count": 0,
        "last_updated_at": None,
        "last_reasons": [],
    }


def _load_all() -> dict[str, Any]:
    path = get_checks_path()
    if not path.exists():
        return {s: _default_stage_entry() for s in STAGES}
    try:
        with _LOCK:
            data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {s: _default_stage_entry() for s in STAGES}
        for s in STAGES:
            entry = data.setdefault(s, _default_stage_entry())
            for k, v in _default_stage_entry().items():
                entry.setdefault(k, v)
        return data
    except Exception:
        return {s: _default_stage_entry() for s in STAGES}


def _save_all(data: dict[str, Any]) -> None:
    path = get_checks_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def record_stage_checks(
    stage: str,
    check1_passed: int = 0,
    check1_failed: int = 0,
    check2_passed: int = 0,
    check2_failed: int = 0,
    quarantined: int = 0,
    suspicious_runs: int = 0,
    fallback_count: int = 0,
    disagreement_sampled: int = 0,
    disagreement_count: int = 0,
    reasons: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Increment counters for a pipeline stage and return the updated entry."""
    data = _load_all()
    entry = data.setdefault(stage, _default_stage_entry())
    entry["check1_passed"] = int(entry.get("check1_passed", 0)) + int(max(0, check1_passed))
    entry["check1_failed"] = int(entry.get("check1_failed", 0)) + int(max(0, check1_failed))
    entry["check2_passed"] = int(entry.get("check2_passed", 0)) + int(max(0, check2_passed))
    entry["check2_failed"] = int(entry.get("check2_failed", 0)) + int(max(0, check2_failed))
    entry["quarantined"] = int(entry.get("quarantined", 0)) + int(max(0, quarantined))
    entry["suspicious_runs"] = int(entry.get("suspicious_runs", 0)) + int(max(0, suspicious_runs))
    entry["fallback_count"] = int(entry.get("fallback_count", 0)) + int(max(0, fallback_count))
    entry["disagreement_sampled"] = int(entry.get("disagreement_sampled", 0)) + int(max(0, disagreement_sampled))
    entry["disagreement_count"] = int(entry.get("disagreement_count", 0)) + int(max(0, disagreement_count))
    entry["last_updated_at"] = datetime.now(timezone.utc).isoformat()
    if reasons:
        existing = list(entry.get("last_reasons") or [])
        existing.extend(str(r)[:200] for r in reasons if r)
        entry["last_reasons"] = existing[-10:]
    _save_all(data)
    return entry


def get_stage_check_summary() -> dict[str, Any]:
    """Return counters and pass rates (0-100%) per stage for /admin/pipeline."""
    data = _load_all()
    out: dict[str, Any] = {}
    for stage in STAGES:
        e = data.get(stage) or _default_stage_entry()
        c1_tot = int(e["check1_passed"]) + int(e["check1_failed"])
        c2_tot = int(e["check2_passed"]) + int(e["check2_failed"])
        c1_rate = round(100.0 * e["check1_passed"] / c1_tot, 1) if c1_tot > 0 else None
        c2_rate = round(100.0 * e["check2_passed"] / c2_tot, 1) if c2_tot > 0 else None
        dis_tot = int(e.get("disagreement_sampled", 0))
        dis_rate = round(100.0 * e.get("disagreement_count", 0) / dis_tot, 1) if dis_tot > 0 else None
        out[stage] = {
            **e,
            "check1_total": c1_tot,
            "check1_pass_rate_pct": c1_rate,
            "check2_total": c2_tot,
            "check2_pass_rate_pct": c2_rate,
            "disagreement_rate_pct": dis_rate,
        }
    return out
