"""Audit logging for guardrail rejections (never logs raw user text)."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger("brandpulse.guardrails.audit")

AUDIT_FILE = Path(__file__).parent / "audit.jsonl"
_LOCK = threading.Lock()


def hash_ip(ip: str) -> str:
    """One-way SHA-256 hash of client IP for privacy-preserving audit logs."""
    return hashlib.sha256((ip or "unknown").encode("utf-8")).hexdigest()[:16]


def log_rejection(
    code: str,
    field: str,
    confidence: Optional[float],
    client_ip: str,
    endpoint: str = "",
) -> None:
    """Append a structured rejection record to guardrails/audit.jsonl (never raw text)."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "code": code,
        "field": field,
        "confidence": confidence,
        "hashed_ip": hash_ip(client_ip),
        "endpoint": endpoint,
    }
    try:
        AUDIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK:
            with AUDIT_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
    except Exception as exc:
        logger.warning("Failed to write guardrail audit log: %s", exc)
