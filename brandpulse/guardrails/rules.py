"""Layer 2: Deterministic input rules and per-IP rate limiting."""

from __future__ import annotations

import re
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Optional

from .policy import check_policy_text
from .schemas import normalize_text

_REPEATED_CHAR_RE = re.compile(r"(.)\1{5,}")
_KEYBOARD_MASH_RE = re.compile(
    r"(?:asdfgh|qwertyui|zxcvbn|qazwsx|plmokn|hjkl;)", re.IGNORECASE
)
_VOWELS = set("aeiouAEIOU")


@dataclass
class RuleResult:
    passed: bool
    code: Optional[str] = None
    field: Optional[str] = None
    message: Optional[str] = None
    hint: Optional[str] = None


def is_gibberish(text: str, check_vowel_ratio: bool = True) -> bool:
    """Detect obvious keyboard mash, repeated characters, or symbol-heavy nonsense."""
    if not text:
        return False

    if _REPEATED_CHAR_RE.search(text):
        return True

    if _KEYBOARD_MASH_RE.search(text):
        return True

    stripped = re.sub(r"\s+", "", text)
    if len(stripped) < 8:
        return False

    alnum_count = sum(ch.isalnum() for ch in stripped)
    if alnum_count / len(stripped) < 0.4:
        return True

    if check_vowel_ratio:
        letters = [ch for ch in stripped if ch.isalpha()]
        if len(letters) >= 12:
            vowel_ratio = sum(ch in _VOWELS for ch in letters) / len(letters)
            if vowel_ratio < 0.12:
                return True

        # Long consonant-only tokens (>= 9 consonants in a row)
        if re.search(r"[bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ]{9,}", text):
            return True

    return False


def check_text_rules(
    text: str,
    field: str = "input",
    min_len: int = 1,
    max_len: int = 5000,
    check_gibberish: bool = True,
    check_vowel_ratio: bool = True,
) -> RuleResult:
    """Run Layer 2 deterministic checks on a single text field."""
    cleaned = normalize_text(text)

    if len(cleaned) < min_len:
        return RuleResult(
            passed=False,
            code="EMPTY_OR_TOO_SHORT",
            field=field,
            message=f"'{field}' is too short (minimum {min_len} characters).",
            hint=f"Provide at least {min_len} meaningful characters for {field}.",
        )

    if len(cleaned) > max_len:
        return RuleResult(
            passed=False,
            code="TOO_LONG",
            field=field,
            message=f"'{field}' exceeds the maximum length of {max_len} characters.",
            hint=f"Shorten {field} to {max_len} characters or fewer.",
        )

    # Policy check (PROMPT_INJECTION, PII, PROFANITY_OR_ABUSE, HATE, SEXUAL, etc.)
    is_safe, code, message, hint = check_policy_text(cleaned)
    if not is_safe:
        return RuleResult(
            passed=False,
            code=code,
            field=field,
            message=message,
            hint=hint,
        )

    if check_gibberish and is_gibberish(cleaned, check_vowel_ratio=check_vowel_ratio):
        return RuleResult(
            passed=False,
            code="GIBBERISH",
            field=field,
            message=f"'{field}' looks like random characters or keyboard mash.",
            hint=f"Enter clear, readable words describing your {field}.",
        )

    return RuleResult(passed=True)


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP sliding-window rate limiter."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client_ip: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits[client_ip]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - q[0])))
                return False, retry_after
            q.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


# Default rate limiter: 60 requests per 60s per IP (configurable in tests).
rate_limiter = SlidingWindowRateLimiter(max_requests=60, window_seconds=60)
