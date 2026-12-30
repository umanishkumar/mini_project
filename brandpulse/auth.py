"""Lightweight local customer authentication (Sign Up / Sign In) with brand_id & unified store."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

_PKG_DIR = Path(__file__).resolve().parent
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

from fastapi import Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from storage.store import store

USERS_FILE = (
    Path(os.environ["BRANDPULSE_DATA_DIR"]) / "users.json"
    if os.environ.get("BRANDPULSE_DATA_DIR")
    else Path(__file__).parent / "users.json"
)


def _users_file() -> Path:
    if os.environ.get("BRANDPULSE_DATA_DIR"):
        return Path(os.environ["BRANDPULSE_DATA_DIR"]) / "auth_users.json"
    return USERS_FILE
_LOCK = threading.Lock()
_DEFAULT_JWT_SECRET = "brandpulse-dev-jwt-secret-change-in-prod"
_TOKEN_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days
_AUTH_FAIL_WINDOW_SEC = 15 * 60
_AUTH_FAIL_MAX = 5
_AUTH_FAIL_IP_MAX = 25
_AUTH_FAIL_BY_ACCOUNT_IP: dict[str, list[float]] = {}
_AUTH_FAIL_BY_IP: dict[str, list[float]] = {}


def _auth_fail_window_sec() -> int:
    try:
        return max(60, int(os.environ.get("AUTH_LOCKOUT_WINDOW_SEC", str(_AUTH_FAIL_WINDOW_SEC))))
    except ValueError:
        return _AUTH_FAIL_WINDOW_SEC


def _auth_fail_account_ip_max() -> int:
    try:
        return max(1, int(os.environ.get("AUTH_LOCKOUT_ACCOUNT_IP_MAX", str(_AUTH_FAIL_MAX))))
    except ValueError:
        return _AUTH_FAIL_MAX


def _auth_fail_ip_max() -> int:
    try:
        return max(1, int(os.environ.get("AUTH_LOCKOUT_IP_MAX", str(_AUTH_FAIL_IP_MAX))))
    except ValueError:
        return _AUTH_FAIL_IP_MAX


def extract_client_ip(request: Request) -> str:
    """Return client IP; trust X-Forwarded-For only when TRUSTED_PROXY=true."""
    trusted = os.environ.get("TRUSTED_PROXY", "").strip().lower() in {"1", "true", "yes"}
    if trusted:
        xff = request.headers.get("x-forwarded-for", "").strip()
        if xff:
            return xff.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _prune_and_check(bucket: dict[str, list[float]], key: str, now: float, limit: int, window: int) -> bool:
    cutoff = now - window
    ts_list = [t for t in bucket.get(key, []) if t > cutoff]
    bucket[key] = ts_list
    return len(ts_list) >= limit


def _acct_ip_key(account_key: str, client_ip: str) -> str:
    acct = (account_key or "").strip().lower()
    ip = (client_ip or "unknown").strip()
    return f"{acct}|{ip}"


def check_auth_rate_limit(account_key: str, client_ip: str) -> None:
    now = time.time()
    window = _auth_fail_window_sec()
    acct_ip_limit = _auth_fail_account_ip_max()
    ip_limit = _auth_fail_ip_max()
    acct = (account_key or "").strip().lower()
    ip = (client_ip or "unknown").strip()
    with _LOCK:
        acct_ip_blocked = bool(acct) and _prune_and_check(
            _AUTH_FAIL_BY_ACCOUNT_IP, _acct_ip_key(acct, ip), now, acct_ip_limit, window
        )
        ip_blocked = _prune_and_check(_AUTH_FAIL_BY_IP, ip, now, ip_limit, window)
    if acct_ip_blocked or ip_blocked:
        mins = max(1, window // 60)
        raise HTTPException(
            status_code=429,
            detail=f"Too many failed authentication attempts. Try again in {mins} minutes.",
        )


def record_auth_failure(account_key: str, client_ip: str) -> None:
    now = time.time()
    acct = (account_key or "").strip().lower()
    ip = (client_ip or "unknown").strip()
    with _LOCK:
        _AUTH_FAIL_BY_IP.setdefault(ip, []).append(now)
        if acct:
            _AUTH_FAIL_BY_ACCOUNT_IP.setdefault(_acct_ip_key(acct, ip), []).append(now)


def reset_auth_rate_limits() -> None:
    with _LOCK:
        _AUTH_FAIL_BY_IP.clear()
        _AUTH_FAIL_BY_ACCOUNT_IP.clear()


def is_auth_required() -> bool:
    return os.environ.get("AUTH_REQUIRED", "true").strip().lower() not in {"0", "false", "no", "off"}


def is_admin_email(email_or_username: str) -> bool:
    raw = os.environ.get("ADMIN_EMAILS", "")
    admins = {item.strip().lower() for item in raw.split(",") if item.strip()}
    return (email_or_username or "").strip().lower() in admins


def _jwt_secret() -> bytes:
    secret = os.environ.get("JWT_SECRET", "").strip()
    if secret:
        return secret.encode("utf-8")
    env = os.environ.get("BRANDPULSE_ENV", "").strip().lower()
    if env in {"production", "prod"}:
        raise RuntimeError("JWT_SECRET must be set when BRANDPULSE_ENV is production.")
    return _DEFAULT_JWT_SECRET.encode("utf-8")


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(s: str) -> bytes:
    pad = "=" * ((4 - len(s) % 4) % 4)
    return base64.urlsafe_b64decode(s + pad)


def create_access_token(
    username_key: str,
    brand_id: str,
    brand_name: str,
    email_or_username: str,
    is_admin: bool = False,
    ttl_seconds: int = _TOKEN_TTL_SECONDS,
) -> str:
    now = int(time.time())
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    payload = _b64url_encode(
        json.dumps(
            {
                "sub": username_key,
                "brand_id": brand_id,
                "brand_name": brand_name,
                "email_or_username": email_or_username,
                "is_admin": bool(is_admin),
                "iat": now,
                "exp": now + ttl_seconds,
            },
            separators=(",", ":"),
        ).encode("utf-8")
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = _b64url_encode(hmac.new(_jwt_secret(), signing_input, hashlib.sha256).digest())
    return f"{header}.{payload}.{sig}"


def decode_access_token(token: str) -> dict[str, Any]:
    try:
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("Malformed JWT")
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = _b64url_encode(hmac.new(_jwt_secret(), signing_input, hashlib.sha256).digest())
        if not hmac.compare_digest(sig_b64, expected_sig):
            raise ValueError("Invalid signature")
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            raise ValueError("Token expired")
        return payload
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Invalid or expired token: {exc}") from exc


def get_current_user(request: Request) -> Optional[dict[str, Any]]:
    if not is_auth_required():
        return None
    auth_header = request.headers.get("Authorization", "").strip()
    if not auth_header.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Authentication required (Bearer token missing).")
    token = auth_header[7:].strip()
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required (empty token).")
    return decode_access_token(token)


def assert_brand_ownership(current_user: Optional[dict[str, Any]], target_brand_id: Optional[str]) -> Optional[str]:
    if current_user is None:
        return target_brand_id
    user_brand_id = current_user.get("brand_id")
    if target_brand_id and target_brand_id != user_brand_id:
        raise HTTPException(
            status_code=403,
            detail="Forbidden: you may only read or write your own brand's data.",
        )
    return user_brand_id


def require_admin(current_user: Optional[dict[str, Any]] = Depends(get_current_user)) -> Optional[dict[str, Any]]:
    if current_user is None:
        return None
    if not bool(current_user.get("is_admin")):
        raise HTTPException(
            status_code=403,
            detail="Forbidden: admin access required.",
        )
    return current_user


def make_brand_id(brand_name: str, username: str = "") -> str:
    """Create a deterministic, URL-safe brand_id for a brand/account."""
    slug = re.sub(r"[^a-z0-9]+", "-", (brand_name or "brand").lower()).strip("-")[:24] or "brand"
    digest = hashlib.sha256(f"{slug}:{username.strip().lower()}".encode("utf-8")).hexdigest()[:8]
    return f"brand_{slug}_{digest}"


class SignupRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    email_or_username: str = Field(..., min_length=3, max_length=80)
    password: str = Field(..., min_length=8, max_length=100)
    brand_name: str = Field(..., min_length=2, max_length=60)

    @field_validator("password")
    @classmethod
    def _validate_password_strength(cls, v: str) -> str:
        if len(v) < 8 or not re.search(r"[A-Za-z]", v) or not re.search(r"\d", v):
            raise ValueError("Password must be at least 8 characters and include at least one letter and one digit.")
        return v


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    email_or_username: str = Field(..., min_length=3, max_length=80)
    password: str = Field(..., min_length=4, max_length=100)


def _hash_password(password: str, salt: Optional[str] = None) -> tuple[str, str]:
    salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return salt, dk.hex()


def _load_users() -> dict:
    path = _users_file()
    if not path.exists():
        return {}
    try:
        with _LOCK:
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_users(users: dict) -> None:
    path = _users_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        path.write_text(json.dumps(users, indent=2), encoding="utf-8")


def signup_user(payload: SignupRequest, client_ip: str = "unknown") -> dict:
    # Signup is never blocked by failed login lockouts.
    key = payload.email_or_username.strip().lower()
    if is_admin_email(key):
        raise HTTPException(status_code=403, detail="Signup is disabled for admin accounts.")
    existing_store = store.find_one("users", {"username_key": key})
    users = _load_users()
    if key in users or existing_store is not None:
        raise HTTPException(status_code=409, detail="Account already exists. Please Sign In.")

    salt, pw_hash = _hash_password(payload.password)
    brand_id = make_brand_id(payload.brand_name, key)
    record = {
        "username_key": key,
        "email_or_username": payload.email_or_username.strip(),
        "brand_name": payload.brand_name.strip(),
        "brand_id": brand_id,
        "salt": salt,
        "password_hash": pw_hash,
    }
    users[key] = record
    _save_users(users)
    store.upsert_one("users", {"username_key": key}, record)
    admin_flag = is_admin_email(key)
    token = create_access_token(
        username_key=key,
        brand_id=brand_id,
        brand_name=record["brand_name"],
        email_or_username=record["email_or_username"],
        is_admin=admin_flag,
    )
    return {
        "status": "signed_up",
        "email_or_username": record["email_or_username"],
        "brand_name": record["brand_name"],
        "brand_id": brand_id,
        "is_admin": admin_flag,
        "access_token": token,
        "token_type": "bearer",
    }


def login_user(payload: LoginRequest, client_ip: str = "unknown") -> dict:
    key = payload.email_or_username.strip().lower()
    check_auth_rate_limit(key, client_ip)
    user = store.find_one("users", {"username_key": key})
    if not user:
        users = _load_users()
        user = users.get(key)
    if not user:
        record_auth_failure(key, client_ip)
        raise HTTPException(status_code=401, detail="Invalid username/email or password.")
    _, check_hash = _hash_password(payload.password, salt=user["salt"])
    if not secrets.compare_digest(check_hash, user["password_hash"]):
        record_auth_failure(key, client_ip)
        raise HTTPException(status_code=401, detail="Invalid username/email or password.")

    brand_id = user.get("brand_id") or make_brand_id(user["brand_name"], key)
    admin_flag = is_admin_email(key)
    token = create_access_token(
        username_key=key,
        brand_id=brand_id,
        brand_name=user["brand_name"],
        email_or_username=user["email_or_username"],
        is_admin=admin_flag,
    )
    return {
        "status": "logged_in",
        "email_or_username": user["email_or_username"],
        "brand_name": user["brand_name"],
        "brand_id": brand_id,
        "is_admin": admin_flag,
        "access_token": token,
        "token_type": "bearer",
    }


def seed_admin_user(email: str, password: str, brand_name: str = "BrandPulse Admin") -> dict:
    """Create or update an admin account via CLI or env-seeded setup (never via public signup)."""
    key = email.strip().lower()
    if not key:
        raise ValueError("Admin email is required.")
    salt, pw_hash = _hash_password(password)
    brand_id = make_brand_id(brand_name, key)
    record = {
        "username_key": key,
        "email_or_username": email.strip(),
        "brand_name": brand_name.strip(),
        "brand_id": brand_id,
        "salt": salt,
        "password_hash": pw_hash,
        "is_admin": True,
    }
    users = _load_users()
    users[key] = record
    _save_users(users)
    store.upsert_one("users", {"username_key": key}, record)
    return {"status": "seeded", "email_or_username": record["email_or_username"], "brand_id": brand_id}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="BrandPulse Admin CLI")
    sub = parser.add_subparsers(dest="cmd")
    seed_p = sub.add_parser("seed-admin", help="Create or update an admin user")
    seed_p.add_argument("--email", required=True)
    seed_p.add_argument("--password", required=True)
    seed_p.add_argument("--brand-name", default="BrandPulse Admin")
    args = parser.parse_args()
    if args.cmd == "seed-admin":
        print(json.dumps(seed_admin_user(args.email, args.password, args.brand_name), indent=2))
    else:
        parser.print_help()
