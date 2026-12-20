"""Lightweight local customer authentication (Sign Up / Sign In) with brand_id & unified store."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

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


def signup_user(payload: SignupRequest) -> dict:
    key = payload.email_or_username.strip().lower()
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


def login_user(payload: LoginRequest) -> dict:
    key = payload.email_or_username.strip().lower()
    user = store.find_one("users", {"username_key": key})
    if not user:
        users = _load_users()
        user = users.get(key)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid username/email or password.")
    _, check_hash = _hash_password(payload.password, salt=user["salt"])
    if not secrets.compare_digest(check_hash, user["password_hash"]):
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
