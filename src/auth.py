"""Synthetic demo authentication, salted password hashing, and HMAC-signed session tokens.

Uses only Python standard library primitives so it works identically locally and on Vercel serverless.
All default accounts are synthetic demo credentials for this academic health-literacy prototype.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Literal


Role = Literal["user", "admin"]
SESSION_COOKIE_NAME = "hl_session"
SESSION_TTL_SECONDS = 8 * 60 * 60  # 8 hours


@dataclass(frozen=True)
class DemoAccount:
    username: str
    display_name: str
    role: Role
    password_hash: str


@dataclass(frozen=True)
class SessionUser:
    username: str
    display_name: str
    role: Role
    exp: int


def _hash_password(password: str, salt: str | None = None) -> str:
    salt_val = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_val.encode("utf-8"),
        120_000,
    ).hex()
    return f"{salt_val}${digest}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_val, expected_digest = stored_hash.split("$", 1)
    except ValueError:
        return False
    candidate_digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_val.encode("utf-8"),
        120_000,
    ).hex()
    return hmac.compare_digest(candidate_digest, expected_digest)


def _get_signing_secret() -> bytes:
    configured = os.getenv("AUTH_SECRET", "").strip()
    if configured:
        return configured.encode("utf-8")
    # Stable fallback secret for synthetic academic demo when AUTH_SECRET is not set
    return hashlib.sha256(b"healthcare-literature-assistant-demo-session-key").digest()


def _get_accounts() -> dict[str, DemoAccount]:
    user_pw = os.getenv("DEMO_USER_PASSWORD", "").strip() or "HealthDemo2026!"
    admin_pw = os.getenv("DEMO_ADMIN_PASSWORD", "").strip() or "AdminReview2026!"
    return {
        "learner": DemoAccount(
            username="learner",
            display_name="Health Literacy Learner (Demo)",
            role="user",
            password_hash=_hash_password(user_pw),
        ),
        "admin": DemoAccount(
            username="admin",
            display_name="Health Educator Admin (Demo)",
            role="admin",
            password_hash=_hash_password(admin_pw),
        ),
    }


def authenticate_user(
    username: str,
    password: str,
    required_role: Role | None = None,
) -> tuple[SessionUser | None, str]:
    """Authenticate credentials and enforce optional role restriction."""
    clean_user = (username or "").strip().lower()
    if not clean_user or not password:
        return None, "Username and password are required."

    account = _get_accounts().get(clean_user)
    if account is None or not _verify_password(password, account.password_hash):
        return None, "Invalid username or password."

    if required_role == "admin" and account.role != "admin":
        return None, "Admin privileges are required to sign in on the Admin Login page."

    session = SessionUser(
        username=account.username,
        display_name=account.display_name,
        role=account.role,
        exp=int(time.time()) + SESSION_TTL_SECONDS,
    )
    return session, ""


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    pad_len = (-len(encoded)) % 4
    return base64.urlsafe_b64decode(encoded + ("=" * pad_len))


def create_session_token(session: SessionUser) -> str:
    payload = json.dumps(
        {
            "username": session.username,
            "display_name": session.display_name,
            "role": session.role,
            "exp": session.exp,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    payload_b64 = _b64url_encode(payload)
    sig = hmac.new(_get_signing_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64url_encode(sig)}"


def verify_session_token(token: str | None) -> SessionUser | None:
    if not token or "." not in token:
        return None
    try:
        payload_b64, sig_b64 = token.split(".", 1)
        expected_sig = hmac.new(_get_signing_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest()
        provided_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            return None
        data = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if int(data.get("exp", 0)) < int(time.time()):
            return None
        role = data.get("role")
        if role not in ("user", "admin"):
            return None
        return SessionUser(
            username=str(data["username"]),
            display_name=str(data["display_name"]),
            role=role,
            exp=int(data["exp"]),
        )
    except Exception:
        return None
