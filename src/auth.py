"""Synthetic demo authentication, new-user registration, salted hashing, and signed sessions.

Uses Python standard library primitives + CSV/memory storage so it works locally and on Vercel.
All accounts are for this academic health-literacy prototype; never store private/patient data.
"""

from __future__ import annotations

import base64
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import tempfile
import time
from typing import Literal


Role = Literal["user", "admin"]
SESSION_COOKIE_NAME = "hl_session"
SESSION_TTL_SECONDS = 8 * 60 * 60  # 8 hours

_USERNAME_RE = re.compile(r"^[a-z0-9_.-]{3,24}$")
_BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_USERS_CSV = _BASE_DIR / "data" / "users.csv"
_USER_COLUMNS = ["username", "display_name", "role", "password_hash", "created_at_utc"]


@dataclass(frozen=True)
class DemoAccount:
    username: str
    display_name: str
    role: Role
    password_hash: str
    created_at_utc: str = "built-in"


@dataclass(frozen=True)
class SessionUser:
    username: str
    display_name: str
    role: Role
    exp: int


_MEMORY_REGISTERED_USERS: dict[str, DemoAccount] = {}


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
    return hashlib.sha256(b"healthcare-literature-assistant-demo-session-key").digest()


def _resolve_users_path(users_csv_path: str | Path | None = None) -> Path:
    if os.getenv("VERCEL"):
        return Path(tempfile.gettempdir()) / "healthcare_assistant_users.csv"
    path = Path(users_csv_path) if users_csv_path else DEFAULT_USERS_CSV
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    except OSError:
        return Path(tempfile.gettempdir()) / "healthcare_assistant_users.csv"


def _builtin_accounts() -> dict[str, DemoAccount]:
    user_pw = os.getenv("DEMO_USER_PASSWORD", "").strip() or "HealthDemo2026!"
    admin_pw = os.getenv("DEMO_ADMIN_PASSWORD", "").strip() or "AdminReview2026!"
    return {
        "learner": DemoAccount(
            username="learner",
            display_name="Health Literacy Learner (Demo)",
            role="user",
            password_hash=_hash_password(user_pw),
            created_at_utc="built-in",
        ),
        "admin": DemoAccount(
            username="admin",
            display_name="Health Educator Admin (Demo)",
            role="admin",
            password_hash=_hash_password(admin_pw),
            created_at_utc="built-in",
        ),
    }


def _load_registered_accounts(users_csv_path: str | Path | None = None) -> dict[str, DemoAccount]:
    accounts = dict(_MEMORY_REGISTERED_USERS)
    path = _resolve_users_path(users_csv_path)
    if path.exists():
        try:
            with path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    uname = str(row.get("username", "")).strip().lower()
                    if not uname:
                        continue
                    accounts[uname] = DemoAccount(
                        username=uname,
                        display_name=str(row.get("display_name", uname)).strip(),
                        role="user",
                        password_hash=str(row.get("password_hash", "")),
                        created_at_utc=str(row.get("created_at_utc", "")),
                    )
        except OSError:
            pass
    return accounts


def _get_all_accounts(users_csv_path: str | Path | None = None) -> dict[str, DemoAccount]:
    merged = _load_registered_accounts(users_csv_path)
    # Built-in demo & admin accounts always take precedence
    merged.update(_builtin_accounts())
    return merged


def register_user(
    username: str,
    display_name: str,
    password: str,
    users_csv_path: str | Path | None = None,
) -> tuple[SessionUser | None, str]:
    """Create a new learner (`user` role) account and return an active SessionUser."""
    clean_user = (username or "").strip().lower()
    clean_name = (display_name or "").strip()

    if not _USERNAME_RE.match(clean_user):
        return None, "Username must be 3-24 characters using lowercase letters, numbers, '.', '_', or '-'."
    if clean_user in {"learner", "admin", "root", "administrator"}:
        return None, "That username is reserved. Please choose another username."
    if len(clean_name) < 2 or len(clean_name) > 50:
        return None, "Display name must be between 2 and 50 characters."
    if len(password or "") < 8:
        return None, "Password must be at least 8 characters long."

    existing = _get_all_accounts(users_csv_path)
    if clean_user in existing:
        return None, "An account with that username already exists."

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    account = DemoAccount(
        username=clean_user,
        display_name=clean_name,
        role="user",
        password_hash=_hash_password(password),
        created_at_utc=created_at,
    )
    _MEMORY_REGISTERED_USERS[clean_user] = account

    # Persist to CSV when writable
    reg_accounts = _load_registered_accounts(users_csv_path)
    reg_accounts[clean_user] = account
    path = _resolve_users_path(users_csv_path)
    try:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=_USER_COLUMNS)
            writer.writeheader()
            for acc in reg_accounts.values():
                writer.writerow(
                    {
                        "username": acc.username,
                        "display_name": acc.display_name,
                        "role": acc.role,
                        "password_hash": acc.password_hash,
                        "created_at_utc": acc.created_at_utc,
                    }
                )
    except OSError:
        pass

    session = SessionUser(
        username=account.username,
        display_name=account.display_name,
        role="user",
        exp=int(time.time()) + SESSION_TTL_SECONDS,
    )
    return session, ""


def list_safe_users(users_csv_path: str | Path | None = None) -> list[dict[str, str]]:
    """Return non-sensitive user metadata (never password hashes) for the Admin Console."""
    accounts = _get_all_accounts(users_csv_path)
    return [
        {
            "username": acc.username,
            "display_name": acc.display_name,
            "role": acc.role,
            "created_at_utc": acc.created_at_utc,
        }
        for acc in accounts.values()
    ]


def authenticate_user(
    username: str,
    password: str,
    required_role: Role | None = None,
    users_csv_path: str | Path | None = None,
) -> tuple[SessionUser | None, str]:
    """Authenticate credentials and enforce optional role restriction."""
    clean_user = (username or "").strip().lower()
    if not clean_user or not password:
        return None, "Username and password are required."

    account = _get_all_accounts(users_csv_path).get(clean_user)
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
