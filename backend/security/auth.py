"""
Authentication utilities for IDS API.

Supports expiring HMAC-signed bearer tokens with roles, with optional fallback
to a static API token for backward compatibility.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class AuthContext:
    subject: str
    role: str
    expires_at: int
    jti: str = ""


_revoked_tokens: Dict[str, int] = {}
_revoked_lock = threading.Lock()
_LAST_PURGE_TS: int = 0
_PURGE_INTERVAL_S: int = 60


def _purge_expired_revocations(now: Optional[int] = None) -> None:
    ts = int(time.time()) if now is None else int(now)
    expired = [jti for jti, exp in _revoked_tokens.items() if exp <= ts]
    for jti in expired:
        _revoked_tokens.pop(jti, None)


def revoke_token_jti(jti: str, expires_at: int) -> None:
    if not jti:
        return
    with _revoked_lock:
        _purge_expired_revocations()
        _revoked_tokens[str(jti)] = int(expires_at)


def revoke_token(token: str, secret: str) -> bool:
    ctx = verify_token(token=token, secret=secret, static_token="")
    if ctx is None or not ctx.jti:
        return False
    revoke_token_jti(ctx.jti, ctx.expires_at)
    return True


def is_token_revoked(jti: str) -> bool:
    if not jti:
        return False
    global _LAST_PURGE_TS
    with _revoked_lock:
        now = int(time.time())
        if now - _LAST_PURGE_TS >= _PURGE_INTERVAL_S:
            _purge_expired_revocations(now)
            _LAST_PURGE_TS = now
        return jti in _revoked_tokens


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(txt: str) -> bytes:
    padded = txt + "=" * (-len(txt) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def issue_token(subject: str, role: str, ttl_seconds: int, secret: str) -> str:
    now = int(time.time())
    payload = {
        "sub": subject,
        "role": role,
        "iat": now,
        "exp": now + max(1, int(ttl_seconds)),
        "jti": uuid.uuid4().hex,
    }
    payload_json = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64url_encode(payload_json)
    signature = hmac.new(secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).digest()
    sig_b64 = _b64url_encode(signature)
    return f"v1.{payload_b64}.{sig_b64}"


def verify_token(
    token: str,
    secret: str,
    required_role: Optional[str] = None,
    static_token: str = "",
) -> Optional[AuthContext]:
    if static_token and hmac.compare_digest(token, static_token):
        # Static-token fallback for legacy clients.
        return AuthContext(subject="static-token", role="admin", expires_at=2**31 - 1, jti="static-token")

    parts = token.split(".")
    if len(parts) != 3 or parts[0] != "v1":
        return None

    payload_b64 = parts[1]
    sig_b64 = parts[2]

    expected_sig = hmac.new(secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).digest()
    actual_sig = _b64url_decode(sig_b64)
    if not hmac.compare_digest(expected_sig, actual_sig):
        return None

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        return None

    now = int(time.time())
    exp = int(payload.get("exp", 0))
    if exp <= now:
        return None

    role = str(payload.get("role", "viewer"))
    if required_role == "admin" and role != "admin":
        return None

    jti = str(payload.get("jti", ""))
    if jti and is_token_revoked(jti):
        return None

    return AuthContext(
        subject=str(payload.get("sub", "unknown")),
        role=role,
        expires_at=exp,
        jti=jti,
    )
