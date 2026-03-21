"""
Rate limiting middleware with optional Redis backend.

Capabilities:
- distributed shared limits via Redis (multi-instance safe)
- local in-memory fallback when Redis is unavailable
- per-client temporary blocking after burst violations
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional, Tuple

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse


logger = logging.getLogger("ids.security.rate_limit")


class RateLimiter:
    def __init__(
        self,
        requests_per_minute: int = 120,
        block_seconds: int = 60,
        redis_url: str = "",
        redis_prefix: str = "ids:ratelimit",
    ) -> None:
        self.requests_per_minute = max(1, int(requests_per_minute))
        self.block_seconds = max(1, int(block_seconds))
        self.redis_prefix = redis_prefix
        self._events: Dict[str, Deque[float]] = defaultdict(deque)
        self._blocked_until: Dict[str, float] = {}
        self._lock = threading.Lock()
        self._redis = None

        if redis_url:
            try:
                import redis  # type: ignore

                client = redis.Redis.from_url(redis_url, socket_timeout=0.2, socket_connect_timeout=0.2)
                client.ping()
                self._redis = client
            except Exception:
                self._redis = None
                logger.warning("Redis unavailable for rate limiting during startup; falling back to local mode")

    def _client_key(self, request: Request) -> str:
        token = request.headers.get("x-api-token", "")
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip() or token
        if token:
            token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
            return f"token:{token_hash}"

        host = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        if not host:
            host = request.client.host if request.client else "unknown"
        return f"ip:{host}"

    def _redis_check(self, key: str, now: float) -> Tuple[bool, int]:
        assert self._redis is not None

        blocked_key = f"{self.redis_prefix}:blocked:{key}"
        events_key = f"{self.redis_prefix}:events:{key}"
        window_s = 60

        blocked_until_raw = self._redis.get(blocked_key)
        if blocked_until_raw:
            blocked_until = float(blocked_until_raw)
            if blocked_until > now:
                return False, int(max(1.0, blocked_until - now))
            self._redis.delete(blocked_key)

        count = self._redis.incr(events_key)
        if count == 1:
            self._redis.expire(events_key, window_s)

        if int(count) > self.requests_per_minute:
            blocked_until = now + self.block_seconds
            self._redis.setex(blocked_key, self.block_seconds, str(blocked_until))
            return False, self.block_seconds

        return True, 0

    def check(self, request: Request) -> Tuple[bool, int]:
        now = time.time()
        key = self._client_key(request)

        if self._redis is not None:
            try:
                return self._redis_check(key, now)
            except Exception as exc:
                # Fall back to local mode if Redis is temporarily unavailable.
                logger.warning("Redis rate limit degraded to local mode: %s", exc)
                self._redis = None

        with self._lock:
            blocked_until = self._blocked_until.get(key, 0.0)
            if blocked_until > now:
                return False, int(blocked_until - now)

            q = self._events[key]
            window_start = now - 60.0
            while q and q[0] < window_start:
                q.popleft()

            if len(q) >= self.requests_per_minute:
                self._blocked_until[key] = now + self.block_seconds
                return False, self.block_seconds

            q.append(now)
            return True, 0


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, limiter: RateLimiter):
        super().__init__(app)
        self.limiter = limiter

    async def dispatch(self, request: Request, call_next):
        ok, retry_after = self.limiter.check(request)
        if not ok:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Rate limit exceeded",
                    "retry_after_s": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )
        return await call_next(request)
