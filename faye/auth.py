"""Signed login tokens and a small login rate limiter.

The server issues a token after a successful login. Every later request is
tied to the user inside that token, never to an id sent by the browser.
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from itsdangerous import BadSignature, URLSafeTimedSerializer

from .config import Settings
from .db import UserIdentity

TOKEN_SALT = "faye-login"


class TokenSigner:
    def __init__(self, settings: Settings):
        self._serializer = URLSafeTimedSerializer(settings.app_secret, salt=TOKEN_SALT)
        self._max_age = settings.token_ttl_hours * 3600

    def issue(self, user: UserIdentity) -> str:
        return self._serializer.dumps({"id": user.user_id, "name": user.name})

    def verify(self, token: str) -> UserIdentity | None:
        try:
            data = self._serializer.loads(token, max_age=self._max_age)
        except BadSignature:  # also covers expired tokens
            return None
        if not isinstance(data, dict) or "id" not in data:
            return None
        return UserIdentity(user_id=str(data["id"]), name=str(data.get("name", "")))


class LoginLimiter:
    """Counts failed logins per client. Kept in memory, so it resets on restart
    and is per process; use a shared store if you run several workers."""

    def __init__(self, settings: Settings):
        self._max = settings.login_max_attempts
        self._window = settings.login_window_seconds
        self._failures: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> deque[float]:
        attempts = self._failures[key]
        while attempts and now - attempts[0] > self._window:
            attempts.popleft()
        return attempts

    def blocked(self, key: str) -> bool:
        with self._lock:
            return len(self._prune(key, time.monotonic())) >= self._max

    def record_failure(self, key: str) -> None:
        with self._lock:
            now = time.monotonic()
            self._prune(key, now).append(now)

    def clear(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)
