"""Fail-closed, Redis-backed admission control for public diagnosis requests."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit

import requests


class UsageRejected(Exception):
    """A safe public-facing admission rejection."""


class UsageProtectionUnavailable(Exception):
    """Usage protection could not be checked; provider calls must stop."""


@dataclass(frozen=True)
class UsageLease:
    lease_id: str
    day_key: str


_ADMIT_SCRIPT = """
local now = tonumber(ARGV[1])
local lease = ARGV[2]
local max_active = tonumber(ARGV[3])
local lease_seconds = tonumber(ARGV[4])
local daily_limit = tonumber(ARGV[5])
local day_ttl = tonumber(ARGV[6])
local hourly_limit = tonumber(ARGV[7])
local hourly_window_seconds = tonumber(ARGV[8])
redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', now)
if redis.call('ZCARD', KEYS[2]) >= max_active then return {0, 'busy'} end
local used = tonumber(redis.call('GET', KEYS[1]) or '0')
if used >= daily_limit then return {0, 'daily'} end
local hourly_cutoff = now - hourly_window_seconds
redis.call('ZREMRANGEBYSCORE', KEYS[3], '-inf', hourly_cutoff)
if redis.call('ZCARD', KEYS[3]) >= hourly_limit then return {0, 'hourly'} end
redis.call('INCR', KEYS[1])
if used == 0 then redis.call('EXPIRE', KEYS[1], day_ttl) end
redis.call('ZADD', KEYS[2], now + lease_seconds, lease)
redis.call('EXPIRE', KEYS[2], lease_seconds * 2)
redis.call('ZADD', KEYS[3], now, lease)
redis.call('EXPIRE', KEYS[3], hourly_window_seconds + 1)
return {1, lease}
"""
_RELEASE_SCRIPT = "return redis.call('ZREM', KEYS[1], ARGV[1])"


def validate_upstash_url(rest_url: str | None) -> str:
    """Validate a configured Upstash REST URL; blank values stay unconfigured."""
    if rest_url is None:
        return ""
    if not isinstance(rest_url, str):
        raise ValueError("Upstash Redis REST URL must be a string.")
    candidate = rest_url.strip()
    if not candidate:
        return ""
    if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in candidate):
        raise ValueError("Upstash Redis REST URL contains invalid whitespace or control characters.")
    if "\\" in candidate:
        raise ValueError("Upstash Redis REST URL is malformed.")
    try:
        parsed = urlsplit(candidate)
        parsed.port
    except ValueError:
        raise ValueError("Upstash Redis REST URL is malformed.") from None
    if parsed.scheme.lower() != "https":
        raise ValueError("Upstash Redis REST URL must use HTTPS.")
    if not parsed.hostname:
        raise ValueError("Upstash Redis REST URL must include a hostname.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Upstash Redis REST URL must not include credentials.")
    if parsed.query or parsed.fragment:
        raise ValueError("Upstash Redis REST URL must not include a query or fragment.")
    return candidate.rstrip("/")


def _validate_positive_int(name: str, value: object) -> int:
    """Validate positive integer limiter settings while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


class RedisUsageLimiter:
    """Use Upstash Redis REST EVAL for atomic hourly, daily, and concurrency admission."""

    def __init__(
        self,
        rest_url: str | None,
        token: str | None,
        *,
        daily_limit: int = 50,
        hourly_limit: int = 10,
        hourly_window_seconds: int = 3600,
        max_concurrent: int = 2,
        lease_seconds: int = 360,
        request_timeout: float = 5.0,
        post=requests.post,
    ) -> None:
        self._url = validate_upstash_url(rest_url)
        self._token = token or ""
        self.daily_limit = daily_limit
        self.hourly_limit = _validate_positive_int("hourly_limit", hourly_limit)
        self.hourly_window_seconds = _validate_positive_int(
            "hourly_window_seconds", hourly_window_seconds
        )
        self.max_concurrent = max_concurrent
        self.lease_seconds = lease_seconds
        self.request_timeout = request_timeout
        self._post = post

    @classmethod
    def from_env(cls) -> "RedisUsageLimiter":
        return cls(os.getenv("UPSTASH_REDIS_REST_URL"), os.getenv("UPSTASH_REDIS_REST_TOKEN"))

    def acquire(self, *, now: datetime | None = None) -> UsageLease:
        if not self._url or not self._token:
            raise UsageProtectionUnavailable("Usage protection is unavailable.")
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        current = current.astimezone(timezone.utc)
        day = current.strftime("%Y%m%d")
        tomorrow = (current + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        ttl = max(1, int((tomorrow - current).total_seconds()))
        lease_id = uuid.uuid4().hex
        keys = (
            f"devtriage:usage:daily:{day}",
            "devtriage:usage:leases",
            "devtriage:usage:rolling_hour",
        )
        command = ["EVAL", _ADMIT_SCRIPT, "3", *keys, str(current.timestamp()), lease_id,
                   str(self.max_concurrent), str(self.lease_seconds), str(self.daily_limit), str(ttl),
                   str(self.hourly_limit), str(self.hourly_window_seconds)]
        try:
            response = self._post(
                self._url,
                json=command,
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=self.request_timeout,
            )
            response.raise_for_status()
            result = response.json().get("result")
            if not isinstance(result, list) or len(result) != 2:
                raise ValueError("invalid limiter response")
        except Exception as exc:
            raise UsageProtectionUnavailable("Usage protection is unavailable.") from exc
        allowed, payload = result
        if type(allowed) is not int:
            raise UsageProtectionUnavailable("Usage protection is unavailable.")
        if allowed == 0:
            if isinstance(payload, str):
                if payload == "daily":
                    raise UsageRejected("Daily diagnosis capacity has been reached. Please try again tomorrow.")
                if payload == "busy":
                    raise UsageRejected("Diagnosis is busy right now. Please try again shortly.")
                if payload == "hourly":
                    raise UsageRejected("Hourly diagnosis capacity has been reached. Please try again later.")
            raise UsageProtectionUnavailable("Usage protection is unavailable.")
        if allowed != 1 or payload != lease_id:
            raise UsageProtectionUnavailable("Usage protection is unavailable.")
        return UsageLease(lease_id=lease_id, day_key=day)

    def release(self, lease: UsageLease) -> None:
        if not self._url or not self._token:
            raise UsageProtectionUnavailable("Usage protection is unavailable.")
        command = ["EVAL", _RELEASE_SCRIPT, "1", "devtriage:usage:leases", lease.lease_id]
        try:
            response = self._post(
                self._url,
                json=command,
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=self.request_timeout,
            )
            response.raise_for_status()
        except Exception as exc:
            raise UsageProtectionUnavailable("Usage protection is unavailable.") from exc
