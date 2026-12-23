"""Temporary, privacy-preserving feasibility diagnostic for client network identity.

This module is intentionally isolated from the public diagnosis workflow. It
never returns, renders, logs, or persists the raw IP value read from Streamlit.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import secrets
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


ADMIN_PASSWORD_SECRET = "IP_FEASIBILITY_ADMIN_PASSWORD"
HMAC_SECRET_KEY = "IP_FEASIBILITY_HMAC_SECRET"
PAIR_CODE_TTL_SECONDS = 60.0
DEFAULT_MAX_PENDING_COMPARISONS = 100
_PAIR_CODE_BYTES = 9
_MAX_PAIR_CODE_LENGTH = 64


class DiagnosticStatus(str, Enum):
    """The only statuses the temporary diagnostic may display."""

    UNAVAILABLE = "unavailable"
    AVAILABLE = "available"
    SAME = "same"
    DIFFERENT = "different"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, repr=False)
class DiagnosticConfig:
    """Temporary diagnostic secrets loaded from Streamlit secrets."""

    admin_password: str = field(repr=False)
    hmac_secret: str = field(repr=False)


def _read_required_secret(
    secrets_mapping: Mapping[str, Any] | None, key: str
) -> str | None:
    if secrets_mapping is None:
        return None
    try:
        value = secrets_mapping.get(key)
    except Exception:
        return None
    if not isinstance(value, str) or not value.strip():
        return None
    return value


def load_config(secrets_mapping: Mapping[str, Any] | None) -> DiagnosticConfig | None:
    """Load the dedicated temporary secrets; never expose their values."""
    admin_password = _read_required_secret(secrets_mapping, ADMIN_PASSWORD_SECRET)
    hmac_secret = _read_required_secret(secrets_mapping, HMAC_SECRET_KEY)
    if admin_password is None or hmac_secret is None:
        return None
    return DiagnosticConfig(admin_password=admin_password, hmac_secret=hmac_secret)


def verify_admin_password(provided: str, expected: str) -> bool:
    """Compare the supplied admin password without variable-time comparisons."""
    if not isinstance(provided, str) or not isinstance(expected, str):
        return False
    if not provided or not expected:
        return False
    expected_digest = hashlib.sha256(expected.encode("utf-8")).digest()
    provided_digest = hashlib.sha256(provided.encode("utf-8")).digest()
    return hmac.compare_digest(expected_digest, provided_digest)


def normalize_ip(value: object) -> str | None:
    """Return a canonical transient IP string, or None for unusable values."""
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not candidate:
        return None
    try:
        parsed = ipaddress.ip_address(candidate)
    except ValueError:
        return None
    if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
        parsed = parsed.ipv4_mapped
    return str(parsed)


def read_transient_ip(reader: Callable[[], object]) -> str | None:
    """Read st.context.ip_address through a callback and canonicalize it in memory.

    The returned value must only be passed to in-memory comparison helpers and
    must never be displayed, logged, serialized, or persisted.
    """
    try:
        raw_value = reader()
    except Exception:
        return None
    return normalize_ip(raw_value)


def status_for_ip(ip_value: str | None) -> DiagnosticStatus:
    """Return only the availability status for a transient IP value."""
    return DiagnosticStatus.AVAILABLE if ip_value else DiagnosticStatus.UNAVAILABLE


class ComparisonStore:
    """Process-local, short-lived paired comparison state.

    Pending entries hold only a keyed digest and an expiry timestamp. The
    temporary HMAC key is derived from the configured diagnostic HMAC secret
    plus a cryptographically random process nonce and exists only in memory.
    """

    def __init__(
        self,
        hmac_secret: str,
        *,
        ttl_seconds: float = PAIR_CODE_TTL_SECONDS,
        max_pending: int = DEFAULT_MAX_PENDING_COMPARISONS,
        clock: Callable[[], float] = time.monotonic,
        nonce_factory: Callable[[int], bytes] | None = None,
    ) -> None:
        if not isinstance(hmac_secret, str) or not hmac_secret:
            raise ValueError("Diagnostic HMAC secret is required.")
        if ttl_seconds <= 0:
            raise ValueError("Comparison TTL must be positive.")
        if (
            not isinstance(max_pending, int)
            or isinstance(max_pending, bool)
            or max_pending <= 0
        ):
            raise ValueError("Maximum pending comparisons must be a positive integer.")
        nonce_source = nonce_factory or secrets.token_bytes
        nonce = nonce_source(32)
        if not isinstance(nonce, (bytes, bytearray)) or not nonce:
            raise ValueError("A random nonce is required.")
        self._hmac_key = hmac.new(
            hmac_secret.encode("utf-8"), bytes(nonce), hashlib.sha256
        ).digest()
        self._ttl_seconds = ttl_seconds
        self._max_pending = max_pending
        self._clock = clock
        self._pending: dict[str, tuple[bytes, float]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _normalize_pair_code(pair_code: object) -> str | None:
        if not isinstance(pair_code, str):
            return None
        code = pair_code.strip()
        if not code or len(code) > _MAX_PAIR_CODE_LENGTH:
            return None
        if not all(char.isalnum() or char in {"-", "_"} for char in code):
            return None
        return code

    def _digest(self, pair_code: str, ip_value: str) -> bytes:
        message = pair_code.encode("utf-8") + b"\0" + ip_value.encode("utf-8")
        return hmac.new(self._hmac_key, message, hashlib.sha256).digest()

    def _purge_expired_locked(self, now: float) -> None:
        expired = [
            code
            for code, (_, expires_at) in self._pending.items()
            if expires_at <= now
        ]
        for code in expired:
            del self._pending[code]

    def _new_pair_code_locked(self) -> str:
        for _ in range(8):
            code = secrets.token_urlsafe(_PAIR_CODE_BYTES)
            if code not in self._pending:
                return code
        raise RuntimeError("Unable to allocate a unique pair code.")

    def pending_count(self) -> int:
        """Return the number of unexpired pending comparisons."""
        with self._lock:
            self._purge_expired_locked(self._clock())
            return len(self._pending)

    def create_pending(
        self, ip_value: str | None
    ) -> tuple[DiagnosticStatus, str | None]:
        normalized = normalize_ip(ip_value)
        if normalized is None:
            return DiagnosticStatus.UNAVAILABLE, None
        with self._lock:
            now = self._clock()
            self._purge_expired_locked(now)
            if len(self._pending) >= self._max_pending:
                return DiagnosticStatus.INCONCLUSIVE, None
            pair_code = self._new_pair_code_locked()
            self._pending[pair_code] = (
                self._digest(pair_code, normalized),
                now + self._ttl_seconds,
            )
        return DiagnosticStatus.AVAILABLE, pair_code

    def compare_pending(
        self, pair_code: str, ip_value: str | None
    ) -> DiagnosticStatus:
        normalized = normalize_ip(ip_value)
        if normalized is None:
            return DiagnosticStatus.UNAVAILABLE
        code = self._normalize_pair_code(pair_code)
        if code is None:
            return DiagnosticStatus.INCONCLUSIVE
        with self._lock:
            now = self._clock()
            self._purge_expired_locked(now)
            entry = self._pending.pop(code, None)
            if entry is None:
                return DiagnosticStatus.INCONCLUSIVE
            expected_digest, expires_at = entry
            if expires_at <= now:
                return DiagnosticStatus.INCONCLUSIVE
            actual_digest = self._digest(code, normalized)
            if hmac.compare_digest(expected_digest, actual_digest):
                return DiagnosticStatus.SAME
            return DiagnosticStatus.DIFFERENT


_PROCESS_STORE: ComparisonStore | None = None
_PROCESS_STORE_LOCK = threading.Lock()


def get_process_store(hmac_secret: str) -> ComparisonStore:
    """Return the process-local comparison store shared by sessions in this worker."""
    global _PROCESS_STORE
    with _PROCESS_STORE_LOCK:
        if _PROCESS_STORE is None:
            _PROCESS_STORE = ComparisonStore(hmac_secret)
        return _PROCESS_STORE


def reset_process_store_for_tests() -> None:
    """Clear process-local comparison state between isolated tests."""
    global _PROCESS_STORE
    with _PROCESS_STORE_LOCK:
        _PROCESS_STORE = None


def start_comparison(
    store: ComparisonStore | None, ip_value: str | None
) -> tuple[DiagnosticStatus, str | None]:
    if not ip_value:
        return DiagnosticStatus.UNAVAILABLE, None
    if store is None:
        return DiagnosticStatus.INCONCLUSIVE, None
    try:
        return store.create_pending(ip_value)
    except Exception:
        return DiagnosticStatus.INCONCLUSIVE, None


def finish_comparison(
    store: ComparisonStore | None, pair_code: str, ip_value: str | None
) -> DiagnosticStatus:
    if not ip_value:
        return DiagnosticStatus.UNAVAILABLE
    if store is None:
        return DiagnosticStatus.INCONCLUSIVE
    try:
        return store.compare_pending(pair_code, ip_value)
    except Exception:
        return DiagnosticStatus.INCONCLUSIVE
