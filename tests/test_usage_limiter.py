from __future__ import annotations

import unittest
from datetime import datetime, timezone
from unittest.mock import Mock, patch

from ai.usage_limiter import RedisUsageLimiter, UsageLease, UsageProtectionUnavailable, UsageRejected


class Response:
    def __init__(self, result):
        self._result = result

    def raise_for_status(self):
        return None

    def json(self):
        return {"result": self._result}


class HttpFailure(Response):
    def raise_for_status(self):
        raise RuntimeError("sensitive HTTP response and token")


class UsageLimiterTests(unittest.TestCase):
    def make_limiter(self, post):
        return RedisUsageLimiter("https://redis.example", "private-token", post=post)

    def test_https_upstash_endpoint_is_accepted(self):
        post = Mock(return_value=Response([1, "lease-1"]))
        limiter = self.make_limiter(post)
        with patch("ai.usage_limiter.uuid.uuid4") as uuid4:
            uuid4.return_value.hex = "lease-1"
            lease = limiter.acquire()
        self.assertEqual(lease.lease_id, "lease-1")
        self.assertEqual(post.call_args.args[0], "https://redis.example")

    def test_trailing_slash_is_normalized_for_https_endpoint(self):
        post = Mock(return_value=Response([1, "lease-1"]))
        limiter = RedisUsageLimiter("https://redis.example/", "private-token", post=post)
        with patch("ai.usage_limiter.uuid.uuid4") as uuid4:
            uuid4.return_value.hex = "lease-1"
            limiter.acquire(now=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc))
        self.assertEqual(post.call_args.args[0], "https://redis.example")

    def test_insecure_or_malformed_upstash_urls_are_rejected(self):
        endpoints = (
            "http://redis.example",
            "https://",
            "https:///missing-host",
            "redis.example",
            "not a url",
            "https://redis.example:notaport",
            "https://redis.example\\@evil.example",
            "https://user:pass@redis.example",
            "https://user@redis.example",
            "https://:pass@redis.example",
            "https://redis.example/?token=leak",
            "https://redis.example/#fragment",
            "ftp://redis.example",
            123,
        )
        for endpoint in endpoints:
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError) as caught:
                RedisUsageLimiter(endpoint, "private-token")
            self.assertNotIn("private-token", str(caught.exception))
            self.assertNotIn("pass", str(caught.exception))

    def test_unconfigured_url_still_fails_closed(self):
        for endpoint in (None, "", "   "):
            with self.subTest(endpoint=endpoint), self.assertRaises(UsageProtectionUnavailable):
                RedisUsageLimiter(endpoint, "private-token").acquire()

    def test_atomic_admission_counts_and_returns_lease(self):
        post = Mock(return_value=Response([1, "lease-1"]))
        limiter = self.make_limiter(post)
        with patch("ai.usage_limiter.uuid.uuid4") as uuid4:
            uuid4.return_value.hex = "lease-1"
            lease = limiter.acquire(now=datetime(2026, 1, 1, 23, 59, tzinfo=timezone.utc))
        command = post.call_args.kwargs["json"]
        self.assertEqual(command[0], "EVAL")
        self.assertEqual(command[3], "devtriage:usage:daily:20260101")
        self.assertEqual(lease.day_key, "20260101")
        self.assertNotIn("error", str(command).lower())
        self.assertNotIn("source", str(command).lower())

    def test_global_daily_and_concurrency_rejections_are_safe(self):
        for status, message in (("daily", "Daily diagnosis capacity"), ("busy", "Diagnosis is busy")):
            with self.subTest(status=status):
                limiter = self.make_limiter(Mock(return_value=Response([0, status])))
                with self.assertRaisesRegex(UsageRejected, message):
                    limiter.acquire()

    def test_missing_credentials_and_redis_outage_fail_closed(self):
        with self.assertRaises(UsageProtectionUnavailable):
            RedisUsageLimiter(None, None).acquire()
        post = Mock(side_effect=OSError("sensitive response"))
        with self.assertRaises(UsageProtectionUnavailable) as caught:
            self.make_limiter(post).acquire()
        self.assertNotIn("sensitive response", str(caught.exception))

    def test_malformed_json_response_fails_closed(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.side_effect = ValueError("bad JSON")
        with self.assertRaises(UsageProtectionUnavailable):
            self.make_limiter(Mock(return_value=response)).acquire()

    def test_unexpected_response_structures_fail_closed(self):
        for payload in ({}, {"result": "allowed"}, {"result": [1]}, {"result": {"ok": True}}):
            with self.subTest(payload=payload), self.assertRaises(UsageProtectionUnavailable):
                self.make_limiter(Mock(return_value=Response(payload.get("result")))).acquire()

    def test_success_response_requires_exact_integer_and_matching_lease_id(self):
        for payload in ([1, "wrong-id"], [1, None], [True, "expected-id"], [1, "expected-id", "extra"]):
            with self.subTest(payload=payload):
                post = Mock(return_value=Response(payload))
                with patch("ai.usage_limiter.uuid.uuid4") as uuid4:
                    uuid4.return_value.hex = "expected-id"
                    with self.assertRaises(UsageProtectionUnavailable):
                        self.make_limiter(post).acquire()

    def test_http_error_response_fails_closed_without_details(self):
        with self.assertRaises(UsageProtectionUnavailable) as caught:
            self.make_limiter(Mock(return_value=HttpFailure(None))).acquire()
        self.assertNotIn("token", str(caught.exception))

    def test_release_uses_lease_only(self):
        post = Mock(return_value=Response(1))
        self.make_limiter(post).release(UsageLease("lease-id", "20260101"))
        self.assertEqual(post.call_args.kwargs["json"][-1], "lease-id")
        self.assertNotIn("do not send", str(post.call_args.kwargs["json"]))

    def test_release_http_failure_is_sanitized(self):
        with self.assertRaises(UsageProtectionUnavailable) as caught:
            self.make_limiter(Mock(return_value=HttpFailure(None))).release(
                UsageLease("lease-id", "20260101")
            )
        self.assertNotIn("sensitive", str(caught.exception))
        self.assertNotIn("token", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
