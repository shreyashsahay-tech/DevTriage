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
        self.assertEqual(command[2], "3")
        self.assertEqual(command[3], "devtriage:usage:daily:20260101")
        self.assertEqual(command[4], "devtriage:usage:leases")
        self.assertEqual(command[5], "devtriage:usage:rolling_hour")
        self.assertEqual(command[7], "lease-1")
        self.assertEqual(command[8], "2")
        self.assertEqual(command[9], "360")
        self.assertEqual(command[10], "50")
        self.assertEqual(command[11], "60")
        self.assertEqual(command[12], "10")
        self.assertEqual(command[13], "3600")
        self.assertEqual(lease.day_key, "20260101")
        self.assertNotIn("error", str(command).lower())
        self.assertNotIn("source", str(command).lower())

    def test_lua_admission_prunes_hourly_history_and_sets_ttl_atomically(self):
        post = Mock(return_value=Response([1, "lease-1"]))
        limiter = self.make_limiter(post)
        with patch("ai.usage_limiter.uuid.uuid4") as uuid4:
            uuid4.return_value.hex = "lease-1"
            limiter.acquire(now=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc))
        self.assertEqual(post.call_count, 1)
        script = post.call_args.kwargs["json"][1]
        self.assertIn(
            "redis.call('ZREMRANGEBYSCORE', KEYS[3], '-inf', hourly_cutoff)",
            script,
        )
        self.assertIn(
            "if redis.call('ZCARD', KEYS[3]) >= hourly_limit then return {0, 'hourly'} end",
            script,
        )
        self.assertIn("redis.call('ZADD', KEYS[3], now, lease)", script)
        self.assertIn(
            "redis.call('EXPIRE', KEYS[3], hourly_window_seconds + 1)",
            script,
        )

    def test_lua_rejections_precede_daily_lease_and_hourly_mutations(self):
        post = Mock(return_value=Response([1, "lease-1"]))
        with patch("ai.usage_limiter.uuid.uuid4") as uuid4:
            uuid4.return_value.hex = "lease-1"
            self.make_limiter(post).acquire()
        script = post.call_args.kwargs["json"][1]
        rejections = (
            "if redis.call('ZCARD', KEYS[2]) >= max_active then return {0, 'busy'} end",
            "if used >= daily_limit then return {0, 'daily'} end",
            "if redis.call('ZCARD', KEYS[3]) >= hourly_limit then return {0, 'hourly'} end",
        )
        mutations = (
            "redis.call('INCR', KEYS[1])",
            "redis.call('ZADD', KEYS[2], now + lease_seconds, lease)",
            "redis.call('ZADD', KEYS[3], now, lease)",
        )
        last_rejection = max(script.index(marker) for marker in rejections)
        first_mutation = min(script.index(marker) for marker in mutations)
        self.assertLess(last_rejection, first_mutation)

    def test_hourly_limit_and_window_defaults_and_overrides(self):
        default = RedisUsageLimiter("https://redis.example", "private-token")
        self.assertEqual(default.daily_limit, 50)
        self.assertEqual(default.hourly_limit, 10)
        self.assertEqual(default.hourly_window_seconds, 3600)
        self.assertEqual(default.max_concurrent, 2)
        self.assertEqual(default.lease_seconds, 360)

        post = Mock(return_value=Response([1, "lease-1"]))
        limiter = RedisUsageLimiter(
            "https://redis.example",
            "private-token",
            hourly_limit=7,
            hourly_window_seconds=1800,
            post=post,
        )
        with patch("ai.usage_limiter.uuid.uuid4") as uuid4:
            uuid4.return_value.hex = "lease-1"
            limiter.acquire()
        command = post.call_args.kwargs["json"]
        self.assertEqual(command[12], "7")
        self.assertEqual(command[13], "1800")

    def test_hourly_settings_reject_invalid_values(self):
        invalid_values = (0, -1, -3600, 1.5, "10", None, True, False)
        for name in ("hourly_limit", "hourly_window_seconds"):
            for value in invalid_values:
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, f"{name} must be a positive integer"):
                        RedisUsageLimiter(
                            "https://redis.example",
                            "private-token",
                            **{name: value},
                        )

    def test_admission_payload_excludes_credentials_and_input_markers(self):
        post = Mock(return_value=Response([1, "lease-1"]))
        with patch("ai.usage_limiter.uuid.uuid4") as uuid4:
            uuid4.return_value.hex = "lease-1"
            self.make_limiter(post).acquire()
        serialized = str(post.call_args.kwargs["json"])
        for marker in ("private-token", "private-source-marker", "Traceback"):
            self.assertNotIn(marker, serialized)

    def test_global_daily_and_concurrency_rejections_are_safe(self):
        for status, message in (("daily", "Daily diagnosis capacity"), ("busy", "Diagnosis is busy")):
            with self.subTest(status=status):
                limiter = self.make_limiter(Mock(return_value=Response([0, status])))
                with self.assertRaisesRegex(UsageRejected, message):
                    limiter.acquire()

    def test_hourly_rejection_is_safe(self):
        limiter = self.make_limiter(Mock(return_value=Response([0, "hourly"])))
        with self.assertRaises(UsageRejected) as caught:
            limiter.acquire()
        self.assertEqual(
            str(caught.exception),
            "Hourly diagnosis capacity has been reached. Please try again later.",
        )

    def test_unknown_or_malformed_rejection_responses_fail_closed(self):
        for payload in (
            [0, "unknown"],
            [0, None],
            [0, 123],
            [False, "hourly"],
            ["0", "hourly"],
            [2, "lease-1"],
            [1, "lease-1", "extra"],
        ):
            with self.subTest(payload=payload), self.assertRaises(UsageProtectionUnavailable):
                self.make_limiter(Mock(return_value=Response(payload))).acquire()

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
        command = post.call_args.kwargs["json"]
        self.assertEqual(command[:4], [
            "EVAL",
            "return redis.call('ZREM', KEYS[1], ARGV[1])",
            "1",
            "devtriage:usage:leases",
        ])
        self.assertEqual(command[-1], "lease-id")
        self.assertEqual(len(command), 5)
        self.assertNotIn("rolling_hour", str(command))
        self.assertNotIn("daily", str(command))
        self.assertNotIn("do not send", str(command))

    def test_release_http_failure_is_sanitized(self):
        with self.assertRaises(UsageProtectionUnavailable) as caught:
            self.make_limiter(Mock(return_value=HttpFailure(None))).release(
                UsageLease("lease-id", "20260101")
            )
        self.assertNotIn("sensitive", str(caught.exception))
        self.assertNotIn("token", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
