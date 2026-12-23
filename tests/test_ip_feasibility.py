from __future__ import annotations

import hashlib
import hmac
import logging
import threading
import unittest
from itertools import chain
from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from ai import ip_feasibility
from ai.ip_feasibility import (
    ADMIN_PASSWORD_SECRET,
    HMAC_SECRET_KEY,
    ComparisonStore,
    DiagnosticStatus,
    finish_comparison,
    load_config,
    read_transient_ip,
    reset_process_store_for_tests,
    start_comparison,
    verify_admin_password,
)


SYNTHETIC_IP_A = "192.0.2.10"
SYNTHETIC_IP_B = "198.51.100.20"
ADMIN_PASSWORD = "temporary-admin-password-for-tests"
HMAC_SECRET = "temporary-hmac-secret-for-tests"


def rendered_text(app: AppTest) -> str:
    collections = (
        app.markdown,
        app.caption,
        app.code,
        app.error,
        app.info,
        app.warning,
        app.success,
        app.text,
    )
    return "\n".join(str(item.value) for item in chain.from_iterable(collections))


class FakeClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class IpReadingTests(unittest.TestCase):
    def test_missing_empty_and_malformed_values_are_unavailable(self) -> None:
        for value in (None, "", "   ", "not-an-ip", 123, b"192.0.2.10"):
            with self.subTest(value=value):
                self.assertIsNone(read_transient_ip(lambda value=value: value))

    def test_exception_while_reading_is_unavailable(self) -> None:
        def raising_reader():
            raise RuntimeError("synthetic reader failure")

        self.assertIsNone(read_transient_ip(raising_reader))

    def test_available_ip_values_are_canonicalized_in_memory(self) -> None:
        self.assertEqual(
            read_transient_ip(lambda: f"  {SYNTHETIC_IP_A}  "), SYNTHETIC_IP_A
        )
        self.assertEqual(read_transient_ip(lambda: "2001:0db8::1"), "2001:db8::1")
        self.assertEqual(read_transient_ip(lambda: "::ffff:192.0.2.10"), SYNTHETIC_IP_A)

    def test_availability_statuses(self) -> None:
        self.assertEqual(
            ip_feasibility.status_for_ip(SYNTHETIC_IP_A),
            DiagnosticStatus.AVAILABLE,
        )
        self.assertEqual(
            ip_feasibility.status_for_ip(None), DiagnosticStatus.UNAVAILABLE
        )


class AdminAuthenticationTests(unittest.TestCase):
    def test_password_comparison_uses_constant_time_compare(self) -> None:
        with patch.object(
            ip_feasibility.hmac, "compare_digest", wraps=hmac.compare_digest
        ) as compare:
            self.assertTrue(verify_admin_password(ADMIN_PASSWORD, ADMIN_PASSWORD))
            compare.assert_called_once()
        self.assertFalse(verify_admin_password("wrong", ADMIN_PASSWORD))
        self.assertFalse(verify_admin_password("", ADMIN_PASSWORD))
        self.assertFalse(verify_admin_password(ADMIN_PASSWORD, ""))

    def test_config_loads_dedicated_secrets_without_repr_exposure(self) -> None:
        config = load_config(
            {
                ADMIN_PASSWORD_SECRET: ADMIN_PASSWORD,
                HMAC_SECRET_KEY: HMAC_SECRET,
            }
        )
        self.assertIsNotNone(config)
        assert config is not None
        self.assertEqual(config.admin_password, ADMIN_PASSWORD)
        self.assertEqual(config.hmac_secret, HMAC_SECRET)
        self.assertNotIn(ADMIN_PASSWORD, repr(config))
        self.assertNotIn(HMAC_SECRET, repr(config))

    def test_missing_or_invalid_secrets_fail_closed(self) -> None:
        class BrokenMapping:
            def get(self, key):
                raise RuntimeError("synthetic secrets error")

        cases = (
            None,
            {},
            {ADMIN_PASSWORD_SECRET: ADMIN_PASSWORD},
            {HMAC_SECRET_KEY: HMAC_SECRET},
            {ADMIN_PASSWORD_SECRET: "", HMAC_SECRET_KEY: HMAC_SECRET},
            {ADMIN_PASSWORD_SECRET: ADMIN_PASSWORD, HMAC_SECRET_KEY: "   "},
            {ADMIN_PASSWORD_SECRET: 123, HMAC_SECRET_KEY: HMAC_SECRET},
            BrokenMapping(),
        )
        for mapping in cases:
            with self.subTest(mapping=mapping):
                self.assertIsNone(load_config(mapping))


class ComparisonStoreTests(unittest.TestCase):
    def make_store(self, clock: FakeClock | None = None) -> ComparisonStore:
        return ComparisonStore(
            HMAC_SECRET,
            ttl_seconds=60.0,
            clock=clock or FakeClock(),
        )

    def test_same_and_different_comparisons_are_single_use(self) -> None:
        store = self.make_store()
        outcome, pair_code = store.create_pending(SYNTHETIC_IP_A)
        self.assertEqual(outcome, DiagnosticStatus.AVAILABLE)
        self.assertIsNotNone(pair_code)
        assert pair_code is not None
        self.assertEqual(store.compare_pending(pair_code, SYNTHETIC_IP_A), DiagnosticStatus.SAME)
        self.assertEqual(store.pending_count(), 0)
        self.assertEqual(
            store.compare_pending(pair_code, SYNTHETIC_IP_A),
            DiagnosticStatus.INCONCLUSIVE,
        )

        outcome, pair_code = store.create_pending(SYNTHETIC_IP_A)
        self.assertEqual(outcome, DiagnosticStatus.AVAILABLE)
        assert pair_code is not None
        self.assertEqual(
            store.compare_pending(pair_code, SYNTHETIC_IP_B),
            DiagnosticStatus.DIFFERENT,
        )
        self.assertEqual(store.pending_count(), 0)

    def test_equivalent_ipv6_representations_match(self) -> None:
        store = self.make_store()
        _, pair_code = store.create_pending("2001:0db8::1")
        assert pair_code is not None
        self.assertEqual(
            store.compare_pending(pair_code, "2001:db8::1"),
            DiagnosticStatus.SAME,
        )

    def test_expired_pending_comparison_is_inconclusive_and_cleaned_up(self) -> None:
        clock = FakeClock()
        store = self.make_store(clock)
        _, pair_code = store.create_pending(SYNTHETIC_IP_A)
        assert pair_code is not None
        clock.advance(60.0)
        self.assertEqual(
            store.compare_pending(pair_code, SYNTHETIC_IP_A),
            DiagnosticStatus.INCONCLUSIVE,
        )
        self.assertEqual(store.pending_count(), 0)

    def test_expired_entries_are_purged_before_creating_new_comparison(self) -> None:
        clock = FakeClock()
        store = ComparisonStore(
            HMAC_SECRET,
            ttl_seconds=60.0,
            max_pending=2,
            clock=clock,
        )
        for _ in range(2):
            outcome, _ = store.create_pending(SYNTHETIC_IP_A)
            self.assertEqual(outcome, DiagnosticStatus.AVAILABLE)
        self.assertEqual(store.pending_count(), 2)

        clock.advance(60.0)
        outcome, pair_code = store.create_pending(SYNTHETIC_IP_A)
        self.assertEqual(outcome, DiagnosticStatus.AVAILABLE)
        self.assertIsNotNone(pair_code)
        self.assertEqual(store.pending_count(), 1)

        clock.advance(60.0)
        self.assertEqual(store.pending_count(), 0)

    def test_max_pending_limit_fails_safely_without_evicting_entries(self) -> None:
        clock = FakeClock()
        store = ComparisonStore(
            HMAC_SECRET,
            ttl_seconds=60.0,
            max_pending=2,
            clock=clock,
        )
        _, first_code = store.create_pending(SYNTHETIC_IP_A)
        _, second_code = store.create_pending(SYNTHETIC_IP_B)
        assert first_code is not None and second_code is not None

        self.assertEqual(
            store.create_pending(SYNTHETIC_IP_A),
            (DiagnosticStatus.INCONCLUSIVE, None),
        )
        self.assertEqual(store.pending_count(), 2)
        self.assertEqual(
            store.compare_pending(first_code, SYNTHETIC_IP_A),
            DiagnosticStatus.SAME,
        )
        self.assertEqual(
            store.compare_pending(second_code, SYNTHETIC_IP_B),
            DiagnosticStatus.SAME,
        )
        self.assertEqual(store.pending_count(), 0)
        # Once space is available again, new comparisons succeed.
        outcome, _ = store.create_pending(SYNTHETIC_IP_A)
        self.assertEqual(outcome, DiagnosticStatus.AVAILABLE)

    def test_invalid_pair_codes_do_not_consume_unrelated_pending_entries(self) -> None:
        store = self.make_store()
        _, pair_code = store.create_pending(SYNTHETIC_IP_A)
        assert pair_code is not None
        for invalid_code in ("", "   ", "bad code", "x" * 65, "bad!char", None, 123):
            with self.subTest(invalid_code=invalid_code):
                self.assertEqual(
                    store.compare_pending(invalid_code, SYNTHETIC_IP_A),  # type: ignore[arg-type]
                    DiagnosticStatus.INCONCLUSIVE,
                )
                self.assertEqual(store.pending_count(), 1)
        self.assertEqual(
            store.compare_pending(pair_code, SYNTHETIC_IP_A),
            DiagnosticStatus.SAME,
        )

    def test_concurrent_double_consumption_allows_only_one_success(self) -> None:
        store = self.make_store()
        _, pair_code = store.create_pending(SYNTHETIC_IP_A)
        assert pair_code is not None
        thread_count = 8
        barrier = threading.Barrier(thread_count)
        results: list[DiagnosticStatus] = []
        results_lock = threading.Lock()

        def consume() -> None:
            barrier.wait()
            outcome = store.compare_pending(pair_code, SYNTHETIC_IP_A)
            with results_lock:
                results.append(outcome)

        threads = [threading.Thread(target=consume) for _ in range(thread_count)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(len(results), thread_count)
        self.assertEqual(results.count(DiagnosticStatus.SAME), 1)
        self.assertEqual(results.count(DiagnosticStatus.INCONCLUSIVE), thread_count - 1)
        self.assertEqual(store.pending_count(), 0)

    def test_pending_comparison_survives_before_expiry(self) -> None:
        clock = FakeClock()
        store = self.make_store(clock)
        _, pair_code = store.create_pending(SYNTHETIC_IP_A)
        assert pair_code is not None
        clock.advance(59.0)
        self.assertEqual(
            store.compare_pending(pair_code, SYNTHETIC_IP_A),
            DiagnosticStatus.SAME,
        )

    def test_missing_process_local_state_returns_inconclusive(self) -> None:
        first_worker = self.make_store()
        second_worker = self.make_store()
        _, pair_code = first_worker.create_pending(SYNTHETIC_IP_A)
        assert pair_code is not None
        self.assertEqual(
            finish_comparison(second_worker, pair_code, SYNTHETIC_IP_A),
            DiagnosticStatus.INCONCLUSIVE,
        )
        self.assertEqual(
            finish_comparison(None, pair_code, SYNTHETIC_IP_A),
            DiagnosticStatus.INCONCLUSIVE,
        )
        self.assertEqual(
            start_comparison(None, SYNTHETIC_IP_A),
            (DiagnosticStatus.INCONCLUSIVE, None),
        )

    def test_unavailable_ip_does_not_create_or_compare_pending_state(self) -> None:
        store = self.make_store()
        self.assertEqual(
            store.create_pending(None), (DiagnosticStatus.UNAVAILABLE, None)
        )
        self.assertEqual(
            store.compare_pending("any-code", ""), DiagnosticStatus.UNAVAILABLE
        )
        self.assertEqual(store.pending_count(), 0)

    def test_digest_comparison_uses_constant_time_compare(self) -> None:
        store = self.make_store()
        _, pair_code = store.create_pending(SYNTHETIC_IP_A)
        assert pair_code is not None
        with patch.object(
            ip_feasibility.hmac, "compare_digest", wraps=hmac.compare_digest
        ) as compare:
            self.assertEqual(
                store.compare_pending(pair_code, SYNTHETIC_IP_A),
                DiagnosticStatus.SAME,
            )
            compare.assert_called_once()

    def test_generated_hmac_key_uses_random_nonce(self) -> None:
        nonce_factory = Mock(return_value=b"synthetic-random-nonce")
        store = ComparisonStore(HMAC_SECRET, nonce_factory=nonce_factory)
        nonce_factory.assert_called_once_with(32)
        expected_key = hmac.new(
            HMAC_SECRET.encode("utf-8"),
            b"synthetic-random-nonce",
            hashlib.sha256,
        ).digest()
        self.assertEqual(store._hmac_key, expected_key)

    def test_pending_state_stores_only_digests_and_no_raw_ip(self) -> None:
        store = self.make_store()
        _, pair_code = store.create_pending(SYNTHETIC_IP_A)
        assert pair_code is not None
        self.assertEqual(len(store._pending), 1)
        digest, _ = store._pending[pair_code]
        self.assertEqual(len(digest), 32)
        self.assertNotIn(SYNTHETIC_IP_A.encode("utf-8"), digest)
        self.assertNotIn(SYNTHETIC_IP_A, repr(store._pending))
        self.assertNotIn(pair_code, repr(digest))

    def test_comparison_does_not_log(self) -> None:
        store = self.make_store()
        with patch.object(logging.Logger, "_log") as log_call:
            _, pair_code = store.create_pending(SYNTHETIC_IP_A)
            assert pair_code is not None
            store.compare_pending(pair_code, SYNTHETIC_IP_A)
        log_call.assert_not_called()


class IpFeasibilityAppTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_process_store_for_tests()
        self.addCleanup(reset_process_store_for_tests)
        app_path = Path(__file__).resolve().parent.parent / "ip_feasibility_app.py"
        self.app = AppTest.from_file(app_path, default_timeout=10)
        self.app.secrets = {
            ADMIN_PASSWORD_SECRET: ADMIN_PASSWORD,
            HMAC_SECRET_KEY: HMAC_SECRET,
        }
        self.app.run()

    def unlock(self, app: AppTest | None = None) -> None:
        target = app or self.app
        target.text_input[0].set_value(ADMIN_PASSWORD)
        target.button[0].click().run()

    def test_gate_hides_diagnostic_and_does_not_read_ip_before_auth(self) -> None:
        reader = Mock(return_value=SYNTHETIC_IP_A)
        with patch("ai.ip_feasibility.read_transient_ip", reader):
            self.app.run()
            output = rendered_text(self.app)
            self.assertIn("Administrative access is required", output)
            self.assertNotIn("Session signal", output)
            self.assertNotIn("available", output)
            reader.assert_not_called()

    def test_wrong_password_keeps_diagnostic_hidden(self) -> None:
        reader = Mock(return_value=SYNTHETIC_IP_A)
        with patch("ai.ip_feasibility.read_transient_ip", reader):
            self.app.text_input[0].set_value("wrong-password")
            self.app.button[0].click().run()
            output = rendered_text(self.app)
            self.assertNotIn("Session signal", output)
            self.assertIn("Administrative access is required", output)
            reader.assert_not_called()

    def test_missing_secrets_fail_closed_without_reading_ip(self) -> None:
        reader = Mock(return_value=SYNTHETIC_IP_A)
        app = AppTest.from_file(
            Path(__file__).resolve().parent.parent / "ip_feasibility_app.py",
            default_timeout=10,
        )
        with patch("ai.ip_feasibility.read_transient_ip", reader):
            app.run()
            output = rendered_text(app)
            self.assertIn("not configured", output)
            self.assertNotIn("Session signal", output)
            reader.assert_not_called()

    def test_authenticated_unavailable_and_available_statuses(self) -> None:
        with patch("ai.ip_feasibility.read_transient_ip", return_value=None):
            self.unlock()
            output = rendered_text(self.app)
            self.assertIn("`unavailable`", output)
            self.assertNotIn("None", output)

        reset_process_store_for_tests()
        app = AppTest.from_file(
            Path(__file__).resolve().parent.parent / "ip_feasibility_app.py",
            default_timeout=10,
        )
        app.secrets = {
            ADMIN_PASSWORD_SECRET: ADMIN_PASSWORD,
            HMAC_SECRET_KEY: HMAC_SECRET,
        }
        app.run()
        with patch(
            "ai.ip_feasibility.read_transient_ip", return_value=SYNTHETIC_IP_A
        ):
            self.unlock(app)
            output = rendered_text(app)
            self.assertIn("`available`", output)
            self.assertNotIn(SYNTHETIC_IP_A, output)

    def test_authenticated_exception_is_unavailable_and_safe(self) -> None:
        with patch(
            "ai.ip_feasibility.read_transient_ip", side_effect=RuntimeError("boom")
        ):
            # The public helper normally catches exceptions; verify the app path
            # does not dereference a raw value even if the patched helper raises.
            self.unlock()
            output = rendered_text(self.app)
            self.assertIn("`unavailable`", output)
            self.assertNotIn("boom", output)

    def test_same_session_comparison_in_app_displays_only_status(self) -> None:
        with patch(
            "ai.ip_feasibility.read_transient_ip", return_value=SYNTHETIC_IP_A
        ):
            self.unlock()
            self.app.button(key="ip_diag_start").click().run()
            output = rendered_text(self.app)
            self.assertIn("`available`", output)
            self.assertTrue(self.app.code)
            pair_code = self.app.code[0].value
            self.assertNotIn(SYNTHETIC_IP_A, output)

            self.app.text_input(key="ip_diag_join_code").set_value(pair_code)
            self.app.button[2].click().run()
            output = rendered_text(self.app)
            self.assertIn("`same`", output)
            self.assertNotIn(SYNTHETIC_IP_A, output)
            self.assertNotIn("sha256", output.lower())

    def test_different_network_comparison_in_app_displays_only_status(self) -> None:
        with patch(
            "ai.ip_feasibility.read_transient_ip", return_value=SYNTHETIC_IP_A
        ):
            self.unlock()
            self.app.button(key="ip_diag_start").click().run()
            pair_code = self.app.code[0].value

        other = AppTest.from_file(
            Path(__file__).resolve().parent.parent / "ip_feasibility_app.py",
            default_timeout=10,
        )
        other.secrets = {
            ADMIN_PASSWORD_SECRET: ADMIN_PASSWORD,
            HMAC_SECRET_KEY: HMAC_SECRET,
        }
        other.run()
        with patch(
            "ai.ip_feasibility.read_transient_ip", return_value=SYNTHETIC_IP_B
        ):
            self.unlock(other)
            other.text_input(key="ip_diag_join_code").set_value(pair_code)
            other.button[2].click().run()
            output = rendered_text(other)
            self.assertIn("`different`", output)
            self.assertNotIn(SYNTHETIC_IP_A, output)
            self.assertNotIn(SYNTHETIC_IP_B, output)

    def test_missing_process_state_in_app_is_inconclusive(self) -> None:
        with patch(
            "ai.ip_feasibility.read_transient_ip", return_value=SYNTHETIC_IP_A
        ):
            self.unlock()
            self.app.button(key="ip_diag_start").click().run()
            pair_code = self.app.code[0].value

        reset_process_store_for_tests()
        other = AppTest.from_file(
            Path(__file__).resolve().parent.parent / "ip_feasibility_app.py",
            default_timeout=10,
        )
        other.secrets = {
            ADMIN_PASSWORD_SECRET: ADMIN_PASSWORD,
            HMAC_SECRET_KEY: HMAC_SECRET,
        }
        other.run()
        with patch(
            "ai.ip_feasibility.read_transient_ip", return_value=SYNTHETIC_IP_A
        ):
            self.unlock(other)
            other.text_input(key="ip_diag_join_code").set_value(pair_code)
            other.button[2].click().run()
            output = rendered_text(other)
            self.assertIn("`inconclusive`", output)

    def test_authenticated_session_state_does_not_retain_password_or_ip(self) -> None:
        with patch(
            "ai.ip_feasibility.read_transient_ip", return_value=SYNTHETIC_IP_A
        ):
            self.unlock()
            self.app.button(key="ip_diag_start").click().run()
            pair_code = self.app.code[0].value
            self.app.text_input(key="ip_diag_join_code").set_value(pair_code)
            self.app.button[2].click().run()

        with self.assertRaises(KeyError):
            self.app.session_state["ip_diag_password"]
        for key in (
            "ip_diag_pair_code",
            "ip_diag_join_code",
            "ip_diag_comparison_status",
            "ip_diag_authenticated",
        ):
            try:
                value = self.app.session_state[key]
            except KeyError:
                continue
            self.assertNotIn(SYNTHETIC_IP_A, str(value))
        self.assertEqual(ip_feasibility.get_process_store(HMAC_SECRET).pending_count(), 0)


if __name__ == "__main__":
    unittest.main()
