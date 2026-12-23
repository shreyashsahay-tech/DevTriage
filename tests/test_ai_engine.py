"""Offline tests for diagnosis orchestration and deterministic classification."""

from __future__ import annotations

import logging
import unittest
from typing import Any
from unittest.mock import Mock, patch

from ai.config import AIConfig
from ai.engine import DiagnosisEngine, MAX_ERROR_LENGTH, MISSING_GEMINI_KEY_MESSAGE, classify_error
from ai.input_limits import (
    MAX_SOURCE_FILE_BYTES,
    MAX_TOTAL_INPUT_BYTES,
    MAX_TOTAL_SOURCE_BYTES,
    combined_input_bytes,
)
from ai.models import DiagnosisRequest, DiagnosisResult, DiagnosisStatus, SourceFileContext
from ai.providers.base import DiagnosisProvider
from core.scanner import ToolInfo


def sample_scan() -> dict[str, ToolInfo]:
    return {
        "Python": ToolInfo("Python", "python.exe", "3.12.0", "Python 3.12.0", True),
        "Node.js": ToolInfo("Node.js", "node.exe", "20.0.0", "v20.0.0", True),
        "npm": ToolInfo("npm", "npm.cmd", "10.0.0", "10.0.0", True),
    }


def scan_with_missing_java() -> dict[str, ToolInfo]:
    tools = sample_scan()
    tools["Java"] = ToolInfo("Java", None, None, None, False)
    tools["GCC"] = ToolInfo("GCC", None, None, None, False)
    tools["G++"] = ToolInfo("G++", None, None, None, False)
    return tools


class CapturingProvider(DiagnosisProvider):
    def __init__(self, result: DiagnosisResult | Exception | None = None) -> None:
        self.result = result or DiagnosisResult(
            status=DiagnosisStatus.SUCCESS,
            summary="Likely missing dependency based on the traceback.",
            confidence=0.8,
            limitations=["The project dependency files were not provided."],
        )
        self.request: DiagnosisRequest | None = None

    def diagnose(self, request: DiagnosisRequest) -> DiagnosisResult:
        self.request = request
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class DiagnosisEngineTests(unittest.TestCase):
    def test_valid_error_input_runs_diagnosis(self) -> None:
        provider = CapturingProvider()
        engine = DiagnosisEngine(config=AIConfig(gemini_api_key="test-key"), provider=provider)
        result = engine.diagnose("ModuleNotFoundError: No module named 'requests'", scan_results=sample_scan())
        self.assertEqual(result.status, DiagnosisStatus.SUCCESS)
        self.assertEqual(result.provider, "gemini")
        self.assertIsNotNone(provider.request)
        assert provider.request is not None
        self.assertEqual(provider.request.source_files, [])

    def test_source_files_are_passed_to_provider_unchanged(self) -> None:
        provider = CapturingProvider()
        engine = DiagnosisEngine(config=AIConfig(gemini_api_key="test-key"), provider=provider)
        source_files = [
            SourceFileContext(filename="main.py", language="Python", content="print('ok')"),
            SourceFileContext(filename="app.ts", language="TypeScript", content="console.log('ok');"),
        ]

        result = engine.diagnose("Example error", scan_results=sample_scan(), source_files=source_files)

        self.assertEqual(result.status, DiagnosisStatus.SUCCESS)
        assert provider.request is not None
        self.assertEqual(provider.request.source_files, source_files)
        self.assertIs(provider.request.source_files[0], source_files[0])
        self.assertIs(provider.request.source_files[1], source_files[1])

    def test_provider_receives_redacted_error_while_classification_uses_original(self) -> None:
        provider = CapturingProvider()
        engine = DiagnosisEngine(config=AIConfig(gemini_api_key="test-key"), provider=provider)
        raw_error = (
            "Traceback (most recent call last):\n"
            '  File "main.py", line 7, in <module>\n'
            '    API_KEY = "engine-secret-value"\n'
            "Authorization: Bearer engine-bearer-value\n"
            "NameError: name 'missing' is not defined"
        )
        expected_classification = classify_error(raw_error)

        with patch("ai.engine.classify_error", wraps=classify_error) as classify_spy:
            result = engine.diagnose(raw_error, include_environment=False)

        self.assertEqual(result.status, DiagnosisStatus.SUCCESS)
        classify_spy.assert_called_once_with(raw_error)
        assert provider.request is not None
        request = provider.request
        for secret in ("engine-secret-value", "engine-bearer-value"):
            self.assertNotIn(secret, request.error_text)
        self.assertIn('  File "main.py", line 7, in <module>', request.error_text)
        self.assertIn("Traceback (most recent call last):", request.error_text)
        self.assertIn("NameError: name 'missing' is not defined", request.error_text)
        self.assertEqual(
            request.environment_context["error_classification"], expected_classification
        )

    def test_redaction_does_not_log_raw_error_secrets(self) -> None:
        provider = CapturingProvider()
        engine = DiagnosisEngine(config=AIConfig(gemini_api_key="test-key"), provider=provider)
        secret = "log-check-secret-value"
        raw_error = f'API_KEY="{secret}"\nValueError: demo failure'

        with patch.object(logging.Logger, "_log") as log_call:
            result = engine.diagnose(raw_error, include_environment=False)

        self.assertEqual(result.status, DiagnosisStatus.SUCCESS)
        log_call.assert_not_called()
        assert provider.request is not None
        self.assertNotIn(secret, provider.request.error_text)
        self.assertIn("ValueError: demo failure", provider.request.error_text)

    def test_invalid_source_context_follows_existing_safe_validation_path(self) -> None:
        provider = CapturingProvider()
        engine = DiagnosisEngine(config=AIConfig(gemini_api_key="test-key"), provider=provider)

        result = engine.diagnose("Example error", scan_results=sample_scan(), source_files=[object()])  # type: ignore[list-item]

        self.assertEqual(result.status, DiagnosisStatus.ERROR)
        self.assertEqual(result.error_message, "Unable to validate diagnosis input safely.")
        self.assertIsNone(provider.request)

    def test_empty_and_excessively_long_inputs_do_not_scan_or_call_provider(self) -> None:
        scanned: list[bool] = []
        provider = CapturingProvider()
        engine = DiagnosisEngine(
            config=AIConfig(gemini_api_key="test-key"),
            provider=provider,
            scanner=lambda: scanned.append(True) or sample_scan(),
        )
        for text in ("  ", "x" * (MAX_ERROR_LENGTH + 1)):
            with self.subTest(length=len(text)):
                self.assertEqual(engine.diagnose(text).status, DiagnosisStatus.ERROR)
        self.assertEqual(scanned, [])
        self.assertIsNone(provider.request)

    def test_error_text_at_limit_is_accepted_and_admitted(self) -> None:
        provider = CapturingProvider()
        limiter = Mock()
        limiter.acquire.return_value = "lease"
        result = DiagnosisEngine(
            config=AIConfig(gemini_api_key="test-key"),
            provider=provider,
            usage_limiter=limiter,
        ).diagnose("x" * MAX_ERROR_LENGTH, include_environment=False)

        self.assertEqual(result.status, DiagnosisStatus.SUCCESS)
        limiter.acquire.assert_called_once_with()
        limiter.release.assert_called_once_with("lease")
        assert provider.request is not None
        self.assertEqual(len(provider.request.error_text), MAX_ERROR_LENGTH)

    def test_excessively_long_error_is_rejected_before_admission_and_provider(self) -> None:
        provider = CapturingProvider()
        limiter = Mock()
        result = DiagnosisEngine(
            config=AIConfig(gemini_api_key="test-key"),
            provider=provider,
            usage_limiter=limiter,
        ).diagnose("x" * (MAX_ERROR_LENGTH + 1), include_environment=False)

        self.assertEqual(result.status, DiagnosisStatus.ERROR)
        self.assertIn(str(MAX_ERROR_LENGTH), result.error_message or "")
        limiter.acquire.assert_not_called()
        self.assertIsNone(provider.request)

    def test_budget_validation_exception_is_safe_and_rejected_before_admission_and_provider(self) -> None:
        provider = CapturingProvider()
        limiter = Mock()
        with patch(
            "ai.engine.combined_input_budget_message",
            side_effect=RuntimeError("private validation detail"),
        ):
            result = DiagnosisEngine(
                config=AIConfig(gemini_api_key="test-key"),
                provider=provider,
                usage_limiter=limiter,
            ).diagnose("Example error", include_environment=False)

        self.assertEqual(result.status, DiagnosisStatus.ERROR)
        self.assertEqual(result.error_message, "Unable to validate diagnosis input safely.")
        self.assertNotIn("private validation detail", result.model_dump_json())
        limiter.acquire.assert_not_called()
        self.assertIsNone(provider.request)

    @staticmethod
    def _source_files_for_total_bytes(total_bytes: int) -> list[SourceFileContext]:
        first_size = min(total_bytes, MAX_SOURCE_FILE_BYTES)
        second_size = total_bytes - first_size
        files = [
            SourceFileContext(
                filename="first.py",
                language="Python",
                content="a" * first_size,
            )
        ]
        if second_size:
            files.append(
                SourceFileContext(
                    filename="second.py",
                    language="Python",
                    content="b" * second_size,
                )
            )
        return files

    def test_combined_budget_at_limit_is_accepted_and_admitted(self) -> None:
        source_total = MAX_TOTAL_INPUT_BYTES - MAX_ERROR_LENGTH
        self.assertLessEqual(source_total, MAX_TOTAL_SOURCE_BYTES)
        source_files = self._source_files_for_total_bytes(source_total)
        self.assertTrue(all(len(item.content.encode("utf-8")) <= MAX_SOURCE_FILE_BYTES for item in source_files))

        provider = CapturingProvider()
        limiter = Mock()
        limiter.acquire.return_value = "lease"
        result = DiagnosisEngine(
            config=AIConfig(gemini_api_key="test-key"),
            provider=provider,
            usage_limiter=limiter,
        ).diagnose(
            "x" * MAX_ERROR_LENGTH,
            source_files=source_files,
            include_environment=False,
        )

        self.assertEqual(result.status, DiagnosisStatus.SUCCESS)
        limiter.acquire.assert_called_once_with()
        limiter.release.assert_called_once_with("lease")
        assert provider.request is not None
        self.assertEqual(
            combined_input_bytes(provider.request.error_text, provider.request.source_files),
            MAX_TOTAL_INPUT_BYTES,
        )

    def test_combined_budget_over_limit_is_rejected_before_admission_and_provider(self) -> None:
        source_total = MAX_TOTAL_INPUT_BYTES - MAX_ERROR_LENGTH + 1
        self.assertLessEqual(source_total, MAX_TOTAL_SOURCE_BYTES)
        source_files = self._source_files_for_total_bytes(source_total)
        self.assertTrue(all(len(item.content.encode("utf-8")) <= MAX_SOURCE_FILE_BYTES for item in source_files))

        provider = CapturingProvider()
        limiter = Mock()
        result = DiagnosisEngine(
            config=AIConfig(gemini_api_key="test-key"),
            provider=provider,
            usage_limiter=limiter,
        ).diagnose(
            "x" * MAX_ERROR_LENGTH,
            source_files=source_files,
            include_environment=False,
        )

        self.assertEqual(result.status, DiagnosisStatus.ERROR)
        self.assertIn("112 KB", result.error_message or "")
        limiter.acquire.assert_not_called()
        self.assertIsNone(provider.request)

    def test_representative_error_classification(self) -> None:
        cases = (
            ("ModuleNotFoundError: No module named 'x'", "Python", "missing_dependency_or_import"),
            ("TypeError: Cannot read properties of undefined", "JavaScript/Node.js", "runtime_or_dependency_error"),
            ("fatal error: 'vector' file not found", "C++", "compile_or_link_error"),
            ("Something failed", "unknown", "unknown"),
        )
        for text, language, category in cases:
            with self.subTest(text=text):
                classification = classify_error(text)
                self.assertEqual(classification["language_or_tool"], language)
                self.assertEqual(classification["category"], category)
                self.assertIn("confidence", classification)

    def test_requested_language_examples_classify_without_any_api_key(self) -> None:
        examples = (
            ("Traceback (most recent call last):\\n  File \\\"main.py\\\", line 5\\nNameError: name 'name' is not defined", "Python", "runtime_or_application_error"),
            ("ReferenceError: userName is not defined\\n    at Object.<anonymous> (D:\\\\Projects\\\\app.js:4:13)", "JavaScript/Node.js", "runtime_or_dependency_error"),
            ("main.cpp:5:5: error: 'cout' was not declared in this scope", "C++", "compile_or_link_error"),
        )
        self.assertFalse(AIConfig().is_configured)
        for text, language, category in examples:
            with self.subTest(language=language):
                result = classify_error(text)
                self.assertEqual(result["language_or_tool"], language)
                self.assertEqual(result["category"], category)
                self.assertGreater(result["confidence"], 0)
                self.assertIn("confirm against supplied context", result["classification_note"])

    def test_context_and_request_use_existing_model_schema(self) -> None:
        provider = CapturingProvider()
        engine = DiagnosisEngine(config=AIConfig(gemini_api_key="test-key"), provider=provider)
        engine.diagnose("ModuleNotFoundError: demo", scan_results=sample_scan())
        request = provider.request
        self.assertIsInstance(request, DiagnosisRequest)
        assert request is not None
        self.assertEqual(request.environment_context["tools"]["Python"]["version"], "3.12.0")
        self.assertEqual(request.environment_context["error_classification"]["language_or_tool"], "Python")
        self.assertTrue(request.diagnostic_findings)
        self.assertIn("overall_assessment", request.deterministic_analysis)
        self.assertTrue(all(item.evidence_id for item in request.diagnostic_findings))

    def test_python_nameerror_excludes_unrelated_missing_java_from_all_ai_context(self) -> None:
        self._assert_unrelated_java_is_filtered(
            'Traceback (most recent call last):\n  File "main.py", line 4\nNameError: name \'missing\' is not defined',
            "Python",
        )

    def test_python_typeerror_traceback_excludes_unrelated_missing_java(self) -> None:
        self._assert_unrelated_java_is_filtered(
            'Traceback (most recent call last):\n  File "main.py", line 4\nTypeError: unsupported operand type(s)',
            "Python",
        )

    def test_javascript_referenceerror_excludes_unrelated_missing_java(self) -> None:
        self._assert_unrelated_java_is_filtered(
            "ReferenceError: value is not defined\n    at Object.<anonymous> (app.js:4:1)",
            "JavaScript/Node.js",
        )

    def _assert_unrelated_java_is_filtered(self, error_text: str, expected_language: str) -> None:
        provider = CapturingProvider()
        scan = scan_with_missing_java()
        original_names = list(scan)
        original_java = scan["Java"]
        result = DiagnosisEngine(
            config=AIConfig(gemini_api_key="test-key"), provider=provider
        ).diagnose(error_text, scan_results=scan)

        self.assertEqual(result.status, DiagnosisStatus.SUCCESS)
        assert provider.request is not None
        request = provider.request
        self.assertEqual(request.environment_context["error_classification"]["language_or_tool"], expected_language)
        self.assertNotIn("Java", request.environment_context["tools"])
        self.assertFalse(any(item.source == "diagnostics:Java" for item in request.diagnostic_findings))
        self.assertNotIn("Java", str(request.deterministic_analysis))
        self.assertEqual(list(scan), original_names)
        self.assertIs(scan["Java"], original_java)
        self.assertEqual(scan["Java"].status, "missing")

    def test_explicit_java_integration_context_preserves_java_finding(self) -> None:
        cases = (
            (
                'Traceback (most recent call last):\n  File "bridge.py", line 4\nPy4JJavaError: JVM exited',
                [],
            ),
            (
                "ReferenceError: bridge is not defined",
                [SourceFileContext(filename="bridge.js", language="JavaScript", content="connectToJVM();")],
            ),
        )
        for error_text, source_files in cases:
            with self.subTest(error_text=error_text):
                provider = CapturingProvider()
                result = DiagnosisEngine(
                    config=AIConfig(gemini_api_key="test-key"), provider=provider
                ).diagnose(error_text, scan_results=scan_with_missing_java(), source_files=source_files)
                self.assertEqual(result.status, DiagnosisStatus.SUCCESS)
                assert provider.request is not None
                self.assertIn("Java", provider.request.environment_context["tools"])
                self.assertTrue(any(
                    item.source == "diagnostics:Java"
                    for item in provider.request.diagnostic_findings
                ))
                self.assertIn("Java", str(provider.request.deterministic_analysis))

    def test_cpp_error_keeps_missing_compiler_toolchain_context(self) -> None:
        provider = CapturingProvider()
        result = DiagnosisEngine(
            config=AIConfig(gemini_api_key="test-key"), provider=provider
        ).diagnose(
            "main.cpp:4: error: 'value' was not declared in this scope",
            scan_results=scan_with_missing_java(),
        )
        self.assertEqual(result.status, DiagnosisStatus.SUCCESS)
        assert provider.request is not None
        request = provider.request
        self.assertIn("GCC", request.environment_context["tools"])
        self.assertIn("G++", request.environment_context["tools"])
        self.assertTrue(any(item.source == "diagnostics:GCC" for item in request.diagnostic_findings))
        self.assertTrue(any(item.source == "diagnostics:G++" for item in request.diagnostic_findings))
        self.assertNotIn("Java", request.environment_context["tools"])

    def test_engine_scans_when_results_are_omitted_and_filters_only_ai_context(self) -> None:
        provider = CapturingProvider()
        complete_scan = scan_with_missing_java()
        scanner = Mock(return_value=complete_scan)
        result = DiagnosisEngine(
            config=AIConfig(gemini_api_key="test-key"),
            provider=provider,
            scanner=scanner,
        ).diagnose('Traceback (most recent call last):\n  File "main.py", line 1\nNameError: x')

        self.assertEqual(result.status, DiagnosisStatus.SUCCESS)
        scanner.assert_called_once_with()
        self.assertIn("Java", complete_scan)
        assert provider.request is not None
        self.assertNotIn("Java", provider.request.environment_context["tools"])

    def test_environment_scanning_can_be_disabled_without_host_context(self) -> None:
        provider = CapturingProvider()
        scanner = Mock(return_value=scan_with_missing_java())
        source = SourceFileContext(filename="main.py", language="Python", content="print(missing)")
        result = DiagnosisEngine(
            config=AIConfig(gemini_api_key="test-key"),
            provider=provider,
            scanner=scanner,
        ).diagnose(
            "NameError: missing", source_files=[source], include_environment=False
        )

        self.assertEqual(result.status, DiagnosisStatus.SUCCESS)
        scanner.assert_not_called()
        assert provider.request is not None
        self.assertEqual(provider.request.environment_context, {
            "error_classification": provider.request.environment_context["error_classification"]
        })
        self.assertEqual(provider.request.environment_context["error_classification"]["language_or_tool"], "Python")
        self.assertEqual(provider.request.diagnostic_findings, [])
        self.assertEqual(provider.request.deterministic_analysis["problems"], [])
        self.assertEqual(provider.request.source_files, [source])

    def test_invalid_input_does_not_acquire_usage_lease(self) -> None:
        limiter = Mock()
        engine = DiagnosisEngine(config=AIConfig(gemini_api_key="test-key"), usage_limiter=limiter)
        result = engine.diagnose("  ", include_environment=False)
        self.assertEqual(result.status, DiagnosisStatus.ERROR)
        limiter.acquire.assert_not_called()

    def test_provider_failure_consumes_admission_and_releases_lease(self) -> None:
        provider = CapturingProvider(TimeoutError("timeout"))
        limiter = Mock()
        limiter.acquire.return_value = "lease"
        result = DiagnosisEngine(
            config=AIConfig(gemini_api_key="test-key"), provider=provider, usage_limiter=limiter
        ).diagnose("Example error", include_environment=False)
        self.assertEqual(result.status, DiagnosisStatus.ERROR)
        limiter.acquire.assert_called_once_with()
        limiter.release.assert_called_once_with("lease")

    def test_usage_protection_outage_blocks_provider(self) -> None:
        from ai.usage_limiter import UsageProtectionUnavailable

        provider = CapturingProvider()
        limiter = Mock()
        limiter.acquire.side_effect = UsageProtectionUnavailable("private backend detail")
        result = DiagnosisEngine(
            config=AIConfig(gemini_api_key="test-key"), provider=provider, usage_limiter=limiter
        ).diagnose("Example error", include_environment=False)
        self.assertEqual(result.status, DiagnosisStatus.UNAVAILABLE)
        self.assertIsNone(provider.request)
        self.assertNotIn("private backend detail", result.model_dump_json())

    def test_global_admission_rejection_blocks_provider(self) -> None:
        from ai.usage_limiter import UsageRejected

        provider = CapturingProvider()
        limiter = Mock()
        limiter.acquire.side_effect = UsageRejected("Daily diagnosis capacity has been reached.")
        result = DiagnosisEngine(
            config=AIConfig(gemini_api_key="test-key"), provider=provider, usage_limiter=limiter
        ).diagnose("Example error", include_environment=False)
        self.assertEqual(result.status, DiagnosisStatus.UNAVAILABLE)
        self.assertIsNone(provider.request)
        limiter.release.assert_not_called()

    def test_hourly_admission_rejection_is_unavailable_without_provider_or_release(self) -> None:
        from ai.usage_limiter import UsageRejected

        provider = CapturingProvider()
        limiter = Mock()
        limiter.acquire.side_effect = UsageRejected(
            "Hourly diagnosis capacity has been reached. Please try again later."
        )
        result = DiagnosisEngine(
            config=AIConfig(gemini_api_key="test-key"), provider=provider, usage_limiter=limiter
        ).diagnose("Example error", include_environment=False)

        self.assertEqual(result.status, DiagnosisStatus.UNAVAILABLE)
        self.assertEqual(
            result.error_message,
            "Hourly diagnosis capacity has been reached. Please try again later.",
        )
        self.assertIsNone(provider.request)
        limiter.release.assert_not_called()

    def test_release_failure_does_not_expose_sensitive_data(self) -> None:
        provider = CapturingProvider()
        limiter = Mock()
        limiter.acquire.return_value = "lease"
        limiter.release.side_effect = RuntimeError("private source and token material")
        result = DiagnosisEngine(
            config=AIConfig(gemini_api_key="test-key"), provider=provider, usage_limiter=limiter
        ).diagnose("Example error", include_environment=False)
        self.assertEqual(result.status, DiagnosisStatus.SUCCESS)
        serialized = result.model_dump_json()
        self.assertNotIn("private source", serialized)
        self.assertNotIn("token material", serialized)

    def test_dashboard_explicitly_disables_environment_scanning(self) -> None:
        provider = CapturingProvider()
        scanner = Mock(return_value=scan_with_missing_java())
        engine = DiagnosisEngine(
            config=AIConfig(gemini_api_key="test-key"),
            provider=provider,
            scanner=scanner,
        )
        result = engine.diagnose("NameError: missing", include_environment=False)

        self.assertEqual(result.status, DiagnosisStatus.SUCCESS)
        scanner.assert_not_called()
        assert provider.request is not None
        self.assertNotIn("tools", provider.request.environment_context)
        self.assertEqual(provider.request.diagnostic_findings, [])

    def test_missing_key_and_unavailable_provider_are_structured(self) -> None:
        missing = DiagnosisEngine(config=AIConfig()).diagnose("some failure", scan_results=sample_scan())
        self.assertEqual(missing.status, DiagnosisStatus.UNAVAILABLE)
        self.assertEqual(missing.error_message, MISSING_GEMINI_KEY_MESSAGE)

        unsupported = AIConfig.model_construct(provider="local", gemini_api_key=None)
        unavailable = DiagnosisEngine(config=unsupported).diagnose("some failure", scan_results=sample_scan())
        self.assertEqual(unavailable.status, DiagnosisStatus.UNAVAILABLE)
        self.assertIn("not available", unavailable.error_message or "")

    def test_missing_key_returns_exact_message_without_selecting_provider(self) -> None:
        factory = Mock()
        engine = DiagnosisEngine(
            config=AIConfig(gemini_api_key=" "),
            provider_factories={"gemini": factory},
        )
        result = engine.diagnose("a Python error", scan_results=sample_scan())
        self.assertEqual(result.status, DiagnosisStatus.UNAVAILABLE)
        self.assertEqual(result.error_message, MISSING_GEMINI_KEY_MESSAGE)
        factory.assert_not_called()

    def test_provider_failure_is_sanitized(self) -> None:
        provider = CapturingProvider(RuntimeError("sensitive provider response and test-key"))
        engine = DiagnosisEngine(config=AIConfig(gemini_api_key="test-key"), provider=provider)
        result = engine.diagnose("failure", scan_results=sample_scan())
        self.assertEqual(result.status, DiagnosisStatus.ERROR)
        self.assertNotIn("sensitive", result.model_dump_json())
        self.assertNotIn("test-key", result.model_dump_json())

    def test_provider_failure_result_is_sanitized(self) -> None:
        provider = CapturingProvider(DiagnosisResult(
            status=DiagnosisStatus.ERROR,
            summary="private provider content",
            error_message="private provider content",
        ))
        result = DiagnosisEngine(config=AIConfig(gemini_api_key="test-key"), provider=provider).diagnose(
            "failure", scan_results=sample_scan()
        )
        self.assertNotIn("private provider content", result.model_dump_json())

    def test_specific_sanitized_provider_message_is_preserved(self) -> None:
        provider = CapturingProvider(DiagnosisResult(
            status=DiagnosisStatus.ERROR,
            summary="Gemini request timed out.",
            error_message="Gemini request timed out.",
        ))
        result = DiagnosisEngine(config=AIConfig(gemini_api_key="test-key"), provider=provider).diagnose(
            "failure", scan_results=sample_scan()
        )
        self.assertEqual(result.error_message, "Gemini request timed out.")

    def test_token_limit_provider_message_is_preserved(self) -> None:
        message = "Gemini response reached the output-token limit and was incomplete."
        provider = CapturingProvider(DiagnosisResult(
            status=DiagnosisStatus.ERROR,
            summary=message,
            error_message=message,
        ))
        result = DiagnosisEngine(config=AIConfig(gemini_api_key="test-key"), provider=provider).diagnose(
            "failure", scan_results=sample_scan()
        )
        self.assertEqual(result.status, DiagnosisStatus.ERROR)
        self.assertEqual(result.error_message, message)

    def test_generic_provider_fallback_is_used_without_safe_message(self) -> None:
        provider = CapturingProvider(DiagnosisResult(status=DiagnosisStatus.ERROR))
        result = DiagnosisEngine(config=AIConfig(gemini_api_key="test-key"), provider=provider).diagnose(
            "failure", scan_results=sample_scan()
        )
        self.assertEqual(result.error_message, "AI provider could not complete the diagnosis.")


if __name__ == "__main__":
    unittest.main()

