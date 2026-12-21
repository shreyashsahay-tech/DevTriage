"""Offline tests for diagnosis orchestration and deterministic classification."""

from __future__ import annotations

import unittest
from typing import Any

from ai.config import AIConfig
from ai.engine import DiagnosisEngine, MAX_ERROR_LENGTH, classify_error
from ai.models import DiagnosisRequest, DiagnosisResult, DiagnosisStatus
from ai.providers.base import DiagnosisProvider
from core.scanner import ToolInfo


def sample_scan() -> dict[str, ToolInfo]:
    return {
        "Python": ToolInfo("Python", "python.exe", "3.12.0", "Python 3.12.0", True),
        "Node.js": ToolInfo("Node.js", "node.exe", "20.0.0", "v20.0.0", True),
        "npm": ToolInfo("npm", "npm.cmd", "10.0.0", "10.0.0", True),
    }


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

    def test_missing_key_and_unavailable_provider_are_structured(self) -> None:
        missing = DiagnosisEngine(config=AIConfig()).diagnose("some failure", scan_results=sample_scan())
        self.assertEqual(missing.status, DiagnosisStatus.UNAVAILABLE)
        self.assertIn("not configured", missing.error_message or "")

        unsupported = AIConfig.model_construct(provider="local", gemini_api_key=None)
        unavailable = DiagnosisEngine(config=unsupported).diagnose("some failure", scan_results=sample_scan())
        self.assertEqual(unavailable.status, DiagnosisStatus.UNAVAILABLE)
        self.assertIn("not available", unavailable.error_message or "")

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


if __name__ == "__main__":
    unittest.main()

