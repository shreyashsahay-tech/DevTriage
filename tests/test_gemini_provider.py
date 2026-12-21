"""Mocked tests for the Gemini diagnosis provider; no network calls are made."""

from __future__ import annotations

import json
from importlib.metadata import version
import sys
import types as py_types
import unittest
from unittest.mock import Mock, patch

from google.genai import errors as genai_errors
from google.genai import types as genai_types

from ai.config import AIConfig
from ai.models import DiagnosisRequest, DiagnosisResult, DiagnosisStatus
from ai.providers.base import DiagnosisProvider
from ai.providers.gemini import GeminiDiagnosisProvider


class GeminiProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AIConfig(gemini_api_key="temporary-test-secret", timeout_seconds=12)
        self.request = DiagnosisRequest(
            error_text="ModuleNotFoundError: demo",
            environment_context={"os": "Windows"},
            deterministic_analysis={"assessment": "issues"},
        )
        self.client = Mock()
        self.client.models = Mock()
        self.modules = self._fake_sdk_modules()

    @staticmethod
    def _fake_sdk_modules() -> dict[str, object]:
        google_pkg = py_types.ModuleType("google")
        google_pkg.__path__ = []
        genai_pkg = py_types.ModuleType("google.genai")
        genai_pkg.__path__ = []
        genai_pkg.Client = Mock()
        sdk_types = py_types.ModuleType("google.genai.types")
        sdk_types.GenerateContentConfig = lambda **kwargs: kwargs
        sdk_types.HttpOptions = lambda **kwargs: kwargs
        genai_pkg.types = sdk_types
        google_pkg.genai = genai_pkg
        return {"google": google_pkg, "google.genai": genai_pkg, "google.genai.types": sdk_types}

    def run_with_response(self, response_text: str | None):
        response = py_types.SimpleNamespace(text=response_text)
        self.client.models.generate_content.return_value = response
        with patch.dict(sys.modules, self.modules):
            return GeminiDiagnosisProvider(self.config, self.client).diagnose(self.request)

    def test_provider_implements_contract_and_validates_success(self) -> None:
        self.assertIsInstance(GeminiDiagnosisProvider(self.config, self.client), DiagnosisProvider)
        payload = {
            "status": "success",
            "summary": "The module is unavailable in the active environment.",
            "confidence": 0.9,
            "root_causes": [{"title": "Missing dependency", "explanation": "Hypothesis supported by the error.", "confidence": 0.9, "evidence_refs": []}],
            "evidence": [],
            "recommendations": [{"text": "Check the active environment.", "priority": 1}],
            "limitations": [],
        }
        result = self.run_with_response(json.dumps(payload))
        self.assertEqual(result.status, DiagnosisStatus.SUCCESS)
        self.assertEqual(result.provider, "gemini")
        args = self.client.models.generate_content.call_args.kwargs
        sent = json.loads(args["contents"])
        self.assertEqual(sent["error_text"], self.request.error_text)
        self.assertEqual(sent["environment_context"], {"os": "Windows"})
        self.assertEqual(sent["deterministic_analysis"], {"assessment": "issues"})
        self.assertEqual(args["config"]["response_mime_type"], "application/json")
        self.assertIn("never execute commands", args["config"]["system_instruction"])

    def test_missing_key_is_unavailable(self) -> None:
        config = AIConfig()
        result = GeminiDiagnosisProvider(config, self.client).diagnose(self.request)
        self.assertEqual(result.status, DiagnosisStatus.UNAVAILABLE)
        self.client.models.generate_content.assert_not_called()

    def test_empty_and_malformed_responses_are_safe_errors(self) -> None:
        for text in (None, "", "{bad json}", '{"status":"success"}'):
            result = self.run_with_response(text)
            self.assertEqual(result.status, DiagnosisStatus.ERROR)
            self.assertIsNotNone(result.error_message)

    def test_auth_rate_limit_timeout_and_network_errors_are_sanitized(self) -> None:
        class PermissionDeniedError(Exception):
            status_code = 403

        class ResourceExhaustedError(Exception):
            status_code = 429

        cases = (
            (PermissionDeniedError("secret detail"), DiagnosisStatus.UNAVAILABLE),
            (ResourceExhaustedError("secret detail"), DiagnosisStatus.UNAVAILABLE),
            (TimeoutError("secret detail"), DiagnosisStatus.ERROR),
            (ConnectionError("secret detail"), DiagnosisStatus.ERROR),
        )
        for exc, expected in cases:
            with self.subTest(error=type(exc).__name__):
                self.client.models.generate_content.side_effect = exc
                with patch.dict(sys.modules, self.modules):
                    result = GeminiDiagnosisProvider(self.config, self.client).diagnose(self.request)
                self.assertEqual(result.status, expected)
                self.assertNotIn("secret detail", result.model_dump_json())
                self.client.models.generate_content.side_effect = None

    def test_api_key_never_appears_in_result(self) -> None:
        secret = self.config.gemini_api_key.get_secret_value()
        result = GeminiDiagnosisProvider(self.config, self.client).diagnose(self.request)
        self.assertNotIn(secret, repr(result))
        self.assertNotIn(secret, result.model_dump_json())

    def test_installed_sdk_312_types_accept_adapter_configuration(self) -> None:
        self.assertEqual(version("google-genai"), "3.12.0")
        timeout_options = genai_types.HttpOptions(timeout=12000)
        self.assertEqual(timeout_options.timeout, 12000)
        config = genai_types.GenerateContentConfig(
            system_instruction="test instructions",
            response_mime_type="application/json",
            response_schema=DiagnosisResult,
        )
        self.assertEqual(config.response_mime_type, "application/json")
        self.assertIsNotNone(config.response_schema)

    def test_installed_sdk_error_codes_are_classified_without_details(self) -> None:
        cases = (
            (genai_errors.ClientError(401, {"message": "private credential detail"}), DiagnosisStatus.UNAVAILABLE),
            (genai_errors.ClientError(403, {"message": "private credential detail"}), DiagnosisStatus.UNAVAILABLE),
            (genai_errors.ClientError(429, {"message": "private quota detail"}), DiagnosisStatus.UNAVAILABLE),
            (genai_errors.ServerError(503, {"message": "private server detail"}), DiagnosisStatus.ERROR),
        )
        for exc, expected in cases:
            with self.subTest(code=exc.code):
                result = GeminiDiagnosisProvider._classify_error(exc)
                self.assertEqual(result.status, expected)
                encoded = result.model_dump_json()
                self.assertNotIn("private", encoded)
                self.assertNotIn(str(exc.code), encoded)


if __name__ == "__main__":
    unittest.main()

