"""Gemini implementation of the diagnosis provider contract."""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from ai.config import AIConfig
from ai.models import DiagnosisRequest, DiagnosisResult, DiagnosisStatus
from ai.providers.base import DiagnosisProvider


SYSTEM_INSTRUCTION = """You are a careful developer-environment diagnosis assistant.
Use only the supplied error text, environment context, diagnostic findings, and
deterministic analysis. Ground conclusions in evidence and distinguish
confirmed facts from hypotheses in explanations. Do not invent environment
details. State uncertainty and limitations when evidence is insufficient. Give
actionable, technically accurate fixes. Commands are suggestions for a human;
never execute commands. Return only data matching the requested schema."""


class GeminiDiagnosisProvider(DiagnosisProvider):
    """Call Gemini using the official Google Gen AI SDK and strict JSON output."""

    def __init__(self, config: AIConfig, client: Any | None = None) -> None:
        self.config = config
        self._client = client

    def diagnose(self, request: DiagnosisRequest) -> DiagnosisResult:
        """Return validated diagnosis data or a safe structured failure result."""
        if not self.config.is_configured or self.config.gemini_api_key is None:
            return self._failure(DiagnosisStatus.UNAVAILABLE, "Gemini API key is not configured.")

        try:
            from google.genai import types
            client = self._client or self._create_client(types)

            response = client.models.generate_content(
                model=self.config.gemini_model,
                contents=json.dumps(request.model_dump(mode="json"), ensure_ascii=False),
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    response_schema=DiagnosisResult,
                ),
            )
            response_text = getattr(response, "text", None)
            if not isinstance(response_text, str) or not response_text.strip():
                return self._failure(DiagnosisStatus.ERROR, "Gemini returned an empty or blocked response.")

            payload = json.loads(response_text)
            required_fields = {
                "status", "summary", "confidence", "root_causes",
                "evidence", "recommendations", "limitations",
            }
            if not isinstance(payload, dict) or not required_fields.issubset(payload):
                return self._failure(DiagnosisStatus.ERROR, "Gemini returned a malformed or incomplete diagnosis.")
            result = DiagnosisResult.model_validate(payload)
            if result.status != DiagnosisStatus.SUCCESS:
                return self._failure(DiagnosisStatus.ERROR, "Gemini response did not contain a successful diagnosis.")
            return result.model_copy(update={"provider": "gemini", "error_message": None})
        except Exception as exc:  # SDK exception classes vary across supported versions.
            return self._classify_error(exc)

    def _create_client(self, types: Any) -> Any:
        """Create an SDK client without retaining or displaying the credential."""
        from google import genai

        return genai.Client(
            api_key=self.config.gemini_api_key.get_secret_value(),
            http_options=types.HttpOptions(timeout=int(self.config.timeout_seconds * 1000)),
        )

    @staticmethod
    def _classify_error(exc: Exception) -> DiagnosisResult:
        """Map provider and transport failures to safe, non-sensitive messages."""
        name = type(exc).__name__.lower()
        status_code = getattr(exc, "status_code", None)
        if status_code is None:
            status_code = getattr(exc, "code", None)
        if status_code is None:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
        if status_code in (401, 403) or "permissiondenied" in name or "unauthenticated" in name:
            return GeminiDiagnosisProvider._failure(DiagnosisStatus.UNAVAILABLE, "Gemini authentication failed; check the configured API key.")
        if status_code == 429 or "resourceexhausted" in name or "ratelimit" in name:
            return GeminiDiagnosisProvider._failure(DiagnosisStatus.UNAVAILABLE, "Gemini rate limit reached; try again later.")
        if isinstance(exc, TimeoutError) or "timeout" in name:
            return GeminiDiagnosisProvider._failure(DiagnosisStatus.ERROR, "Gemini request timed out.")
        if isinstance(exc, (ConnectionError, OSError)) or any(word in name for word in ("transport", "connect", "httpx", "apierror")):
            return GeminiDiagnosisProvider._failure(DiagnosisStatus.ERROR, "Gemini network request failed.")
        if isinstance(exc, (ValidationError, ValueError, TypeError, json.JSONDecodeError)):
            return GeminiDiagnosisProvider._failure(DiagnosisStatus.ERROR, "Gemini returned a malformed or incomplete diagnosis.")
        return GeminiDiagnosisProvider._failure(DiagnosisStatus.ERROR, "Gemini diagnosis failed.")

    @staticmethod
    def _failure(status: DiagnosisStatus, message: str) -> DiagnosisResult:
        """Build a consistent failure result without provider exception details."""
        return DiagnosisResult(status=status, summary=message, provider="gemini", error_message=message)

