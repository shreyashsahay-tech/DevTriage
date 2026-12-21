"""Orchestration for evidence-based developer error diagnosis."""

from __future__ import annotations

import platform
import re
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import ValidationError

from ai.config import AIConfig
from ai.models import DiagnosisRequest, DiagnosisResult, DiagnosisStatus, EvidenceItem, SourceFileContext
from ai.providers.base import DiagnosisProvider
from ai.providers.gemini import GeminiDiagnosisProvider
from core.analyzer import analyze_diagnostics
from core.diagnostics import DiagnosticsEngine
from core.scanner import ToolInfo, run_full_scan


MAX_ERROR_LENGTH = 20_000
MISSING_GEMINI_KEY_MESSAGE = (
    "Gemini API key is not configured. Add GEMINI_API_KEY to your .env file "
    "to enable AI diagnosis."
)
SAFE_PROVIDER_MESSAGES = {
    MISSING_GEMINI_KEY_MESSAGE,
    "Gemini authentication failed; check the configured API key.",
    "Gemini rate limit reached; try again later.",
    "Gemini request timed out.",
    "Gemini network request failed.",
    "Gemini returned a malformed or incomplete diagnosis.",
    "Gemini returned an empty or blocked response.",
    "Gemini response did not contain a successful diagnosis.",
    "Gemini diagnosis failed.",
}


class DiagnosisEngine:
    """Collect context, classify an error, and call a configured provider."""

    def __init__(
        self,
        *,
        config: AIConfig | None = None,
        provider: DiagnosisProvider | None = None,
        provider_factories: Mapping[str, Callable[[AIConfig], DiagnosisProvider]] | None = None,
        scanner: Callable[[], dict[str, ToolInfo]] = run_full_scan,
    ) -> None:
        self._config = config
        self._provider = provider
        self._provider_factories = dict(provider_factories or {"gemini": GeminiDiagnosisProvider})
        self._scanner = scanner

    def diagnose(
        self,
        error_text: str,
        *,
        scan_results: dict[str, ToolInfo] | None = None,
        source_files: list[SourceFileContext] | None = None,
    ) -> DiagnosisResult:
        """Diagnose an error using supplied or freshly collected scan results."""
        if not isinstance(error_text, str) or not error_text.strip():
            return self._failure(DiagnosisStatus.ERROR, "Enter an error message to diagnose.")
        if len(error_text) > MAX_ERROR_LENGTH:
            return self._failure(
                DiagnosisStatus.ERROR,
                f"Error input is too long; the limit is {MAX_ERROR_LENGTH} characters.",
            )

        cleaned_error = error_text.strip()
        classification = classify_error(cleaned_error)
        try:
            tools = scan_results if scan_results is not None else self._scanner()
            diagnostics = DiagnosticsEngine(tools).run_full_analysis()
            deterministic = analyze_diagnostics(tools, diagnostics.findings).to_dict()
            request = DiagnosisRequest(
                error_text=cleaned_error,
                environment_context={
                    "operating_system": platform.system(),
                    "platform_release": platform.release(),
                    "architecture": platform.machine(),
                    "tools": {
                        name: {
                            "path": info.path,
                            "version": info.version,
                            "healthy": info.healthy,
                            "status": info.status,
                        }
                        for name, info in tools.items()
                    },
                    "error_classification": classification,
                },
                diagnostic_findings=[
                    EvidenceItem(
                        source=f"diagnostics:{finding.tool}",
                        detail=finding.message,
                        evidence_id=f"finding-{index}",
                    )
                    for index, finding in enumerate(diagnostics.findings, start=1)
                ],
                deterministic_analysis=deterministic,
                source_files=source_files or [],
            )
        except Exception:
            return self._failure(DiagnosisStatus.ERROR, "Unable to collect environment diagnostics safely.")

        try:
            config = self._config or AIConfig.from_env()
        except (ValidationError, ValueError, TypeError):
            return self._failure(DiagnosisStatus.UNAVAILABLE, "AI provider configuration is invalid or unavailable.")
        if self._provider is None and config.provider not in self._provider_factories:
            return self._failure(
                DiagnosisStatus.UNAVAILABLE,
                f"AI provider '{config.provider}' is not available.",
                provider=config.provider,
            )
        if self._provider is None and not config.is_configured:
            return self._failure(
                DiagnosisStatus.UNAVAILABLE,
                MISSING_GEMINI_KEY_MESSAGE if config.provider == "gemini" else f"AI provider '{config.provider}' is not configured; check its local configuration.",
                provider=config.provider,
            )

        provider = self._provider
        if provider is None:
            factory = self._provider_factories.get(config.provider)
            if factory is None:
                return self._failure(
                    DiagnosisStatus.UNAVAILABLE,
                    f"AI provider '{config.provider}' is not available.",
                    provider=config.provider,
                )
            try:
                provider = factory(config)
            except Exception:
                return self._failure(DiagnosisStatus.UNAVAILABLE, "AI provider could not be initialized.", provider=config.provider)

        try:
            response = provider.diagnose(request)
            if isinstance(response, DiagnosisResult):
                validated = DiagnosisResult.model_validate(response.model_dump())
            elif isinstance(response, dict):
                validated = DiagnosisResult.model_validate(response)
            else:
                return self._failure(DiagnosisStatus.ERROR, "AI provider returned an invalid diagnosis.", provider=config.provider)
            if validated.status == DiagnosisStatus.SUCCESS:
                return validated.model_copy(update={"provider": validated.provider or config.provider})
            # Preserve only messages emitted by the provider's sanitized error contract.
            safe_message = validated.error_message
            if safe_message not in SAFE_PROVIDER_MESSAGES:
                safe_message = validated.summary if validated.summary in SAFE_PROVIDER_MESSAGES else None
            safe_message = safe_message or "AI provider could not complete the diagnosis."
            return self._failure(
                validated.status,
                safe_message,
                provider=config.provider,
            )
        except Exception:
            return self._failure(DiagnosisStatus.ERROR, "AI diagnosis failed; try again later.", provider=config.provider)

    @staticmethod
    def _failure(
        status: DiagnosisStatus,
        message: str,
        *,
        provider: str | None = None,
    ) -> DiagnosisResult:
        """Create a sanitized failure response."""
        return DiagnosisResult(status=status, summary=message, error_message=message, provider=provider)


def classify_error(error_text: str) -> dict[str, Any]:
    """Classify common error signatures with explicit confidence and uncertainty."""
    patterns: tuple[tuple[str, str, str, str, float], ...] = (
        (r"ReferenceError|TypeError:|SyntaxError:|Cannot find module|ERR_MODULE_NOT_FOUND|npm ERR!", "JavaScript/Node.js", "runtime_or_dependency_error", "medium", 0.75),
        (r"ModuleNotFoundError|ImportError", "Python", "missing_dependency_or_import", "high", 0.9),
        (r"Traceback \(most recent call last\)|\b(?:ValueError|TypeError|KeyError|AttributeError|IndexError|RuntimeError)\b", "Python", "runtime_or_application_error", "medium", 0.7),
        (r"fatal error:|undefined reference|error:.*(?:expected|no matching function|was not declared)|std::", "C++", "compile_or_link_error", "medium", 0.75),
    )
    for expression, language, category, severity, confidence in patterns:
        if re.search(expression, error_text, re.IGNORECASE):
            return {
                "language_or_tool": language,
                "category": category,
                "severity": severity,
                "confidence": confidence,
                "classification_note": "Likely classification from common error text; confirm against supplied context.",
            }
    return {
        "language_or_tool": "unknown",
        "category": "unknown",
        "severity": "unknown",
        "confidence": 0.0,
        "classification_note": "Insufficient signature evidence for a reliable classification.",
    }


def diagnose_error(
    error_text: str,
    *,
    scan_results: dict[str, ToolInfo] | None = None,
    **engine_options: Any,
) -> DiagnosisResult:
    """Convenience entry point for a one-off diagnosis."""
    return DiagnosisEngine(**engine_options).diagnose(error_text, scan_results=scan_results)
