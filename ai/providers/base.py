"""Provider-independent contract for diagnosis implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ai.models import DiagnosisRequest, DiagnosisResult


class DiagnosisProvider(ABC):
    """Base interface implemented by remote or local diagnosis providers."""

    @abstractmethod
    def diagnose(self, request: DiagnosisRequest) -> DiagnosisResult:
        """Return a structured diagnosis for the supplied request."""
        raise NotImplementedError

