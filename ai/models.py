"""Validated data models shared by diagnosis providers and the application."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DiagnosisStatus(str, Enum):
    """Outcome of a diagnosis request."""

    SUCCESS = "success"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


class DiagnosisModel(BaseModel):
    """Base for immutable, validated diagnosis data structures."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class EvidenceItem(DiagnosisModel):
    """A fact supplied to or returned by the diagnosis engine."""

    source: str = Field(min_length=1)
    detail: str = Field(min_length=1)
    evidence_id: str = Field(min_length=1)


class SourceFileContext(DiagnosisModel):
    """Text from a source file supplied as context for a diagnosis."""

    filename: str = Field(min_length=1, max_length=255)
    language: str = Field(min_length=1, max_length=50)
    content: str = Field(min_length=1)


class RootCause(DiagnosisModel):
    """A proposed cause supported by references to evidence items."""

    title: str = Field(min_length=1)
    explanation: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_refs: list[str] = Field(default_factory=list)


class Recommendation(DiagnosisModel):
    """A suggested action; commands are informational and never executed here."""

    text: str = Field(min_length=1)
    priority: int = Field(ge=1, description="1 is highest priority; larger values are lower priority.")
    commands: list[str] = Field(default_factory=list)
    verification_steps: list[str] = Field(default_factory=list)


class DiagnosisRequest(DiagnosisModel):
    """Input context for a provider-independent diagnosis operation."""

    error_text: str = Field(min_length=1)
    environment_context: dict[str, Any] = Field(default_factory=dict)
    diagnostic_findings: list[EvidenceItem] = Field(default_factory=list)
    deterministic_analysis: dict[str, Any] = Field(default_factory=dict)
    source_files: list[SourceFileContext] = Field(default_factory=list)


class DiagnosisResult(DiagnosisModel):
    """Structured diagnosis response, including provider or error metadata."""

    status: DiagnosisStatus
    summary: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    root_causes: list[RootCause] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    provider: str | None = None
    error_message: str | None = None

