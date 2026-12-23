"""Validated data models for the synthetic diagnosis quality benchmark."""

from __future__ import annotations

import re
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from ai.models import SourceFileContext


SUPPORTED_SCHEMA_VERSION = 1

Difficulty = Literal["easy", "medium", "hard"]


def _validate_case_id(value: str, field_name: str) -> str:
    if not value.strip():
        raise ValueError(f"{field_name} must not be blank.")
    return value


def _validate_schema_version(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value != SUPPORTED_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version {value!r}; expected {SUPPORTED_SCHEMA_VERSION}."
        )
    return value


class BenchmarkModel(BaseModel):
    """Strict immutable base for benchmark data."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class BenchmarkInput(BenchmarkModel):
    """Synthetic error text and optional source files for one benchmark case."""

    error_text: str = Field(min_length=1)
    source_files: list[SourceFileContext] = Field(default_factory=list)

    @field_validator("error_text")
    @classmethod
    def validate_error_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("error_text must not be blank.")
        return value


class ExpectedDiagnosis(BenchmarkModel):
    """Conceptual gold labels for evaluating a diagnosis.

    Each evidence or fix concept is a group of acceptable terms: matching any
    term in a group satisfies that concept. Forbidden command patterns are
    validated regular expressions for later deterministic scoring.
    ``expect_uncertainty`` is mutually exclusive with definite gold labels so
    ambiguous cases cannot also assert a root cause.
    """

    root_cause_labels: list[str] = Field(default_factory=list)
    acceptable_root_cause_aliases: list[str] = Field(default_factory=list)
    required_evidence_concepts: list[list[str]] = Field(default_factory=list)
    expected_fix_concepts: list[list[str]] = Field(default_factory=list)
    forbidden_claims: list[str] = Field(default_factory=list)
    forbidden_command_patterns: list[str] = Field(default_factory=list)
    expect_uncertainty: bool = False

    @field_validator("root_cause_labels", "acceptable_root_cause_aliases", "forbidden_claims")
    @classmethod
    def validate_text_lists(cls, value: list[str], info: ValidationInfo) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError(f"{info.field_name} must not contain blank values.")
        return value

    @field_validator("required_evidence_concepts", "expected_fix_concepts")
    @classmethod
    def validate_concept_groups(cls, value: list[list[str]], info: ValidationInfo) -> list[list[str]]:
        for index, group in enumerate(value):
            if not group:
                raise ValueError(f"{info.field_name}[{index}] must contain at least one term.")
            if any(not term.strip() for term in group):
                raise ValueError(f"{info.field_name}[{index}] must not contain blank terms.")
        return value

    @field_validator("forbidden_command_patterns")
    @classmethod
    def validate_forbidden_command_patterns(cls, value: list[str]) -> list[str]:
        for index, pattern in enumerate(value):
            if not pattern.strip():
                raise ValueError(
                    f"forbidden_command_patterns[{index}] must not be blank."
                )
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(
                    f"forbidden_command_patterns[{index}] is not a valid regular expression: {exc}"
                ) from None
        return value

    @model_validator(mode="after")
    def validate_expected_outcome(self) -> Self:
        if self.expect_uncertainty and self.root_cause_labels:
            raise ValueError(
                "expect_uncertainty=True cannot be combined with root_cause_labels."
            )
        if not self.root_cause_labels and not self.expect_uncertainty:
            raise ValueError(
                "Expected diagnosis requires root_cause_labels or expect_uncertainty=True."
            )
        if self.acceptable_root_cause_aliases and not self.root_cause_labels:
            raise ValueError(
                "acceptable_root_cause_aliases requires at least one root_cause_labels value."
            )
        return self


class BenchmarkCase(BenchmarkModel):
    """One synthetic diagnosis quality benchmark case."""

    schema_version: int
    id: str = Field(min_length=1, max_length=100)
    language: str = Field(min_length=1, max_length=50)
    difficulty: Difficulty
    tags: list[str] = Field(default_factory=list)
    input: BenchmarkInput
    expected: ExpectedDiagnosis

    @field_validator("schema_version")
    @classmethod
    def validate_schema_version(cls, value: int) -> int:
        return _validate_schema_version(value)

    @field_validator("id", "language")
    @classmethod
    def validate_required_text(cls, value: str, info: ValidationInfo) -> str:
        return _validate_case_id(value, info.field_name)

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, value: list[str]) -> list[str]:
        if any(not tag.strip() for tag in value):
            raise ValueError("tags must not contain blank values.")
        return value


class BenchmarkDataset(BenchmarkModel):
    """Validated collection of unique benchmark cases."""

    schema_version: int
    cases: list[BenchmarkCase] = Field(min_length=1)

    @field_validator("schema_version")
    @classmethod
    def validate_schema_version(cls, value: int) -> int:
        return _validate_schema_version(value)

    @model_validator(mode="after")
    def validate_unique_case_ids(self) -> Self:
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"Duplicate case ID: {case.id!r}.")
            seen.add(case.id)
        return self
