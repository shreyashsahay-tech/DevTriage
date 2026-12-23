"""Offline scripted diagnosis provider and deterministic fixture results."""

from __future__ import annotations

from collections.abc import Mapping

from ai.models import (
    DiagnosisRequest,
    DiagnosisResult,
    DiagnosisStatus,
    EvidenceItem,
    Recommendation,
    RootCause,
)
from ai.providers.base import DiagnosisProvider
from benchmarks.schema import BenchmarkDataset


SCRIPTED_DIAGNOSIS_RESULT = DiagnosisResult(
    status=DiagnosisStatus.SUCCESS,
    summary="Offline scripted benchmark fixture; no live model was called.",
    confidence=0.0,
    root_causes=[
        RootCause(
            title="Scripted fixture cause",
            explanation="Predetermined benchmark fixture used only to verify pipeline behavior.",
            confidence=0.0,
            evidence_refs=["fixture-1"],
        )
    ],
    evidence=[
        EvidenceItem(
            source="scripted:fixture",
            detail="Fixed offline benchmark evidence.",
            evidence_id="fixture-1",
        )
    ],
    recommendations=[
        Recommendation(
            text="Treat this as a pipeline fixture, not a real diagnosis.",
            priority=1,
        )
    ],
    limitations=[
        "Scripted output does not measure Gemini accuracy or diagnosis quality.",
    ],
)


class ScriptedProvider(DiagnosisProvider):
    """Return predetermined fixtures keyed by benchmark case ID and capture requests.

    Fixtures are supplied as a ``Mapping`` from case ID to ``DiagnosisResult``,
    so fixture IDs are unique by the mapping key contract. Constructor
    validation also rejects blank keys, non-result values, and custom mappings
    that yield duplicate keys. Captured requests live in ``requests``; callers
    that reuse a provider across runs must clear a case capture before that case
    executes again.
    """

    def __init__(self, fixtures: Mapping[str, DiagnosisResult]) -> None:
        if not isinstance(fixtures, Mapping):
            raise TypeError("ScriptedProvider fixtures must be a mapping keyed by case ID.")
        if not fixtures:
            raise ValueError("ScriptedProvider requires at least one fixture.")
        validated: dict[str, DiagnosisResult] = {}
        for case_id, result in fixtures.items():
            if not isinstance(case_id, str):
                raise TypeError("ScriptedProvider fixture case IDs must be strings.")
            if not case_id.strip():
                raise ValueError(
                    "ScriptedProvider fixture case IDs must be non-blank strings."
                )
            if not isinstance(result, DiagnosisResult):
                raise TypeError(
                    f"ScriptedProvider fixture for case {case_id!r} must be a DiagnosisResult."
                )
            if case_id in validated:
                raise ValueError(f"Duplicate scripted fixture for case {case_id!r}.")
            validated[case_id] = result
        self._fixtures = validated
        self._active_case_id: str | None = None
        self.requests: dict[str, DiagnosisRequest] = {}

    @property
    def case_ids(self) -> frozenset[str]:
        """Return the case IDs with configured fixtures."""
        return frozenset(self._fixtures)

    def select_case(self, case_id: str) -> None:
        """Select the fixture returned for the next provider call."""
        if case_id not in self._fixtures:
            raise KeyError(f"No scripted fixture is configured for case {case_id!r}.")
        self._active_case_id = case_id

    def diagnose(self, request: DiagnosisRequest) -> DiagnosisResult:
        """Capture the request and return the selected deterministic fixture."""
        if self._active_case_id is None:
            raise RuntimeError("Select a benchmark case before calling diagnose().")
        self.requests[self._active_case_id] = request
        return self._fixtures[self._active_case_id]


def default_scripted_provider(dataset: BenchmarkDataset) -> ScriptedProvider:
    """Create a deterministic provider covering every case in a dataset."""
    return ScriptedProvider({case.id: SCRIPTED_DIAGNOSIS_RESULT for case in dataset.cases})
