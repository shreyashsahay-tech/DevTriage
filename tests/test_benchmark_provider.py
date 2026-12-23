"""Offline tests for deterministic interaction with the scripted benchmark provider."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import unittest

from ai.models import (
    DiagnosisRequest,
    DiagnosisResult,
    DiagnosisStatus,
    EvidenceItem,
    Recommendation,
    RootCause,
)
from ai.providers.base import DiagnosisProvider
from benchmarks.providers import (
    SCRIPTED_DIAGNOSIS_RESULT,
    ScriptedProvider,
    default_scripted_provider,
)
from benchmarks.schema import SUPPORTED_SCHEMA_VERSION, BenchmarkCase, BenchmarkDataset


def make_request(error_text: str = "ValueError: demo") -> DiagnosisRequest:
    return DiagnosisRequest(error_text=error_text)


def make_result(summary: str) -> DiagnosisResult:
    return DiagnosisResult(
        status=DiagnosisStatus.SUCCESS,
        summary=summary,
        confidence=0.5,
        root_causes=[
            RootCause(
                title="Fixture cause",
                explanation="Fixture explanation",
                confidence=0.5,
                evidence_refs=["fixture-1"],
            )
        ],
        evidence=[
            EvidenceItem(
                source="scripted:test",
                detail="Fixture evidence",
                evidence_id="fixture-1",
            )
        ],
        recommendations=[Recommendation(text="Fixture recommendation", priority=1)],
    )


def make_case(case_id: str) -> BenchmarkCase:
    return BenchmarkCase.model_validate(
        {
            "schema_version": SUPPORTED_SCHEMA_VERSION,
            "id": case_id,
            "language": "Python",
            "difficulty": "easy",
            "tags": ["python"],
            "input": {"error_text": "ValueError: demo", "source_files": []},
            "expected": {
                "root_cause_labels": ["value_error"],
                "expect_uncertainty": False,
            },
        }
    )


class ScriptedProviderTests(unittest.TestCase):
    def test_provider_implements_contract_and_captures_requests_by_case(self) -> None:
        first_result = make_result("First scripted result")
        second_result = make_result("Second scripted result")
        provider = ScriptedProvider(
            {"case-a": first_result, "case-b": second_result}
        )

        self.assertIsInstance(provider, DiagnosisProvider)
        self.assertEqual(provider.case_ids, frozenset({"case-a", "case-b"}))

        first_request = make_request("first error")
        provider.select_case("case-a")
        self.assertIs(provider.diagnose(first_request), first_result)

        second_request = make_request("second error")
        provider.select_case("case-b")
        self.assertIs(provider.diagnose(second_request), second_result)

        self.assertIs(provider.requests["case-a"], first_request)
        self.assertIs(provider.requests["case-b"], second_request)

    def test_provider_rejects_missing_fixtures_and_invalid_usage(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one fixture"):
            ScriptedProvider({})

        provider = ScriptedProvider({"case-a": make_result("Result")})
        with self.assertRaises(RuntimeError):
            provider.diagnose(make_request())
        with self.assertRaises(KeyError):
            provider.select_case("missing-case")

    def test_provider_validates_fixture_keys_values_and_duplicate_items(self) -> None:
        result = make_result("Result")

        with self.assertRaisesRegex(TypeError, "mapping"):
            ScriptedProvider([("case-a", result)])  # type: ignore[arg-type]

        for key in (1, None, b"case-a"):
            with self.subTest(non_string_key=key):
                with self.assertRaisesRegex(TypeError, "must be strings"):
                    ScriptedProvider({key: result})  # type: ignore[dict-item]

        for key in ("", "   ", "\t\n"):
            with self.subTest(blank_key=key):
                with self.assertRaisesRegex(ValueError, "non-blank"):
                    ScriptedProvider({key: result})

        for value in ("not a result", None, {"status": "success"}, DiagnosisStatus.SUCCESS):
            with self.subTest(invalid_value=value):
                with self.assertRaisesRegex(TypeError, "DiagnosisResult"):
                    ScriptedProvider({"case-a": value})  # type: ignore[dict-item]

        class DuplicateItemsMapping(Mapping[str, DiagnosisResult]):
            def __init__(self, items: list[tuple[str, DiagnosisResult]]) -> None:
                self._items = items

            def __getitem__(self, key: str) -> DiagnosisResult:
                for item_key, value in self._items:
                    if item_key == key:
                        return value
                raise KeyError(key)

            def __iter__(self) -> Iterator[str]:
                return iter(dict(self._items))

            def __len__(self) -> int:
                return len(dict(self._items))

            def items(self) -> Iterator[tuple[str, DiagnosisResult]]:  # type: ignore[override]
                return iter(self._items)

        duplicate_mapping = DuplicateItemsMapping(
            [("case-a", result), ("case-a", result)]
        )
        with self.assertRaisesRegex(ValueError, "Duplicate scripted fixture"):
            ScriptedProvider(duplicate_mapping)

    def test_default_provider_covers_dataset_and_returns_deterministic_success(self) -> None:
        dataset = BenchmarkDataset(
            schema_version=SUPPORTED_SCHEMA_VERSION,
            cases=[make_case("case-a"), make_case("case-b")],
        )
        provider = default_scripted_provider(dataset)

        self.assertEqual(provider.case_ids, frozenset({"case-a", "case-b"}))
        for case in dataset.cases:
            provider.select_case(case.id)
            result = provider.diagnose(make_request(case.input.error_text))
            self.assertIs(result, SCRIPTED_DIAGNOSIS_RESULT)
            self.assertEqual(result.status, DiagnosisStatus.SUCCESS)


if __name__ == "__main__":
    unittest.main()
