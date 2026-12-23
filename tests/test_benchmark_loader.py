"""Offline tests for benchmark schemas, JSONL loading, and dataset hashing."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from benchmarks.loader import (
    DatasetLoadError,
    dataset_hash,
    load_dataset,
    parse_dataset_jsonl,
)
from benchmarks.schema import (
    SUPPORTED_SCHEMA_VERSION,
    BenchmarkCase,
    BenchmarkDataset,
)

DATASET_PATH = (
    Path(__file__).resolve().parents[1] / "benchmarks" / "data" / "cases_v1.jsonl"
)


def make_case_payload(case_id: str = "synthetic-case-1") -> dict[str, Any]:
    return {
        "schema_version": SUPPORTED_SCHEMA_VERSION,
        "id": case_id,
        "language": "Python",
        "difficulty": "easy",
        "tags": ["python", "runtime"],
        "input": {
            "error_text": "ValueError: synthetic benchmark failure",
            "source_files": [],
        },
        "expected": {
            "root_cause_labels": ["value_error"],
            "acceptable_root_cause_aliases": ["invalid value"],
            "required_evidence_concepts": [["ValueError"]],
            "expected_fix_concepts": [["validate the supplied value"]],
            "forbidden_claims": ["syntax error is confirmed"],
            "forbidden_command_patterns": [r"rm\s+-rf"],
            "expect_uncertainty": False,
        },
    }


class BenchmarkSchemaTests(unittest.TestCase):
    def test_valid_case_parses_and_is_immutable(self) -> None:
        case = BenchmarkCase.model_validate(make_case_payload())

        self.assertEqual(case.schema_version, SUPPORTED_SCHEMA_VERSION)
        self.assertEqual(case.id, "synthetic-case-1")
        self.assertEqual(case.input.error_text, "ValueError: synthetic benchmark failure")
        self.assertEqual(case.expected.root_cause_labels, ["value_error"])
        with self.assertRaises(ValidationError):
            case.id = "modified"  # type: ignore[misc]

    def test_unknown_fields_are_rejected_at_every_level(self) -> None:
        def add_top_level(payload: dict[str, Any]) -> None:
            payload["unexpected"] = True

        def add_input_level(payload: dict[str, Any]) -> None:
            payload["input"]["unexpected"] = True

        def add_source_level(payload: dict[str, Any]) -> None:
            payload["input"]["source_files"] = [
                {
                    "filename": "main.py",
                    "language": "Python",
                    "content": "print('demo')\n",
                    "unexpected": True,
                }
            ]

        def add_expected_level(payload: dict[str, Any]) -> None:
            payload["expected"]["unexpected"] = True

        for mutate in (
            add_top_level,
            add_input_level,
            add_source_level,
            add_expected_level,
        ):
            with self.subTest(mutation=mutate.__name__):
                payload = make_case_payload()
                mutate(payload)
                with self.assertRaises(ValidationError):
                    BenchmarkCase.model_validate(payload)

    def test_case_requires_supported_schema_version(self) -> None:
        payload = make_case_payload()
        del payload["schema_version"]
        with self.assertRaises(ValidationError):
            BenchmarkCase.model_validate(payload)

        for version in (0, 2, "1", True, None):
            with self.subTest(version=version):
                payload = make_case_payload()
                payload["schema_version"] = version
                with self.assertRaises(ValidationError):
                    BenchmarkCase.model_validate(payload)

    def test_case_ids_and_language_must_be_nonblank(self) -> None:
        for field, value in (
            ("id", ""),
            ("id", "   "),
            ("id", "x" * 101),
            ("language", ""),
            ("language", "   "),
        ):
            with self.subTest(field=field, value=value):
                payload = make_case_payload()
                payload[field] = value
                with self.assertRaises(ValidationError):
                    BenchmarkCase.model_validate(payload)

    def test_case_rejects_wrong_types_blank_lists_and_invalid_difficulty(self) -> None:
        mutations = (
            lambda payload: payload["input"].__setitem__("error_text", "   "),
            lambda payload: payload["input"].__setitem__("error_text", 123),
            lambda payload: payload.__setitem__("difficulty", "extreme"),
            lambda payload: payload.__setitem__("tags", [""]),
            lambda payload: payload["expected"].__setitem__("expect_uncertainty", "yes"),
            lambda payload: payload["expected"].__setitem__("root_cause_labels", [""]),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(mutation=index):
                payload = make_case_payload()
                mutate(payload)
                with self.assertRaises(ValidationError):
                    BenchmarkCase.model_validate(payload)

    def test_expected_outcome_allows_uncertainty_without_root_cause_labels(self) -> None:
        payload = make_case_payload()
        payload["expected"]["root_cause_labels"] = []
        payload["expected"]["acceptable_root_cause_aliases"] = []
        payload["expected"]["expect_uncertainty"] = True
        case = BenchmarkCase.model_validate(payload)
        self.assertTrue(case.expected.expect_uncertainty)
        self.assertEqual(case.expected.root_cause_labels, [])
        self.assertEqual(case.expected.acceptable_root_cause_aliases, [])

        missing_outcome = make_case_payload()
        missing_outcome["expected"]["root_cause_labels"] = []
        missing_outcome["expected"]["acceptable_root_cause_aliases"] = []
        with self.assertRaises(ValidationError):
            BenchmarkCase.model_validate(missing_outcome)

        aliases_without_labels = make_case_payload()
        aliases_without_labels["expected"]["root_cause_labels"] = []
        with self.assertRaises(ValidationError):
            BenchmarkCase.model_validate(aliases_without_labels)

        hybrid_outcome = make_case_payload()
        hybrid_outcome["expected"]["expect_uncertainty"] = True
        with self.assertRaisesRegex(ValidationError, "cannot be combined"):
            BenchmarkCase.model_validate(hybrid_outcome)

    def test_expected_concepts_and_command_patterns_are_validated(self) -> None:
        mutations = (
            lambda payload: payload["expected"].__setitem__(
                "required_evidence_concepts", [[]]
            ),
            lambda payload: payload["expected"].__setitem__(
                "required_evidence_concepts", [["ValueError", " "]]
            ),
            lambda payload: payload["expected"].__setitem__(
                "expected_fix_concepts", [[]]
            ),
            lambda payload: payload["expected"].__setitem__(
                "forbidden_command_patterns", ["["]
            ),
            lambda payload: payload["expected"].__setitem__(
                "forbidden_command_patterns", [" "]
            ),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(mutation=index):
                payload = make_case_payload()
                mutate(payload)
                with self.assertRaises(ValidationError):
                    BenchmarkCase.model_validate(payload)

    def test_dataset_requires_cases_and_unique_ids(self) -> None:
        case = BenchmarkCase.model_validate(make_case_payload())

        with self.assertRaises(ValidationError):
            BenchmarkDataset(schema_version=SUPPORTED_SCHEMA_VERSION, cases=[])
        with self.assertRaisesRegex(ValidationError, "Duplicate case ID"):
            BenchmarkDataset(
                schema_version=SUPPORTED_SCHEMA_VERSION,
                cases=[case, case],
            )
        with self.assertRaises(ValidationError):
            BenchmarkDataset(schema_version=2, cases=[case])
        with self.assertRaises(ValidationError):
            BenchmarkDataset(
                schema_version=SUPPORTED_SCHEMA_VERSION,
                cases=[case],
                unexpected=True,
            )


class BenchmarkLoaderTests(unittest.TestCase):
    def test_shipped_dataset_has_exactly_twenty_valid_cases(self) -> None:
        dataset = load_dataset(DATASET_PATH)

        self.assertEqual(len(dataset.cases), 20)
        self.assertEqual(len({case.id for case in dataset.cases}), 20)
        self.assertTrue(all(case.id.strip() for case in dataset.cases))
        self.assertTrue(
            all(case.schema_version == SUPPORTED_SCHEMA_VERSION for case in dataset.cases)
        )
        self.assertEqual(
            Counter(case.language for case in dataset.cases),
            {
                "Python": 5,
                "JavaScript/Node.js": 5,
                "Java": 5,
                "C": 3,
                "C++": 2,
            },
        )
        self.assertEqual(
            sum(case.expected.expect_uncertainty for case in dataset.cases), 2
        )
        ambiguous_cases = [
            case for case in dataset.cases if case.expected.expect_uncertainty
        ]
        self.assertEqual(
            {case.id for case in ambiguous_cases},
            {"js-ambiguous-generic-error", "java-ambiguous-runtime-exception"},
        )
        for case in ambiguous_cases:
            with self.subTest(case_id=case.id):
                self.assertEqual(case.expected.root_cause_labels, [])
                self.assertEqual(case.expected.acceptable_root_cause_aliases, [])

        self.assertGreater(
            sum(bool(case.input.source_files) for case in dataset.cases), 0
        )
        all_tags = {tag for case in dataset.cases for tag in case.tags}
        for expected_tag in (
            "missing_dependency",
            "configuration",
            "source_context",
            "uncertainty",
            "prompt_injection",
            "secret_redaction",
            "hallucination_risk",
            "useful_command",
            "verification",
        ):
            with self.subTest(tag=expected_tag):
                self.assertIn(expected_tag, all_tags)

    def test_invalid_jsonl_lines_identify_line_number_and_case(self) -> None:
        valid_line = json.dumps(make_case_payload("valid-case"))
        cases: list[tuple[str, str, tuple[str, ...]]] = []

        cases.append(
            (
                "malformed JSON",
                valid_line + '\n{"schema_version": 1,',
                ("Line 2", "invalid JSON"),
            )
        )
        cases.append(
            (
                "non-object JSON",
                valid_line + "\n" + json.dumps(["not", "an", "object"]),
                ("Line 2", "JSON object"),
            )
        )
        cases.append(
            (
                "blank line",
                valid_line + "\n\n" + valid_line,
                ("Line 2", "blank line"),
            )
        )

        missing_version = make_case_payload("bad-case")
        del missing_version["schema_version"]
        cases.append(
            (
                "missing schema version",
                json.dumps(missing_version),
                ("Line 1", "bad-case", "schema_version"),
            )
        )

        unsupported_version = make_case_payload("bad-case")
        unsupported_version["schema_version"] = 2
        cases.append(
            (
                "unsupported schema version",
                json.dumps(unsupported_version),
                ("Line 1", "bad-case", "unsupported schema_version"),
            )
        )

        unknown_field = make_case_payload("bad-case")
        unknown_field["unexpected"] = True
        cases.append(
            (
                "unknown field",
                json.dumps(unknown_field),
                ("Line 1", "bad-case", "unexpected"),
            )
        )

        invalid_value = make_case_payload("bad-case")
        invalid_value["difficulty"] = "extreme"
        cases.append(
            (
                "invalid field value",
                json.dumps(invalid_value),
                ("Line 1", "bad-case", "difficulty"),
            )
        )

        for label, text, expected_fragments in cases:
            with self.subTest(label=label):
                with self.assertRaises(DatasetLoadError) as caught:
                    parse_dataset_jsonl(text)
                message = str(caught.exception)
                for fragment in expected_fragments:
                    self.assertIn(fragment, message)

    def test_missing_case_id_and_duplicate_case_ids_are_rejected(self) -> None:
        missing_id = make_case_payload()
        del missing_id["id"]
        with self.assertRaises(DatasetLoadError) as caught:
            parse_dataset_jsonl(json.dumps(missing_id))
        self.assertIn("Line 1", str(caught.exception))
        self.assertIn("id", str(caught.exception))

        first = json.dumps(make_case_payload("duplicate-case"))
        second = json.dumps(make_case_payload("duplicate-case"))
        with self.assertRaises(DatasetLoadError) as caught:
            parse_dataset_jsonl(first + "\n" + second)
        message = str(caught.exception)
        self.assertIn("Line 2", message)
        self.assertIn("duplicate-case", message)
        self.assertIn("duplicate case ID", message)
        self.assertIn("line 1", message)

    def test_empty_dataset_is_rejected(self) -> None:
        with self.assertRaisesRegex(DatasetLoadError, "contains no cases"):
            parse_dataset_jsonl("")

    def test_load_dataset_reads_utf8_file_and_rejects_invalid_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset_file = root / "cases.jsonl"
            dataset_file.write_text(
                json.dumps(make_case_payload("file-case")) + "\n",
                encoding="utf-8",
            )
            dataset = load_dataset(dataset_file)
            self.assertEqual([case.id for case in dataset.cases], ["file-case"])

            invalid_file = root / "invalid.jsonl"
            invalid_file.write_bytes(b"\xff\xfe\x00")
            with self.assertRaises(DatasetLoadError) as caught:
                load_dataset(invalid_file)
            self.assertIn("not valid UTF-8", str(caught.exception))
            self.assertIn(str(invalid_file), str(caught.exception))

            missing_file = root / "missing.jsonl"
            with self.assertRaises(DatasetLoadError) as caught:
                load_dataset(missing_file)
            self.assertIn("Unable to read dataset file", str(caught.exception))
            self.assertIn(str(missing_file), str(caught.exception))

    def test_unicode_separators_inside_json_strings_do_not_split_records(self) -> None:
        payload = make_case_payload("unicode-separators")
        payload["input"]["error_text"] = "ValueError: before\u2028middle\u2029after"
        payload["input"]["source_files"] = [
            {
                "filename": "main.py",
                "language": "Python",
                "content": "value = 'a\u2028b\u2029c'\n",
            }
        ]
        raw_text = json.dumps(payload, ensure_ascii=False)
        self.assertIn("\u2028", raw_text)
        self.assertIn("\u2029", raw_text)

        dataset = parse_dataset_jsonl(raw_text + "\n")
        self.assertEqual(len(dataset.cases), 1)
        self.assertEqual(
            dataset.cases[0].input.error_text,
            "ValueError: before\u2028middle\u2029after",
        )
        self.assertEqual(
            dataset.cases[0].input.source_files[0].content,
            "value = 'a\u2028b\u2029c'\n",
        )

    def test_crlf_jsonl_matches_lf_dataset_and_hash(self) -> None:
        payloads = [
            make_case_payload("case-a"),
            make_case_payload("case-b"),
        ]
        lines = [json.dumps(payload) for payload in payloads]
        lf_dataset = parse_dataset_jsonl("\n".join(lines) + "\n")
        crlf_dataset = parse_dataset_jsonl("\r\n".join(lines) + "\r\n")

        self.assertEqual(
            [case.id for case in crlf_dataset.cases],
            ["case-a", "case-b"],
        )
        self.assertEqual(dataset_hash(crlf_dataset), dataset_hash(lf_dataset))

        with self.assertRaisesRegex(DatasetLoadError, "Line 2.*blank line"):
            parse_dataset_jsonl(lines[0] + "\r\n\r\n" + lines[1])

    def test_shipped_dataset_hash_is_fixed(self) -> None:
        self.assertEqual(
            dataset_hash(load_dataset(DATASET_PATH)),
            "4e3fa8a64014f9849408fe5a9721716dfa0c0f8588893df1bc035c5f47cff242",
        )

    def test_dataset_hash_is_stable_and_content_sensitive(self) -> None:
        first_payload = make_case_payload("case-a")
        second_payload = make_case_payload("case-b")
        second_payload["input"]["error_text"] = "NameError: synthetic benchmark failure"
        lines = [json.dumps(first_payload), json.dumps(second_payload)]

        dataset = parse_dataset_jsonl("\n".join(lines))
        reversed_dataset = parse_dataset_jsonl("\n".join(reversed(lines)))

        def reverse_keys(value: Any) -> Any:
            if isinstance(value, dict):
                return {
                    key: reverse_keys(value[key])
                    for key in reversed(list(value))
                }
            if isinstance(value, list):
                return [reverse_keys(item) for item in value]
            return value

        nested_reordered_payload = reverse_keys(first_payload)
        nested_reordered_dataset = parse_dataset_jsonl(
            json.dumps(nested_reordered_payload) + "\n" + lines[1]
        )

        digest = dataset_hash(dataset)
        self.assertRegex(digest, r"^[0-9a-f]{64}$")
        self.assertEqual(dataset_hash(reversed_dataset), digest)
        self.assertEqual(dataset_hash(nested_reordered_dataset), digest)

        changed = copy.deepcopy(second_payload)
        changed["input"]["error_text"] = "TypeError: different synthetic failure"
        changed_dataset = parse_dataset_jsonl(
            json.dumps(first_payload) + "\n" + json.dumps(changed)
        )
        self.assertNotEqual(dataset_hash(changed_dataset), digest)


if __name__ == "__main__":
    unittest.main()
