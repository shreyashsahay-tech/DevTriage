"""Strict JSONL loading and stable hashing for benchmark datasets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import ValidationError

from benchmarks.schema import (
    SUPPORTED_SCHEMA_VERSION,
    BenchmarkCase,
    BenchmarkDataset,
)


class DatasetLoadError(ValueError):
    """A benchmark dataset failed validation with line and case details."""


def _format_validation_error(exc: ValidationError) -> str:
    details = []
    for error in exc.errors(include_input=False, include_url=False):
        location = ".".join(str(part) for part in error["loc"])
        details.append(f"{location}: {error['msg']}" if location else error["msg"])
    return "; ".join(details) or "invalid benchmark case"


def _split_jsonl_lines(text: str) -> list[str]:
    """Split JSONL on LF or CRLF only.

    ``str.splitlines`` also splits on Unicode separators such as U+2028 and
    U+2029, which are legal inside JSON strings. Only actual record separators
    should start a new JSONL record.
    """
    if not text:
        return []
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]


def parse_dataset_jsonl(text: str) -> BenchmarkDataset:
    """Validate JSONL case text and return a dataset with unique case IDs."""
    if not isinstance(text, str):
        raise TypeError("Benchmark dataset text must be a string.")

    cases: list[BenchmarkCase] = []
    seen_lines: dict[str, int] = {}
    for line_number, raw_line in enumerate(_split_jsonl_lines(text), start=1):
        if not raw_line.strip():
            raise DatasetLoadError(
                f"Line {line_number}: blank line is not a valid JSONL case."
            )
        try:
            payload = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise DatasetLoadError(
                f"Line {line_number}: invalid JSON at column {exc.colno}: {exc.msg}."
            ) from exc
        if not isinstance(payload, dict):
            raise DatasetLoadError(
                f"Line {line_number}: benchmark case must be a JSON object."
            )

        raw_id = payload.get("id")
        case_id = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else "<missing id>"
        if "schema_version" not in payload:
            raise DatasetLoadError(
                f"Line {line_number} (case {case_id!r}): missing required schema_version."
            )
        version = payload.get("schema_version")
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version != SUPPORTED_SCHEMA_VERSION
        ):
            raise DatasetLoadError(
                f"Line {line_number} (case {case_id!r}): unsupported schema_version "
                f"{version!r}; expected {SUPPORTED_SCHEMA_VERSION}."
            )

        try:
            case = BenchmarkCase.model_validate(payload)
        except ValidationError as exc:
            raise DatasetLoadError(
                f"Line {line_number} (case {case_id!r}): {_format_validation_error(exc)}"
            ) from exc

        if case.id in seen_lines:
            raise DatasetLoadError(
                f"Line {line_number} (case {case.id!r}): duplicate case ID; "
                f"first defined on line {seen_lines[case.id]}."
            )
        seen_lines[case.id] = line_number
        cases.append(case)

    if not cases:
        raise DatasetLoadError("Benchmark dataset contains no cases.")
    return BenchmarkDataset(schema_version=SUPPORTED_SCHEMA_VERSION, cases=cases)


def load_dataset(path: str | Path) -> BenchmarkDataset:
    """Load and validate a UTF-8 JSONL benchmark dataset from disk."""
    dataset_path = Path(path)
    try:
        text = dataset_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise DatasetLoadError(f"Dataset file {dataset_path} is not valid UTF-8.") from exc
    except OSError as exc:
        detail = exc.strerror or str(exc)
        raise DatasetLoadError(
            f"Unable to read dataset file {dataset_path}: {detail}."
        ) from exc
    return parse_dataset_jsonl(text)


def dataset_hash(dataset: BenchmarkDataset) -> str:
    """Return a stable SHA-256 hash independent of JSON key order and line order."""
    canonical_cases = [
        case.model_dump(mode="json")
        for case in sorted(dataset.cases, key=lambda item: item.id)
    ]
    canonical_payload = {
        "schema_version": dataset.schema_version,
        "cases": canonical_cases,
    }
    serialized = json.dumps(
        canonical_payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
