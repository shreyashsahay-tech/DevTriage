"""Offline benchmark runner using the real engine with a scripted provider."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ai.config import AIConfig
from ai.engine import DiagnosisEngine
from ai.models import DiagnosisRequest, DiagnosisResult, SourceFileContext
from ai.source_context import prepare_source_files
from benchmarks.loader import DatasetLoadError, dataset_hash, load_dataset
from benchmarks.providers import ScriptedProvider, default_scripted_provider
from benchmarks.schema import BenchmarkCase, BenchmarkDataset


DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "data" / "cases_v1.jsonl"
BENCHMARK_MODE = "offline_scripted"
EXIT_SUCCESS = 0
EXIT_BENCHMARK_ERROR = 1


class BenchmarkRunError(ValueError):
    """A benchmark case, dataset, or scripted provider failed preflight validation."""


class BenchmarkExecutionError(RuntimeError):
    """A benchmark case did not reach the scripted provider during execution."""


@dataclass(frozen=True)
class BenchmarkCaseExecution:
    """Captured request and scripted result for one benchmark case."""

    case_id: str
    request: DiagnosisRequest
    result: DiagnosisResult


@dataclass(frozen=True)
class BenchmarkRun:
    """Completed offline benchmark run without quality scoring."""

    dataset_hash: str
    executions: tuple[BenchmarkCaseExecution, ...]


class _MemoryUpload:
    """Minimal Streamlit-like upload object for public source preprocessing."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self.data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self.data


def _prepare_case_sources(case: BenchmarkCase) -> list[SourceFileContext]:
    declared_sources = case.input.source_files
    uploads = [
        _MemoryUpload(name=source.filename, data=source.content.encode("utf-8"))
        for source in declared_sources
    ]
    prepared, feedback = prepare_source_files(uploads)
    if len(prepared) != len(declared_sources):
        raise BenchmarkRunError(
            f"Benchmark case {case.id!r} has source context rejected by public preprocessing: "
            + "; ".join(feedback)
        )
    for index, (declared, actual) in enumerate(
        zip(declared_sources, prepared, strict=True)
    ):
        if actual.filename != declared.filename:
            raise BenchmarkRunError(
                f"Benchmark case {case.id!r} source_files[{index}] declared filename "
                f"{declared.filename!r} does not match prepared filename "
                f"{actual.filename!r}; use a plain basename without path components."
            )
        if actual.language != declared.language:
            raise BenchmarkRunError(
                f"Benchmark case {case.id!r} source_files[{index}] declared language "
                f"{declared.language!r} does not match language {actual.language!r} "
                f"inferred from {actual.filename!r}."
            )
    return prepared


def run_benchmark(dataset: BenchmarkDataset, provider: ScriptedProvider) -> BenchmarkRun:
    """Run every case through DiagnosisEngine without limits, scanning, or live providers."""
    if not isinstance(provider, ScriptedProvider):
        raise TypeError("Offline benchmark execution requires a ScriptedProvider.")
    dataset_ids = {case.id for case in dataset.cases}
    missing_fixtures = dataset_ids - provider.case_ids
    extra_fixtures = provider.case_ids - dataset_ids
    if missing_fixtures or extra_fixtures:
        details = []
        if missing_fixtures:
            details.append(
                "missing fixtures for cases: " + ", ".join(sorted(missing_fixtures))
            )
        if extra_fixtures:
            details.append(
                "fixtures for unknown cases: " + ", ".join(sorted(extra_fixtures))
            )
        raise BenchmarkRunError(
            "Scripted provider fixture mismatch: " + "; ".join(details) + "."
        )

    provider.requests.clear()
    engine = DiagnosisEngine(
        config=AIConfig(),
        provider=provider,
        usage_limiter=None,
    )
    executions: list[BenchmarkCaseExecution] = []
    for case in dataset.cases:
        provider.requests.pop(case.id, None)
        provider.select_case(case.id)
        source_files = _prepare_case_sources(case)
        result = engine.diagnose(
            case.input.error_text,
            source_files=source_files,
            include_environment=False,
        )
        request = provider.requests.get(case.id)
        if request is None:
            raise BenchmarkExecutionError(
                f"Benchmark case {case.id!r} did not reach the scripted provider: "
                f"{result.error_message or result.status.value}"
            )
        executions.append(
            BenchmarkCaseExecution(case_id=case.id, request=request, result=result)
        )
    return BenchmarkRun(
        dataset_hash=dataset_hash(dataset),
        executions=tuple(executions),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the offline synthetic benchmark and print a compact JSON summary.

    Returns 0 on success and 1 for expected dataset, filesystem, or runner
    validation failures. Argument-parser usage errors keep argparse's normal
    exit code 2.
    """
    parser = argparse.ArgumentParser(description="Run the offline DevTriage diagnosis benchmark.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to a validated JSONL benchmark dataset.",
    )
    args = parser.parse_args(argv)
    try:
        dataset = load_dataset(args.dataset)
        run = run_benchmark(dataset, default_scripted_provider(dataset))
    except (DatasetLoadError, BenchmarkRunError, BenchmarkExecutionError, OSError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return EXIT_BENCHMARK_ERROR
    summary = {
        "mode": BENCHMARK_MODE,
        "measures_live_gemini_quality": False,
        "dataset_hash": run.dataset_hash,
        "case_count": len(run.executions),
        "cases": [
            {"id": execution.case_id, "status": execution.result.status.value}
            for execution in run.executions
        ],
    }
    print(json.dumps(summary, indent=2))
    return EXIT_SUCCESS


if __name__ == "__main__":
    raise SystemExit(main())
