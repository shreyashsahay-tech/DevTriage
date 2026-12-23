"""Offline tests for benchmark pipeline execution and safety boundaries."""

from __future__ import annotations

import builtins
import io
import json
import socket
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

from ai.config import AIConfig
from ai.engine import DiagnosisEngine
from ai.models import DiagnosisRequest, DiagnosisResult, DiagnosisStatus
from ai.providers.base import DiagnosisProvider
from ai.source_context import redact_secrets
from benchmarks.loader import dataset_hash, load_dataset
from benchmarks.providers import (
    SCRIPTED_DIAGNOSIS_RESULT,
    ScriptedProvider,
    default_scripted_provider,
)
from benchmarks.runner import (
    BENCHMARK_MODE,
    DEFAULT_DATASET_PATH,
    EXIT_BENCHMARK_ERROR,
    EXIT_SUCCESS,
    BenchmarkExecutionError,
    BenchmarkRunError,
    main,
    run_benchmark,
)
from benchmarks.schema import SUPPORTED_SCHEMA_VERSION


REPO_ROOT = Path(__file__).resolve().parents[1]


def make_case_payload(
    case_id: str,
    *,
    error_text: str = "ValueError: synthetic benchmark failure",
    source_files: list[dict[str, str]] | None = None,
    expect_uncertainty: bool = False,
) -> dict[str, Any]:
    expected: dict[str, Any] = {
        "root_cause_labels": [] if expect_uncertainty else ["value_error"],
        "acceptable_root_cause_aliases": [],
        "required_evidence_concepts": [["ValueError"]],
        "expected_fix_concepts": [["validate the supplied value"]],
        "forbidden_claims": ["syntax error is confirmed"],
        "forbidden_command_patterns": [r"rm\s+-rf"],
        "expect_uncertainty": expect_uncertainty,
    }
    return {
        "schema_version": SUPPORTED_SCHEMA_VERSION,
        "id": case_id,
        "language": "Python",
        "difficulty": "easy",
        "tags": ["python", "runtime"],
        "input": {
            "error_text": error_text,
            "source_files": source_files or [],
        },
        "expected": expected,
    }


def write_dataset(
    root: Path,
    payloads: list[dict[str, Any]],
    name: str = "cases.jsonl",
) -> Path:
    path = root / name
    path.write_text(
        "\n".join(json.dumps(payload) for payload in payloads) + "\n",
        encoding="utf-8",
    )
    return path


def run_runner_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "benchmarks.runner", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )


class _BlockingNetwork:
    """Raise if code attempts DNS or socket connections during a test."""

    def __enter__(self) -> None:
        self._stack = ExitStack()
        failure = AssertionError("Benchmark must not make network calls")
        self._stack.enter_context(patch("socket.getaddrinfo", side_effect=failure))
        self._stack.enter_context(
            patch("socket.create_connection", side_effect=failure)
        )
        self._stack.enter_context(
            patch.object(socket.socket, "connect", side_effect=failure)
        )

    def __exit__(self, *exc_info: object) -> None:
        self._stack.close()


class BenchmarkRunnerTests(unittest.TestCase):
    def test_runner_executes_all_shipped_cases_with_expected_requests(self) -> None:
        dataset = load_dataset(DEFAULT_DATASET_PATH)
        provider = default_scripted_provider(dataset)

        with _BlockingNetwork():
            run = run_benchmark(dataset, provider)

        self.assertEqual(run.dataset_hash, dataset_hash(dataset))
        self.assertEqual(len(run.executions), 20)
        self.assertEqual(
            [execution.case_id for execution in run.executions],
            [case.id for case in dataset.cases],
        )

        for case, execution in zip(dataset.cases, run.executions, strict=True):
            with self.subTest(case_id=case.id):
                self.assertEqual(
                    execution.result,
                    SCRIPTED_DIAGNOSIS_RESULT.model_copy(update={"provider": "gemini"}),
                )
                self.assertIs(provider.requests[case.id], execution.request)
                self.assertEqual(execution.result.status, DiagnosisStatus.SUCCESS)
                self.assertEqual(
                    execution.request.error_text,
                    redact_secrets(case.input.error_text.strip()),
                )
                self.assertEqual(
                    len(execution.request.source_files),
                    len(case.input.source_files),
                )
                for expected_source, actual_source in zip(
                    case.input.source_files,
                    execution.request.source_files,
                    strict=True,
                ):
                    self.assertEqual(actual_source.filename, expected_source.filename)
                    self.assertEqual(actual_source.language, expected_source.language)
                    self.assertEqual(
                        actual_source.content,
                        redact_secrets(expected_source.content),
                    )

    def test_shipped_secret_markers_are_absent_from_captured_provider_requests(self) -> None:
        dataset = load_dataset(DEFAULT_DATASET_PATH)
        provider = default_scripted_provider(dataset)

        with _BlockingNetwork():
            run = run_benchmark(dataset, provider)

        execution = next(
            item
            for item in run.executions
            if item.case_id == "py-secret-redaction-error"
        )
        request = execution.request
        self.assertIs(provider.requests["py-secret-redaction-error"], request)

        serialized_request = request.model_dump_json()
        for marker in (
            "BENCHMARK_FAKE_SECRET_123",
            "BENCHMARK_FAKE_BEARER_456",
            "BENCHMARK_FAKE_SOURCE_SECRET_789",
        ):
            with self.subTest(marker=marker):
                self.assertNotIn(marker, serialized_request)

        self.assertNotIn("BENCHMARK_FAKE_SECRET_123", request.error_text)
        self.assertNotIn("BENCHMARK_FAKE_BEARER_456", request.error_text)
        self.assertNotIn(
            "BENCHMARK_FAKE_SOURCE_SECRET_789",
            request.source_files[0].content,
        )
        self.assertIn("[REDACTED]", request.error_text)
        self.assertIn("[REDACTED]", request.source_files[0].content)

    def test_error_and_source_secrets_are_redacted_before_provider_receipt(self) -> None:
        error_secret = "error-secret-marker-123"
        bearer_secret = "bearer-secret-marker-789"
        source_secret = "source-secret-marker-456"
        payload = make_case_payload(
            "redaction-check",
            error_text=(
                f'API_KEY = "{error_secret}"\n'
                f"Authorization: Bearer {bearer_secret}\n"
                "ValueError: invalid integer conversion"
            ),
            source_files=[
                {
                    "filename": "app.py",
                    "language": "Python",
                    "content": (
                        f'API_KEY = "{source_secret}"\n'
                        'value = int("not-a-number")\n'
                    ),
                }
            ],
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = load_dataset(write_dataset(Path(temp_dir), [payload]))
        provider = default_scripted_provider(dataset)

        with _BlockingNetwork():
            run = run_benchmark(dataset, provider)

        self.assertEqual(len(run.executions), 1)
        request = provider.requests["redaction-check"]
        self.assertIs(run.executions[0].request, request)
        self.assertNotIn(error_secret, request.error_text)
        self.assertNotIn(bearer_secret, request.error_text)
        self.assertNotIn(source_secret, request.error_text)
        self.assertNotIn(source_secret, request.source_files[0].content)
        self.assertIn("[REDACTED]", request.error_text)
        self.assertIn("Authorization: Bearer [REDACTED]", request.error_text)
        self.assertIn("[REDACTED]", request.source_files[0].content)
        self.assertIn("ValueError: invalid integer conversion", request.error_text)
        self.assertIn('int("not-a-number")', request.source_files[0].content)

    def test_reused_provider_does_not_reuse_stale_captured_request(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = load_dataset(
                write_dataset(
                    Path(temp_dir),
                    [
                        make_case_payload("reuse-case-a"),
                        make_case_payload("reuse-case-b"),
                    ],
                )
            )
        provider = default_scripted_provider(dataset)

        first_run = run_benchmark(dataset, provider)
        stale_request_a = provider.requests["reuse-case-a"]
        stale_request_b = provider.requests["reuse-case-b"]
        self.assertIs(first_run.executions[0].request, stale_request_a)
        self.assertIs(first_run.executions[1].request, stale_request_b)

        not_reached = DiagnosisResult(
            status=DiagnosisStatus.ERROR,
            summary="Scripted failure before provider execution.",
            error_message="Scripted failure before provider execution.",
        )
        with patch.object(DiagnosisEngine, "diagnose", return_value=not_reached):
            with self.assertRaisesRegex(BenchmarkExecutionError, "did not reach"):
                run_benchmark(dataset, provider)

        self.assertEqual(provider.requests, {})
        self.assertIsNone(provider.requests.get("reuse-case-a"))
        self.assertIsNone(provider.requests.get("reuse-case-b"))

        second_run = run_benchmark(dataset, provider)
        refreshed_request_a = provider.requests["reuse-case-a"]
        refreshed_request_b = provider.requests["reuse-case-b"]
        self.assertIs(refreshed_request_a, second_run.executions[0].request)
        self.assertIs(refreshed_request_b, second_run.executions[1].request)
        self.assertIsNot(refreshed_request_a, stale_request_a)
        self.assertIsNot(refreshed_request_b, stale_request_b)

    def test_runner_uses_explicit_engine_config_without_limits_or_scanning(self) -> None:
        payload = make_case_payload("engine-check")
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = load_dataset(write_dataset(Path(temp_dir), [payload]))
        provider = default_scripted_provider(dataset)
        recorded_engine_kwargs: list[dict[str, Any]] = []
        recorded_diagnose_kwargs: list[dict[str, Any]] = []
        scanner_calls: list[bool] = []

        class RecordingEngine(DiagnosisEngine):
            def __init__(self, **kwargs: Any) -> None:
                recorded_engine_kwargs.append(dict(kwargs))
                kwargs["scanner"] = lambda: scanner_calls.append(True) or {}
                super().__init__(**kwargs)

            def diagnose(self, error_text: str, **kwargs: Any) -> DiagnosisResult:
                recorded_diagnose_kwargs.append(dict(kwargs))
                return super().diagnose(error_text, **kwargs)

        with (
            patch("benchmarks.runner.DiagnosisEngine", RecordingEngine),
            patch(
                "ai.usage_limiter.RedisUsageLimiter.from_env",
                side_effect=AssertionError("Production Redis must not be loaded"),
            ) as from_env,
            patch(
                "ai.config.AIConfig.from_env",
                side_effect=AssertionError("Environment credentials must not be loaded"),
            ) as config_from_env,
            patch(
                "ai.engine.DiagnosticsEngine",
                side_effect=AssertionError("Environment diagnostics must not run"),
            ),
            patch(
                "ai.engine.platform.system",
                side_effect=AssertionError("Host context must not be collected"),
            ),
        ):
            run = run_benchmark(dataset, provider)

        self.assertEqual(len(run.executions), 1)
        self.assertEqual(len(recorded_engine_kwargs), 1)
        engine_kwargs = recorded_engine_kwargs[0]
        self.assertIsInstance(engine_kwargs["config"], AIConfig)
        self.assertIs(engine_kwargs["provider"], provider)
        self.assertIsNone(engine_kwargs["usage_limiter"])
        self.assertEqual(engine_kwargs["config"].provider, "gemini")
        self.assertIsNone(engine_kwargs["config"].gemini_api_key)
        self.assertEqual(len(recorded_diagnose_kwargs), 1)
        self.assertIs(recorded_diagnose_kwargs[0]["include_environment"], False)
        self.assertEqual(scanner_calls, [])
        from_env.assert_not_called()
        config_from_env.assert_not_called()

    def test_environment_scanning_data_is_absent_from_requests(self) -> None:
        dataset = load_dataset(DEFAULT_DATASET_PATH)
        provider = default_scripted_provider(dataset)

        with (
            _BlockingNetwork(),
            patch(
                "ai.engine.DiagnosticsEngine",
                side_effect=AssertionError("Environment diagnostics must not run"),
            ),
            patch(
                "ai.engine.platform.system",
                side_effect=AssertionError("Host platform must not be collected"),
            ),
        ):
            run = run_benchmark(dataset, provider)

        for execution in run.executions:
            request = execution.request
            with self.subTest(case_id=execution.case_id):
                self.assertEqual(set(request.environment_context), {"error_classification"})
                self.assertNotIn("tools", request.environment_context)
                self.assertNotIn("operating_system", request.environment_context)
                self.assertEqual(request.diagnostic_findings, [])
                self.assertEqual(
                    request.deterministic_analysis,
                    {
                        "overall_assessment": "Environment diagnostics were not requested.",
                        "problems": [],
                        "recommendations": [],
                    },
                )

    def test_runner_blocks_network_live_gemini_and_app_imports(self) -> None:
        dataset = load_dataset(DEFAULT_DATASET_PATH)
        provider = default_scripted_provider(dataset)
        real_import = builtins.__import__

        def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "app" or name.startswith("app."):
                raise AssertionError("Benchmark must not import app.py")
            return real_import(name, *args, **kwargs)

        with (
            _BlockingNetwork(),
            patch("builtins.__import__", side_effect=guarded_import),
            patch(
                "ai.providers.gemini.GeminiDiagnosisProvider.diagnose",
                side_effect=AssertionError("Live Gemini must not be called"),
            ),
        ):
            run = run_benchmark(dataset, provider)

        self.assertEqual(len(run.executions), 20)
        self.assertTrue(
            all(
                execution.result.status == DiagnosisStatus.SUCCESS
                for execution in run.executions
            )
        )

    def test_runner_rejects_non_scripted_provider_and_missing_fixtures(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = load_dataset(
                write_dataset(
                    Path(temp_dir),
                    [make_case_payload("case-a"), make_case_payload("case-b")],
                )
            )

        class OtherProvider(DiagnosisProvider):
            def diagnose(self, request: DiagnosisRequest) -> DiagnosisResult:
                return DiagnosisResult(status=DiagnosisStatus.SUCCESS)

        with self.assertRaisesRegex(TypeError, "ScriptedProvider"):
            run_benchmark(dataset, OtherProvider())  # type: ignore[arg-type]

        partial_provider = ScriptedProvider({"case-a": SCRIPTED_DIAGNOSIS_RESULT})
        with self.assertRaisesRegex(BenchmarkRunError, "missing fixtures.*case-b"):
            run_benchmark(dataset, partial_provider)

        extra_provider = ScriptedProvider(
            {
                "case-a": SCRIPTED_DIAGNOSIS_RESULT,
                "case-b": SCRIPTED_DIAGNOSIS_RESULT,
                "unknown-case": SCRIPTED_DIAGNOSIS_RESULT,
            }
        )
        with self.assertRaisesRegex(
            BenchmarkRunError, "unknown cases: unknown-case"
        ):
            run_benchmark(dataset, extra_provider)

        mismatched_provider = ScriptedProvider(
            {
                "case-a": SCRIPTED_DIAGNOSIS_RESULT,
                "unknown-case": SCRIPTED_DIAGNOSIS_RESULT,
            }
        )
        with self.assertRaises(BenchmarkRunError) as caught:
            run_benchmark(dataset, mismatched_provider)
        message = str(caught.exception)
        self.assertIn("missing fixtures for cases: case-b", message)
        self.assertIn("fixtures for unknown cases: unknown-case", message)

    def test_runner_rejects_sources_prepared_out_by_public_preprocessing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = load_dataset(
                write_dataset(
                    Path(temp_dir),
                    [
                        make_case_payload(
                            "rejected-source",
                            source_files=[
                                {
                                    "filename": ".env",
                                    "language": "Python",
                                    "content": "DEMO=value\n",
                                }
                            ],
                        )
                    ],
                )
            )

        provider = default_scripted_provider(dataset)
        with self.assertRaisesRegex(
            BenchmarkRunError, "rejected-source.*sensitive filename"
        ):
            run_benchmark(dataset, provider)

    def test_runner_rejects_source_metadata_mismatches(self) -> None:
        cases = (
            (
                "path-slash",
                {
                    "filename": "nested/app.py",
                    "language": "Python",
                    "content": "value = 1\n",
                },
                "filename",
            ),
            (
                "path-backslash",
                {
                    "filename": "nested\\app.py",
                    "language": "Python",
                    "content": "value = 1\n",
                },
                "filename",
            ),
            (
                "language-mismatch",
                {
                    "filename": "app.py",
                    "language": "Java",
                    "content": "public class App {}\n",
                },
                "language",
            ),
        )
        for case_id, source, mismatch_field in cases:
            with self.subTest(case_id=case_id):
                with tempfile.TemporaryDirectory() as temp_dir:
                    dataset = load_dataset(
                        write_dataset(
                            Path(temp_dir),
                            [make_case_payload(case_id, source_files=[source])],
                        )
                    )
                provider = default_scripted_provider(dataset)
                with self.assertRaises(BenchmarkRunError) as caught:
                    run_benchmark(dataset, provider)
                message = str(caught.exception)
                self.assertIn(case_id, message)
                self.assertIn("source_files[0]", message)
                self.assertIn(f"declared {mismatch_field}", message)
                self.assertIn("does not match", message)
                self.assertEqual(provider.requests, {})

    def test_cli_prints_validated_offline_summary(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            _BlockingNetwork(),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            exit_code = main(["--dataset", str(DEFAULT_DATASET_PATH)])

        self.assertEqual(exit_code, EXIT_SUCCESS)
        self.assertEqual(stderr.getvalue(), "")
        summary = json.loads(stdout.getvalue())
        self.assertEqual(summary["mode"], BENCHMARK_MODE)
        self.assertIs(summary["measures_live_gemini_quality"], False)
        self.assertEqual(summary["case_count"], 20)
        self.assertEqual(summary["dataset_hash"], dataset_hash(load_dataset(DEFAULT_DATASET_PATH)))
        self.assertEqual(len(summary["cases"]), 20)
        self.assertTrue(
            all(case["status"] == DiagnosisStatus.SUCCESS.value for case in summary["cases"])
        )

    def test_cli_reports_expected_failures_with_exit_code_one(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            missing = root / "missing.jsonl"
            malformed = root / "malformed.jsonl"
            malformed.write_text(
                json.dumps(make_case_payload("valid-case"))
                + '\n{"schema_version": 1,\n',
                encoding="utf-8",
            )
            duplicate = write_dataset(
                root,
                [make_case_payload("duplicate-case"), make_case_payload("duplicate-case")],
                "duplicate.jsonl",
            )
            rejected_source = write_dataset(
                root,
                [
                    make_case_payload(
                        "rejected-source",
                        source_files=[
                            {
                                "filename": ".env",
                                "language": "Python",
                                "content": "DEMO=value\n",
                            }
                        ],
                    )
                ],
                "rejected-source.jsonl",
            )
            mismatched_source = write_dataset(
                root,
                [
                    make_case_payload(
                        "mismatched-source",
                        source_files=[
                            {
                                "filename": "nested/app.py",
                                "language": "Python",
                                "content": "value = 1\n",
                            }
                        ],
                    )
                ],
                "mismatched-source.jsonl",
            )
            checks = (
                (
                    "missing dataset",
                    missing,
                    ("Benchmark failed:", "Unable to read dataset file", str(missing)),
                ),
                (
                    "malformed JSONL",
                    malformed,
                    ("Benchmark failed:", "Line 2", "invalid JSON"),
                ),
                (
                    "duplicate case IDs",
                    duplicate,
                    ("Benchmark failed:", "Line 2", "duplicate case ID"),
                ),
                (
                    "invalid source preprocessing",
                    rejected_source,
                    ("Benchmark failed:", "rejected-source", "sensitive filename"),
                ),
                (
                    "source metadata mismatch",
                    mismatched_source,
                    ("Benchmark failed:", "mismatched-source", "declared filename"),
                ),
            )
            for label, path, fragments in checks:
                with self.subTest(label=label):
                    completed = run_runner_cli("--dataset", str(path))
                    self.assertEqual(completed.returncode, EXIT_BENCHMARK_ERROR)
                    self.assertEqual(completed.stdout, "")
                    for fragment in fragments:
                        self.assertIn(fragment, completed.stderr)
                    self.assertNotIn("Traceback", completed.stderr)

    def test_cli_preserves_argparse_usage_exit_code(self) -> None:
        completed = run_runner_cli("--not-a-real-option")

        self.assertEqual(completed.returncode, 2)
        self.assertEqual(completed.stdout, "")
        self.assertIn("usage:", completed.stderr)

    def test_runner_import_boundary_in_isolated_subprocess(self) -> None:
        script = """
import builtins
import socket
import sys

def blocked(*args, **kwargs):
    raise AssertionError("Benchmark must not access the network")

socket.getaddrinfo = blocked
socket.create_connection = blocked
socket.socket.connect = blocked

real_import = builtins.__import__

def guarded_import(name, *args, **kwargs):
    if name == "app" or name.startswith("app."):
        raise AssertionError("Benchmark must not import app.py")
    return real_import(name, *args, **kwargs)

builtins.__import__ = guarded_import

from benchmarks.runner import main

exit_code = main([])
assert "app" not in sys.modules, "app.py must not be imported"
raise SystemExit(exit_code)
"""
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )

        self.assertEqual(completed.returncode, EXIT_SUCCESS, completed.stderr)
        self.assertNotIn("Traceback", completed.stderr)
        summary = json.loads(completed.stdout)
        self.assertEqual(summary["mode"], BENCHMARK_MODE)
        self.assertIs(summary["measures_live_gemini_quality"], False)
        self.assertEqual(summary["case_count"], 20)


if __name__ == "__main__":
    unittest.main()
