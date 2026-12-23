"""Streamlit dashboard diagnosis tests using a mocked diagnosis engine."""

from __future__ import annotations

import unittest
from itertools import chain
from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from ai.models import DiagnosisResult, DiagnosisStatus, EvidenceItem, Recommendation, RootCause
from ai.engine import MAX_ERROR_LENGTH
from ai.input_limits import MAX_TOTAL_INPUT_BYTES


class AppDiagnosisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.database = Mock()
        self.database.list_scans.return_value = []
        self.engine_type = Mock()
        self.engine = self.engine_type.return_value
        self.result = DiagnosisResult(
            status=DiagnosisStatus.SUCCESS,
            summary="A likely missing dependency.",
            confidence=0.85,
            root_causes=[RootCause(
                title="Dependency unavailable",
                explanation="The traceback reports an import failure.",
                confidence=0.8,
                evidence_refs=["finding-1"],
            )],
            evidence=[EvidenceItem(source="Python", detail="Import failed", evidence_id="finding-1")],
            recommendations=[
                Recommendation(text="Review the environment", priority=2, commands=["python -m pip show demo"], verification_steps=["Retry the import"]),
                Recommendation(text="Confirm the package is installed", priority=1),
            ],
            limitations=["Project dependency files were not provided."],
        )
        self.engine.diagnose.return_value = self.result
        self.patches = [
            patch("database.db.DatabaseManager", return_value=self.database),
            patch("database.db.quick_store_scan", return_value=1),
            patch("ai.engine.DiagnosisEngine", self.engine_type),
        ]
        for active in self.patches:
            active.start()
        self.addCleanup(self._stop_patches)
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        self.app = AppTest.from_file(app_path, default_timeout=10).run()

    def _stop_patches(self) -> None:
        for active in reversed(self.patches):
            active.stop()

    def test_engine_runs_only_after_diagnose_click_and_result_renders(self) -> None:
        self.assertEqual(self.engine.diagnose.call_count, 0)
        self.app.text_area[0].set_value("ModuleNotFoundError: demo")
        self.app.run()
        self.assertEqual(self.engine.diagnose.call_count, 0)

        self.app.button[0].click().run()
        self.engine.diagnose.assert_called_once_with("ModuleNotFoundError: demo", include_environment=False)
        rendered = "\n".join(str(item.value) for item in chain(
            self.app.markdown, self.app.caption, self.app.success
        ))
        self.assertIn("Diagnosis ready", rendered)
        self.assertIn("Dependency unavailable", rendered)
        self.assertIn("Import failed", rendered)
        self.assertIn("finding-1", rendered)
        self.assertIn("Priority 1", rendered)
        self.assertIn("Confirm the package is installed", rendered)
        self.assertIn("Priority 2", rendered)
        self.assertIn("python -m pip show demo", "\n".join(item.value for item in self.app.code))
        self.assertIn("Project dependency files were not provided", rendered)

    def test_result_persists_on_rerun_and_input_change_clears_it(self) -> None:
        self.app.text_area[0].set_value("TypeError: demo")
        self.app.button[0].click().run()
        calls_after_diagnose = self.engine.diagnose.call_count
        self.app.run()
        self.assertEqual(self.engine.diagnose.call_count, calls_after_diagnose)
        self.assertIn("A likely missing dependency", "\n".join(item.value for item in self.app.markdown))

        self.app.text_area[0].set_value("New traceback")
        self.app.run()
        self.assertNotIn("A likely missing dependency", "\n".join(item.value for item in self.app.markdown))

    def test_session_cooldown_blocks_repeat_submission(self) -> None:
        self.app.text_area[0].set_value("Some error")
        self.app.button[0].click().run()
        self.assertEqual(self.engine.diagnose.call_count, 1)
        self.app.button[0].click().run()
        self.assertEqual(self.engine.diagnose.call_count, 1)
        self.assertTrue(any("Please wait" in str(item.value) for item in self.app.warning))

    def test_blank_and_oversized_input_do_not_start_cooldown(self) -> None:
        self.app.button[0].click().run()
        self.assertIsNone(self.app.session_state["last_diagnosis_attempt"])
        self.app.text_area[0].set_value("x" * (MAX_ERROR_LENGTH + 1))
        self.app.button[0].click().run()
        self.assertIsNone(self.app.session_state["last_diagnosis_attempt"])
        self.assertEqual(self.engine.diagnose.call_count, 0)

    def test_limit_captions_match_server_limits(self) -> None:
        rendered = "\n".join(str(item.value) for item in self.app.caption)
        self.assertIn(f"{MAX_ERROR_LENGTH:,} characters", rendered)
        self.assertIn("Up to 5 files", rendered)
        self.assertIn("50 KB each", rendered)
        self.assertIn("100 KB total", rendered)
        self.assertIn("112 KB max", rendered)

    def test_combined_budget_at_limit_runs_diagnosis(self) -> None:
        source_total = MAX_TOTAL_INPUT_BYTES - MAX_ERROR_LENGTH
        first_size = 50 * 1024
        second_size = source_total - first_size
        self.app.file_uploader[0].upload(
            "first.py", b"a" * first_size
        ).upload(
            "second.py", b"b" * second_size
        ).run()
        self.app.text_area[0].set_value("x" * MAX_ERROR_LENGTH)
        self.app.button[0].click().run()

        self.assertEqual(self.engine.diagnose.call_count, 1)
        self.assertIsNotNone(self.app.session_state["last_diagnosis_attempt"])

    def test_combined_budget_exceeded_blocks_before_engine_and_cooldown(self) -> None:
        source_total = MAX_TOTAL_INPUT_BYTES - MAX_ERROR_LENGTH + 1
        first_size = 50 * 1024
        second_size = source_total - first_size
        self.app.file_uploader[0].upload(
            "first.py", b"a" * first_size
        ).upload(
            "second.py", b"b" * second_size
        ).run()
        self.app.text_area[0].set_value("x" * MAX_ERROR_LENGTH)
        self.app.button[0].click().run()

        self.assertEqual(self.engine.diagnose.call_count, 0)
        self.assertIsNone(self.app.session_state["last_diagnosis_attempt"])
        warning = "\n".join(str(item.value) for item in self.app.warning)
        self.assertIn("112 KB", warning)

    def test_public_dashboard_hides_host_environment_and_scan_history(self) -> None:
        rendered = "\n".join(item.value for item in self.app.markdown)
        self.assertNotIn("Environment Diagnostics", rendered)
        self.assertNotIn("Scan History", rendered)
        self.assertNotIn("Tool Detection Results", rendered)
        self.assertNotIn("System Overview", rendered)
        self.assertEqual(self.engine.diagnose.call_count, 0)
    def test_failed_engine_call_does_not_crash_dashboard(self) -> None:
        self.engine.diagnose.side_effect = RuntimeError("sensitive provider exception")
        self.app.text_area[0].set_value("Some error")
        self.app.button[0].click().run()
        self.assertFalse(self.app.exception)
        output = "\n".join(str(item.value) for item in chain(self.app.markdown, self.app.error))
        self.assertNotIn("sensitive provider exception", output)
        self.assertIn("temporarily unavailable", output)

    def test_uploader_rotates_after_success_and_preserves_diagnosis(self) -> None:
        self.app.text_area[0].set_value("Some error")
        self.app.file_uploader[0].upload("main.py", b"def run(): pass").run()
        old_key = "diagnosis_source_uploads_0"

        self.app.button[0].click().run()

        self.assertEqual(self.app.session_state["diagnosis_upload_generation"], 1)
        self.assertNotIn(old_key, self.app.session_state)
        self.assertEqual(self.app.file_uploader[0].key, "diagnosis_source_uploads_1")
        self.assertEqual(self.app.file_uploader[0].value, [])
        self.assertEqual(self.app.session_state["diagnosis_result"], self.result)
        self.assertIn("A likely missing dependency", "\n".join(item.value for item in self.app.markdown))
        source_files = self.engine.diagnose.call_args.kwargs["source_files"]
        self.assertEqual(source_files[0].filename, "main.py")

    def test_uploader_rotates_after_failed_attempt_and_shows_safe_notice(self) -> None:
        self.engine.diagnose.side_effect = RuntimeError("private exception text")
        self.app.text_area[0].set_value("Some error")
        self.app.file_uploader[0].upload("main.py", b"def run(): pass").run()

        self.app.button[0].click().run()

        self.assertEqual(self.app.session_state["diagnosis_upload_generation"], 1)
        self.assertNotIn("diagnosis_source_uploads_0", self.app.session_state)
        self.assertEqual(self.app.file_uploader[0].key, "diagnosis_source_uploads_1")
        self.assertEqual(self.app.file_uploader[0].value, [])
        self.assertIsNone(self.app.session_state["diagnosis_result"])
        rendered = "\n".join(str(item.value) for item in self.app.error)
        self.assertIn("temporarily unavailable", rendered)
        self.assertNotIn("private exception text", rendered)

    def test_same_source_files_can_be_uploaded_again_after_reset(self) -> None:
        self.app.text_area[0].set_value("Some error")
        self.app.file_uploader[0].upload("main.py", b"def run(): pass").run()
        self.app.button[0].click().run()
        self.assertEqual(self.engine.diagnose.call_count, 1)

        self.app.file_uploader[0].upload("main.py", b"def run(): pass").run()
        self.app.session_state["last_diagnosis_attempt"] = 0.0
        self.assertEqual(len(self.app.file_uploader[0].value), 1)
        self.app.button[0].click().run()
        self.assertEqual(self.engine.diagnose.call_count, 2)
        self.assertEqual(self.app.file_uploader[0].value, [])

    def test_source_change_invalidates_previous_diagnosis(self) -> None:
        self.app.text_area[0].set_value("Some error")
        self.app.file_uploader[0].upload("first.py", b"value = 1").run()
        self.app.button[0].click().run()
        self.assertIn("A likely missing dependency", "\n".join(item.value for item in self.app.markdown))

        self.app.file_uploader[0].upload("second.py", b"value = 2").run()

        self.assertIsNone(self.app.session_state["diagnosis_result"])
        self.assertNotIn("A likely missing dependency", "\n".join(item.value for item in self.app.markdown))

    def test_privacy_notice_is_visible_without_uploads(self) -> None:
        rendered = "\n".join(str(item.value) for item in self.app.caption)
        self.assertIn("Privacy:", rendered)
        self.assertIn("Error text and any accepted source files are sent to Google Gemini", rendered)
        self.assertIn("only when you diagnose", rendered)
        self.assertIn("best-effort", rendered)
        self.assertIn("do not paste credentials", rendered)
        self.assertEqual(rendered.count("Privacy:"), 1)

    def test_privacy_notice_remains_accurate_with_uploaded_source(self) -> None:
        self.app.file_uploader[0].upload("main.py", b"value = 1").run()
        rendered = "\n".join(str(item.value) for item in self.app.caption)
        self.assertIn("Privacy:", rendered)
        self.assertIn("Error text and any accepted source files are sent to Google Gemini", rendered)
        self.assertIn("do not paste credentials", rendered)
        self.assertEqual(rendered.count("Privacy:"), 1)

    def test_unavailable_result_displays_key_setup_hint(self) -> None:
        self.engine.diagnose.return_value = DiagnosisResult(
            status=DiagnosisStatus.UNAVAILABLE,
            summary="Gemini API key is not configured. Add GEMINI_API_KEY to your .env file to enable AI diagnosis.",
            error_message="Gemini API key is not configured. Add GEMINI_API_KEY to your .env file to enable AI diagnosis.",
        )
        self.app.text_area[0].set_value("Some error")
        self.app.button[0].click().run()
        rendered = "\n".join(str(item.value) for item in chain(self.app.markdown, self.app.caption, self.app.warning))
        self.assertIn("GEMINI_API_KEY", rendered)
        self.assertIn("Add GEMINI_API_KEY to your .env file", rendered)

    def test_hourly_capacity_result_displays_safe_usage_limit_warning(self) -> None:
        message = "Hourly diagnosis capacity has been reached. Please try again later."
        self.engine.diagnose.return_value = DiagnosisResult(
            status=DiagnosisStatus.UNAVAILABLE,
            summary=message,
            error_message=message,
        )
        self.app.text_area[0].set_value("Some error")
        self.app.button[0].click().run()
        warnings = [item for item in self.app.warning if message in str(item.value)]
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0].proto.title, "Usage limit reached")
        self.assertFalse(self.app.exception)


if __name__ == "__main__":
    unittest.main()

