"""Validation and serialization tests for diagnosis data models."""

from __future__ import annotations

import unittest

from pydantic import ValidationError

from ai.models import DiagnosisRequest, SourceFileContext


class SourceFileContextTests(unittest.TestCase):
    def test_valid_source_file_context(self) -> None:
        source = SourceFileContext(filename="main.py", language="Python", content="print('hello')")
        self.assertEqual(source.filename, "main.py")
        self.assertEqual(source.language, "Python")
        self.assertEqual(source.content, "print('hello')")

    def test_required_values_cannot_be_missing_or_empty(self) -> None:
        for values in (
            {"language": "Python", "content": "x = 1"},
            {"filename": "main.py", "content": "x = 1"},
            {"filename": "main.py", "language": "Python"},
            {"filename": "", "language": "Python", "content": "x = 1"},
            {"filename": "main.py", "language": "", "content": "x = 1"},
            {"filename": "main.py", "language": "Python", "content": ""},
        ):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                SourceFileContext.model_validate(values)

    def test_filename_and_language_have_reasonable_maximum_lengths(self) -> None:
        with self.assertRaises(ValidationError):
            SourceFileContext(filename="x" * 256, language="Python", content="x")
        with self.assertRaises(ValidationError):
            SourceFileContext(filename="main.py", language="x" * 51, content="x")


class DiagnosisRequestSourceFilesTests(unittest.TestCase):
    def test_request_without_source_files_is_backward_compatible(self) -> None:
        request = DiagnosisRequest(error_text="An error occurred")
        self.assertEqual(request.source_files, [])

    def test_request_accepts_multiple_source_files(self) -> None:
        request = DiagnosisRequest(
            error_text="TypeError: bad value",
            source_files=[
                SourceFileContext(filename="app.py", language="Python", content="run()"),
                SourceFileContext(filename="client.ts", language="TypeScript", content="run();"),
            ],
        )
        self.assertEqual(len(request.source_files), 2)

    def test_source_files_serialize_and_validate_from_dictionary(self) -> None:
        request = DiagnosisRequest(
            error_text="Compilation failed",
            source_files=[SourceFileContext(filename="main.cpp", language="C++", content="int main() {}")],
        )
        data = request.model_dump(mode="json")
        self.assertEqual(data["source_files"][0], {
            "filename": "main.cpp",
            "language": "C++",
            "content": "int main() {}",
        })
        restored = DiagnosisRequest.model_validate(data)
        self.assertEqual(restored, request)


if __name__ == "__main__":
    unittest.main()
