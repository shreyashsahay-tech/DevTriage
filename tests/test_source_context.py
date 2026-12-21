"""Offline tests for bounded, in-memory source upload preparation."""

from __future__ import annotations

import logging
import unittest
from unittest.mock import patch

from ai.source_context import (
    MAX_SOURCE_FILE_BYTES,
    MAX_TOTAL_SOURCE_BYTES,
    prepare_source_files,
)


class MemoryUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self.data = data
        self.size = len(data)
        self.reads = 0

    def getvalue(self) -> bytes:
        self.reads += 1
        return self.data


class SourceContextUploadTests(unittest.TestCase):
    def test_supported_text_file_is_accepted(self) -> None:
        accepted, feedback = prepare_source_files([MemoryUpload("main.py", b"print('ok')\n")])
        self.assertEqual(len(accepted), 1)
        self.assertEqual((accepted[0].filename, accepted[0].language), ("main.py", "Python"))
        self.assertEqual(accepted[0].content, "print('ok')\n")
        self.assertIn("Accepted main.py", feedback[0])

    def test_unsupported_extension_is_skipped_without_reading(self) -> None:
        upload = MemoryUpload("archive.zip", b"not-source")
        accepted, feedback = prepare_source_files([upload])
        self.assertEqual(accepted, [])
        self.assertIn("unsupported", feedback[0])
        self.assertEqual(upload.reads, 0)

    def test_sensitive_filenames_are_blocked_before_reading(self) -> None:
        for name in (".env", ".env.production.py", "id_rsa", "credentials.py", "private.pem"):
            with self.subTest(name=name):
                upload = MemoryUpload(name, b"API_KEY=hidden")
                accepted, feedback = prepare_source_files([upload])
                self.assertEqual(accepted, [])
                self.assertIn("sensitive filename", feedback[0])
                self.assertEqual(upload.reads, 0)

    def test_binary_and_invalid_utf8_are_rejected(self) -> None:
        for data, reason in ((b"x\x00y", "binary"), (b"\xff\xfe", "UTF-8")):
            with self.subTest(data=data):
                accepted, feedback = prepare_source_files([MemoryUpload("main.py", data)])
                self.assertEqual(accepted, [])
                self.assertIn(reason, feedback[0])

    def test_empty_file_is_rejected(self) -> None:
        accepted, feedback = prepare_source_files([MemoryUpload("main.py", b"")])
        self.assertEqual(accepted, [])
        self.assertIn("empty", feedback[0])

    def test_per_file_size_limit_is_checked_before_read(self) -> None:
        upload = MemoryUpload("large.py", b"x" * (MAX_SOURCE_FILE_BYTES + 1))
        accepted, feedback = prepare_source_files([upload])
        self.assertEqual(accepted, [])
        self.assertIn("50 KB", feedback[0])
        self.assertEqual(upload.reads, 0)

    def test_total_size_limit_skips_later_file(self) -> None:
        first = MemoryUpload("one.py", b"a" * MAX_SOURCE_FILE_BYTES)
        second = MemoryUpload("two.py", b"b" * MAX_SOURCE_FILE_BYTES)
        third = MemoryUpload("three.py", b"c")
        accepted, feedback = prepare_source_files([first, second, third])
        self.assertEqual(len(accepted), 2)
        self.assertEqual(MAX_SOURCE_FILE_BYTES * 2, MAX_TOTAL_SOURCE_BYTES)
        self.assertIn("100 KB", feedback[-1])
        self.assertEqual(third.reads, 0)

    def test_maximum_accepted_file_count(self) -> None:
        uploads = [MemoryUpload(f"file{i}.py", b"x") for i in range(6)]
        accepted, feedback = prepare_source_files(uploads)
        self.assertEqual(len(accepted), 5)
        self.assertIn("maximum of 5", feedback[-1])
        self.assertEqual(uploads[-1].reads, 0)

    def test_filename_uses_only_sanitized_basename(self) -> None:
        accepted, _ = prepare_source_files([MemoryUpload(r"C:\\work\\nested\\main.py", b"x = 1")])
        self.assertEqual(accepted[0].filename, "main.py")

    def test_secret_assignments_and_known_tokens_are_redacted(self) -> None:
        source = b'API_KEY = "assignment-secret"\npassword: hidden-password\n# ghp_abcdefghijklmnopqrstuvwxyz0123456789\n'
        accepted, _ = prepare_source_files([MemoryUpload("settings.py", source)])
        self.assertEqual(len(accepted), 1)
        content = accepted[0].content
        for secret in ("assignment-secret", "hidden-password", "ghp_abcdefghijklmnopqrstuvwxyz0123456789"):
            self.assertNotIn(secret, content)
        self.assertIn("[REDACTED]", content)

    def test_prefixed_secret_assignment_suffixes_are_redacted(self) -> None:
        assignments = (
            "GEMINI_API_KEY='do-not-send'",
            'DB_PASSWORD="do-not-send"',
            'AWS_SECRET_ACCESS_KEY="do-not-send"',
            "API_KEY='do-not-send'",
            'SECRET_KEY="do-not-send"',
        )
        accepted, _ = prepare_source_files([MemoryUpload("settings.py", "\n".join(assignments).encode())])
        self.assertEqual(len(accepted), 1)
        content = accepted[0].content
        for assignment in assignments:
            name, original_value = assignment.split("=", 1)
            self.assertIn(name, content)
            self.assertNotIn(original_value.strip("'\""), content)
            self.assertRegex(content, rf"(?m)^{name}=")
        self.assertIn("GEMINI_API_KEY='[REDACTED]'", content)
        self.assertIn('DB_PASSWORD="[REDACTED]"', content)
        self.assertIn('AWS_SECRET_ACCESS_KEY="[REDACTED]"', content)

    def test_assignment_whitespace_is_preserved_around_redacted_value(self) -> None:
        source = b"GEMINI_API_KEY  =  'hidden'\nDB_PASSWORD=\"hidden-too\""
        accepted, _ = prepare_source_files([MemoryUpload("settings.py", source)])
        self.assertEqual(accepted[0].content, "GEMINI_API_KEY  =  '[REDACTED]'\nDB_PASSWORD=\"[REDACTED]\"")

    def test_non_secret_identifier_suffix_is_not_redacted(self) -> None:
        source = b"API_KEY_NAME='keep-this'\nSECRET_KEY_NAME = \"also-keep-this\""
        accepted, _ = prepare_source_files([MemoryUpload("settings.py", source)])
        self.assertEqual(accepted[0].content, source.decode())

    def test_multiple_prefixed_assignments_are_redacted_in_one_file(self) -> None:
        source = b"GEMINI_API_KEY=first-secret\nDB_PASSWORD=second-secret\nAWS_SECRET_ACCESS_KEY=third-secret"
        accepted, _ = prepare_source_files([MemoryUpload("settings.py", source)])
        self.assertEqual(len(accepted), 1)
        for secret in ("first-secret", "second-secret", "third-secret"):
            self.assertNotIn(secret, accepted[0].content)
        self.assertEqual(accepted[0].content.count("[REDACTED]"), 3)

    def test_no_source_content_is_logged_or_in_feedback(self) -> None:
        secret = "unique-sensitive-source-value-9812"
        upload = MemoryUpload("main.py", f'API_KEY = "{secret}"'.encode())
        with patch.object(logging.Logger, "_log") as log_call:
            accepted, feedback = prepare_source_files([upload])
        self.assertEqual(len(accepted), 1)
        log_call.assert_not_called()
        self.assertNotIn(secret, "\n".join(feedback))


if __name__ == "__main__":
    unittest.main()
