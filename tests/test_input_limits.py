"""Offline tests for centralized diagnosis input budgets."""

from __future__ import annotations

import unittest

from ai.input_limits import (
    MAX_TOTAL_INPUT_BYTES,
    combined_input_budget_message,
    combined_input_bytes,
)
from ai.models import SourceFileContext


class CombinedInputBudgetTests(unittest.TestCase):
    def test_combined_budget_counts_utf8_bytes(self) -> None:
        error_text = "é" * 1_000
        source_content = "a" * (MAX_TOTAL_INPUT_BYTES - len(error_text.encode("utf-8")))
        source_files = [
            SourceFileContext(filename="main.py", language="Python", content=source_content)
        ]

        self.assertEqual(len(error_text), 1_000)
        self.assertEqual(
            combined_input_bytes(error_text, source_files),
            MAX_TOTAL_INPUT_BYTES,
        )
        self.assertIsNone(combined_input_budget_message(error_text, source_files))

        over_source = [
            SourceFileContext(
                filename="main.py",
                language="Python",
                content=source_content + "a",
            )
        ]
        message = combined_input_budget_message(error_text, over_source)
        self.assertIsNotNone(message)
        assert message is not None
        self.assertIn("112 KB", message)

    def test_invalid_source_context_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            combined_input_bytes("Example error", [object()])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
