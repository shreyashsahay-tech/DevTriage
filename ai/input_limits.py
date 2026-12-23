"""Centralized, server-side limits for public diagnosis inputs."""

from __future__ import annotations

from collections.abc import Iterable

from ai.models import SourceFileContext


MAX_ERROR_LENGTH = 20_000
MAX_SOURCE_FILES = 5
MAX_SOURCE_FILE_BYTES = 50 * 1024
MAX_TOTAL_SOURCE_BYTES = 100 * 1024
MAX_TOTAL_INPUT_BYTES = 112 * 1024


def _utf8_byte_length(value: str) -> int:
    if not isinstance(value, str):
        raise TypeError("Expected text input.")
    return len(value.encode("utf-8"))


def combined_input_bytes(
    error_text: str,
    source_files: Iterable[SourceFileContext] | None = None,
) -> int:
    """Return UTF-8 bytes for error text plus accepted source content."""
    total = _utf8_byte_length(error_text)
    for source_file in source_files or ():
        if not isinstance(source_file, SourceFileContext):
            raise TypeError("Expected a SourceFileContext.")
        total += _utf8_byte_length(source_file.content)
    return total


def combined_input_budget_message(
    error_text: str,
    source_files: Iterable[SourceFileContext] | None = None,
) -> str | None:
    """Return a safe validation message when the combined budget is exceeded."""
    if combined_input_bytes(error_text, source_files) > MAX_TOTAL_INPUT_BYTES:
        limit_kb = MAX_TOTAL_INPUT_BYTES // 1024
        return (
            f"Combined error text and source content exceeds the {limit_kb} KB limit. "
            "Shorten the error text or reduce the source files."
        )
    return None
