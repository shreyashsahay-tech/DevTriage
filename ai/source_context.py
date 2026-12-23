"""Safe, in-memory preparation of source files for diagnosis context."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from ai.input_limits import (
    MAX_SOURCE_FILES,
    MAX_SOURCE_FILE_BYTES,
    MAX_TOTAL_SOURCE_BYTES,
)
from ai.models import SourceFileContext


LANGUAGES = {
    ".py": "Python", ".js": "JavaScript", ".jsx": "JavaScript JSX",
    ".ts": "TypeScript", ".tsx": "TypeScript JSX", ".java": "Java",
    ".c": "C", ".cpp": "C++", ".h": "C/C++ header", ".hpp": "C++ header",
    ".cs": "C#", ".go": "Go", ".rs": "Rust", ".rb": "Ruby",
    ".php": "PHP", ".swift": "Swift", ".kt": "Kotlin", ".sh": "Shell",
    ".sql": "SQL", ".html": "HTML", ".css": "CSS",
}

_SENSITIVE_NAMES = {
    ".npmrc", ".pypirc", ".netrc", "credentials", "credentials.json",
    "service-account.json", "google-credentials.json", "id_rsa", "id_ed25519",
}
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".keystore")
_AUTH_HEADER = re.compile(
    r"(?im)(?P<name>\b(?:proxy-)?authorization\s*[:=]\s*)"
    r"(?:(?P<scheme>bearer|basic|token)\s+)?"
    r"(?P<credential>\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\s,;\r\n]+)"
)
_PEM_PRIVATE_KEY = re.compile(
    r"-----BEGIN (?P<label>[A-Z0-9 ]*PRIVATE KEY)-----[\s\S]*?-----END (?P=label)-----"
)
_URL_CREDENTIALS = re.compile(
    r"(?i)(?P<scheme>\b[a-z][a-z0-9+.-]*://)(?P<username>[^\s/@:]*):"
    r"(?P<password>[^\s/@]*)@(?P<rest>[^\s/@]+)"
)
_SECRET_ASSIGNMENT = re.compile(
    r"(?im)(?P<name>\b(?:[A-Za-z_][A-Za-z0-9_]*_)?(?:secret[_-]?access[_-]?key|"
    r"secret[_-]?key|access[_-]?key|api[_-]?key|client[_-]?secret|private[_-]?key|"
    r"password|passwd|credential|token|secret)\b[\"']?)"
    r"(?P<assignment>\s*[:=]\s*)(?:(?P<quote>['\"])[^\r\n]*?(?P=quote)|[^\s#;,\r\n]+)"
)
_SECRET_PATTERNS = (
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\bASIA[0-9A-Z]{16}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*"), "Bearer [REDACTED_TOKEN]"),
)


def _safe_basename(filename: Any) -> str:
    """Drop all supplied path components and control characters."""
    raw = filename if isinstance(filename, str) else "uploaded-source"
    basename = re.split(r"[\\/]", raw)[-1]
    basename = "".join(char for char in basename if char.isprintable()).strip()
    return (basename or "uploaded-source")[:255]


def _is_sensitive_filename(filename: str) -> bool:
    lowered = filename.lower()
    if lowered == ".env" or lowered.startswith(".env."):
        return True
    if lowered in _SENSITIVE_NAMES or any(lowered.endswith(suffix) for suffix in _SENSITIVE_SUFFIXES):
        return True
    return any(marker in lowered for marker in ("credential", "secret", "private_key"))


def redact_secrets(content: str) -> str:
    """Best-effort, heuristic redaction of common credential patterns.

    This is deterministic and side-effect-free, but it cannot detect every
    secret format. Unrecognized or encoded credentials may remain.
    """

    def redact_auth_header(match: re.Match[str]) -> str:
        credential = match.group("credential")
        quote = ""
        if len(credential) >= 2 and credential[0] in ("'", '"') and credential[-1] == credential[0]:
            quote = credential[0]
        scheme = match.group("scheme")
        prefix = f"{match.group('name')}{scheme} " if scheme else match.group("name")
        return f"{prefix}{quote}[REDACTED]{quote}"

    def redact_pem(match: re.Match[str]) -> str:
        return "[REDACTED_PRIVATE_KEY]" + "\n" * match.group(0).count("\n")

    def redact_url_credentials(match: re.Match[str]) -> str:
        return f"{match.group('scheme')}{match.group('username')}:[REDACTED]@{match.group('rest')}"

    def redact_assignment(match: re.Match[str]) -> str:
        if match.group("quote") is None and ":" in match.group("assignment"):
            following = match.string[match.end():]
            if re.match(r"[ \t]+[^\s#;,]", following):
                return match.group(0)
        quote = match.group("quote")
        replacement = f"{quote}[REDACTED]{quote}" if quote else "[REDACTED]"
        return f"{match.group('name')}{match.group('assignment')}{replacement}"

    redacted = _AUTH_HEADER.sub(redact_auth_header, content)
    redacted = _PEM_PRIVATE_KEY.sub(redact_pem, redacted)
    redacted = _URL_CREDENTIALS.sub(redact_url_credentials, redacted)
    redacted = _SECRET_ASSIGNMENT.sub(redact_assignment, redacted)
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def prepare_source_files(uploaded_files: Iterable[Any] | None) -> tuple[list[SourceFileContext], list[str]]:
    """Validate uploaded in-memory objects and return contexts plus safe feedback.

    This function never writes data to disk, logs upload content, or executes it.
    Feedback includes sanitized filenames and reasons only.
    """
    accepted: list[SourceFileContext] = []
    feedback: list[str] = []
    total_bytes = 0

    for uploaded in uploaded_files or ():
        filename = _safe_basename(getattr(uploaded, "name", None))
        suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        extension = f".{suffix}" if suffix else ""
        language = LANGUAGES.get(extension)

        if _is_sensitive_filename(filename):
            feedback.append(f"Skipped {filename}: sensitive filename.")
            continue
        if language is None:
            feedback.append(f"Skipped {filename}: unsupported source-file extension.")
            continue
        if len(accepted) >= MAX_SOURCE_FILES:
            feedback.append(f"Skipped {filename}: maximum of {MAX_SOURCE_FILES} accepted files reached.")
            continue

        declared_size = getattr(uploaded, "size", None)
        if isinstance(declared_size, int) and declared_size > MAX_SOURCE_FILE_BYTES:
            feedback.append(
                f"Skipped {filename}: file exceeds the "
                f"{MAX_SOURCE_FILE_BYTES // 1024} KB per-file limit."
            )
            continue
        if isinstance(declared_size, int) and total_bytes + declared_size > MAX_TOTAL_SOURCE_BYTES:
            feedback.append(
                f"Skipped {filename}: total source content exceeds the "
                f"{MAX_TOTAL_SOURCE_BYTES // 1024} KB limit."
            )
            continue

        try:
            raw = uploaded.getvalue()
        except Exception:
            feedback.append(f"Skipped {filename}: file data could not be read.")
            continue
        if not isinstance(raw, bytes):
            feedback.append(f"Skipped {filename}: file data is not binary-safe text input.")
            continue
        if len(raw) > MAX_SOURCE_FILE_BYTES:
            feedback.append(
                f"Skipped {filename}: file exceeds the "
                f"{MAX_SOURCE_FILE_BYTES // 1024} KB per-file limit."
            )
            continue
        if total_bytes + len(raw) > MAX_TOTAL_SOURCE_BYTES:
            feedback.append(
                f"Skipped {filename}: total source content exceeds the "
                f"{MAX_TOTAL_SOURCE_BYTES // 1024} KB limit."
            )
            continue
        if not raw:
            feedback.append(f"Skipped {filename}: file is empty.")
            continue
        if b"\x00" in raw:
            feedback.append(f"Skipped {filename}: binary content is not accepted.")
            continue
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            feedback.append(f"Skipped {filename}: file is not valid UTF-8 text.")
            continue
        if not content.strip() or any(ord(char) < 32 and char not in "\r\n\t\f" for char in content):
            feedback.append(f"Skipped {filename}: file is empty or contains binary data.")
            continue

        safe_content = redact_secrets(content)
        accepted.append(SourceFileContext(filename=filename, language=language, content=safe_content))
        total_bytes += len(raw)
        feedback.append(f"Accepted {filename} ({language}).")

    return accepted, feedback
