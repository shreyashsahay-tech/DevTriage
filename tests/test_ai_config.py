"""Focused tests for AI provider configuration loading and secrecy."""

from __future__ import annotations

import os
from pathlib import Path
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from ai.config import AIConfig


class AIConfigTests(unittest.TestCase):
    def load_config(self, **values: str) -> AIConfig:
        """Load a config with isolated environment values."""
        keys = ("AI_PROVIDER", "GEMINI_API_KEY", "GEMINI_MODEL", "AI_TIMEOUT_SECONDS")
        env = {key: values[key] for key in keys if key in values}
        with patch.dict(os.environ, env, clear=True):
            return AIConfig.from_env(dotenv_path="NUL")

    def test_missing_api_key_is_not_configured(self) -> None:
        config = self.load_config()
        self.assertEqual(config.provider, "gemini")
        self.assertEqual(config.gemini_model, "gemini-3.5-flash-lite")
        self.assertFalse(config.is_configured)
        self.assertFalse(config.status()["configured"])

    def test_valid_configuration(self) -> None:
        config = self.load_config(
            AI_PROVIDER="GeMiNi",
            GEMINI_API_KEY="temporary-test-key",
            GEMINI_MODEL="gemini-test-model",
            AI_TIMEOUT_SECONDS="45",
        )
        self.assertEqual(config.provider, "gemini")
        self.assertTrue(config.is_configured)
        self.assertEqual(config.gemini_model, "gemini-test-model")
        self.assertEqual(config.timeout_seconds, 45.0)

    def test_custom_model_environment_override_is_preserved(self) -> None:
        config = self.load_config(GEMINI_MODEL="gemini-custom-model")
        self.assertEqual(config.gemini_model, "gemini-custom-model")

    def test_invalid_timeout_is_rejected(self) -> None:
        for timeout in ("0", "-1", "301", "not-a-number"):
            with self.subTest(timeout=timeout), self.assertRaises(ValidationError):
                self.load_config(AI_TIMEOUT_SECONDS=timeout)

    def test_unsupported_provider_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            self.load_config(AI_PROVIDER="unsupported")

    def test_api_key_is_not_exposed(self) -> None:
        secret = "temporary-secret-value"
        config = self.load_config(GEMINI_API_KEY=secret)
        self.assertNotIn(secret, repr(config))
        self.assertNotIn(secret, str(config))
        self.assertNotIn(secret, repr(config.status()))
        self.assertNotIn(secret, str(config.model_dump()))

    def test_default_dotenv_path_is_project_root(self) -> None:
        with patch.dict(os.environ, {}, clear=True), patch("ai.config.load_dotenv") as loader:
            AIConfig.from_env()
        self.assertEqual(loader.call_args.kwargs["dotenv_path"], Path(__file__).resolve().parents[1] / ".env")


if __name__ == "__main__":
    unittest.main()

