"""Safe configuration loading for the provider-independent diagnosis engine."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator


SupportedProvider = Literal["gemini"]


class AIConfig(BaseModel):
    """Validated AI settings; credentials are masked and excluded from dumps."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: SupportedProvider = "gemini"
    gemini_api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
    gemini_model: str = Field(default="gemini-3.5-flash-lite", min_length=1)
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)

    @field_validator("provider", mode="before")
    @classmethod
    def normalize_provider(cls, value: object) -> object:
        """Normalize provider names before validating supported values."""
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("gemini_model", mode="before")
    @classmethod
    def normalize_model(cls, value: object) -> object:
        """Trim model identifiers and reject blank values."""
        return value.strip() if isinstance(value, str) else value

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def normalize_api_key(cls, value: object) -> object:
        """Treat absent and blank credentials as unconfigured."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @classmethod
    def from_env(cls, *, dotenv_path: str | Path | None = None) -> "AIConfig":
        """Load the project dotenv file, then validate process environment values."""
        project_dotenv = Path(__file__).resolve().parents[1] / ".env"
        load_dotenv(dotenv_path=dotenv_path or project_dotenv, override=False)
        return cls(
            provider=os.getenv("AI_PROVIDER", "gemini"),
            gemini_api_key=os.getenv("GEMINI_API_KEY"),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            timeout_seconds=os.getenv("AI_TIMEOUT_SECONDS", "30"),
        )

    @property
    def is_configured(self) -> bool:
        """Whether the selected provider has its required configuration."""
        if self.provider == "gemini":
            return self.gemini_api_key is not None
        return False

    def status(self) -> dict[str, str | bool]:
        """Return safe configuration status without exposing credential values."""
        return {
            "provider": self.provider,
            "configured": self.is_configured,
            "model": self.gemini_model,
        }

