from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    embedding_provider: Literal["local", "gemini"] = "local"
    embedding_device: Literal["auto", "cpu", "mps"] = "auto"
    embedding_batch_size: int = Field(4, ge=1, le=32)
    embedding_max_length: int = Field(1024, ge=32, le=8192)
    embedding_revision: str = Field(
        "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", pattern="^[0-9a-f]{40}$"
    )
    embedding_offline: bool = True
    github_token: str
    gemini_api_key: str = ""
    database_url: str = (
        "postgresql://triage:triage_dev_password@localhost:5432/oss_triage"
    )
    redis_url: str = "redis://localhost:6379/0"
    llm_model: str = "gemini-3.5-flash-lite"
    fallback_llm_model: str = "gemini-3.6-flash"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
