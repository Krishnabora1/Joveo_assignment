"""Centralized configuration loaded from environment variables (.env)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ConfidenceLevel = Literal["High", "Medium", "Low"]

# Explicit confidence thresholds (explainable and documented in write-up)
HIGH_CONFIDENCE_MIN_POSTINGS = 15
MEDIUM_CONFIDENCE_MIN_POSTINGS = 5


def confidence_for_count(supporting_postings: int, mixed_evidence: bool = False) -> ConfidenceLevel:
    """Compute a justified confidence tag from supporting posting count.

    Thresholds:
    - High: >= 15 supporting postings with consistent evidence
    - Medium: 5..14 supporting postings, or >= 15 with mixed/high-variance evidence
    - Low: < 5 supporting postings (directional only)
    """
    if supporting_postings >= HIGH_CONFIDENCE_MIN_POSTINGS:
        return "Medium" if mixed_evidence else "High"
    if supporting_postings >= MEDIUM_CONFIDENCE_MIN_POSTINGS:
        return "Medium"
    return "Low"


class Settings(BaseSettings):
    """Application settings sourced from .env and environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenRouter / LLM configuration
    openrouter_api_key: str = Field(default="", description="OpenRouter API key")
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1")
    openrouter_model: str = Field(default="openrouter/free")
    openrouter_fallback_models: str = Field(
        default="openrouter/free,meta-llama/llama-3.3-70b-instruct:free,google/gemma-3-27b-it:free"
    )
    openrouter_site_url: str = Field(default="http://localhost:8501")
    openrouter_app_name: str = Field(default="Joveo-Talent-Market-Scout")

    # Jobs API (Adzuna primary + Remotive fallback)
    adzuna_app_id: str = Field(default="")
    adzuna_app_key: str = Field(default="")
    adzuna_default_country: str = Field(default="us")

    # Agent tuning
    min_postings_threshold: int = Field(default=10, ge=1)
    target_postings: int = Field(default=50, ge=5)
    analysis_batch_size: int = Field(default=35, ge=5, le=200)
    max_search_retries: int = Field(default=2, ge=0, le=5)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    jobs_api_timeout_seconds: int = Field(default=15, ge=3, le=60)

    # Long-term memory persistence
    store_persist_path: str = Field(default=".talent_scout_store.json")

    @property
    def has_adzuna_credentials(self) -> bool:
        """True when both Adzuna App ID and App Key are configured."""
        return bool(self.adzuna_app_id.strip() and self.adzuna_app_key.strip())

    @property
    def has_openrouter_key(self) -> bool:
        """True when a non-placeholder OpenRouter API key is present."""
        key = self.openrouter_api_key.strip()
        return bool(key) and "your-openrouter-api-key" not in key

    @property
    def model_candidates(self) -> list[str]:
        """Ordered, deduplicated list of primary + fallback OpenRouter models."""
        raw = [self.openrouter_model] + [
            m.strip() for m in self.openrouter_fallback_models.split(",") if m.strip()
        ]
        seen: set[str] = set()
        ordered: list[str] = []
        for model in raw:
            if model and model not in seen:
                seen.add(model)
                ordered.append(model)
        return ordered


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
