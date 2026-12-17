"""Central configuration for the TasteTrip backend.

Every value can be overridden with an environment variable prefixed with
``TASTETRIP_`` (e.g. ``TASTETRIP_MODEL=llama3.1:8b``).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TASTETRIP_",
        env_file=(str(BACKEND_DIR / ".env"), str(REPO_ROOT / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ------------------------------------------------------------------ LLM
    # Any LLMAdapter spec: an Ollama tag ("qwen2.5:7b", "llama3.1:8b") or a
    # hosted spec ("groq:llama-3.1-8b-instant", "gemini:gemini-2.0-flash").
    model: str = "qwen2.5:7b"
    ollama_base_url: str = "http://localhost:11434"
    llm_temperature: float = 0.1
    llm_num_ctx: int = 8192
    llm_num_predict_planner: int = 500
    llm_num_predict_draft: int = 3200
    llm_timeout_s: float = 300.0
    llm_seed: int = 7
    # Ask Ollama to constrain the draft to the itinerary JSON schema.
    llm_json_schema: bool = True

    # ---------------------------------------------------------------- agent
    max_steps: int = 6
    tool_timeout_s: float = 8.0
    max_memories: int = 6
    initial_memories: int = 4
    max_draft_repairs: int = 1
    max_revisions: int = 1
    max_tool_outputs_chars: int = 2600

    # --------------------------------------------------------------- memory
    data_dir: Path = BACKEND_DIR / "data"
    seed_file: Path = BACKEND_DIR / "data" / "seed" / "personas.json"
    embedding_model: str = "all-MiniLM-L6-v2"
    chroma_collection: str = "travel_memory"
    default_user: str = "aarav"
    recency_half_life_days: float = 365.0
    recency_weight: float = 0.18
    # Chunks of the same memory allowed in one retrieval result.
    max_chunks_per_memory: int = 2

    # ------------------------------------------------------------ web / api
    http_user_agent: str = "TasteTrip/0.1 (local travel-planning agent)"
    http_timeout_s: float = 7.5
    weather_cache_ttl_hours: float = 3.0
    geo_cache_ttl_days: float = 30.0
    route_cache_ttl_hours: float = 24.0
    web_cache_ttl_hours: float = 6.0
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )
    rate_limit_per_minute: int = 30

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "tastetrip.db"

    @property
    def db_url(self) -> str:
        return f"sqlite:///{self.db_path.as_posix()}"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.chroma_dir, self.cache_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings


def reset_settings_cache() -> None:
    """Used by tests that point TASTETRIP_DATA_DIR at a temp directory."""
    get_settings.cache_clear()
