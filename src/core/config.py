"""Application configuration loaded from environment variables / .env file."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM Provider ──────────────────────────────────────────────────────────
    llm_provider: Literal["ollama", "claude", "hybrid"] = "ollama"

    # ── Anthropic / Claude ────────────────────────────────────────────────────
    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-4-20250514"

    # ── Ollama ────────────────────────────────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    ollama_coding_model: str = "qwen2.5-coder:7b"
    ollama_embed_model: str = "nomic-embed-text"

    # ── Workspace ─────────────────────────────────────────────────────────────
    workspace_dir: Path = Field(default=Path("./workspace"))

    # ── PostgreSQL ────────────────────────────────────────────────────────────
    postgres_url: str = "postgresql+asyncpg://agent:agent_password@localhost:5432/multiagent"

    # ── Qdrant ────────────────────────────────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "codebase"

    # ── Redis ─────────────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379"

    # ── RabbitMQ ──────────────────────────────────────────────────────────────
    rabbitmq_url: str = "amqp://agent:agent_password@localhost:5672/"

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: str = "INFO"

    # ── GitHub MCP server ────────────────────────────────────────────────────
    github_token: str = ""

    # ── Playwright MCP server ────────────────────────────────────────────────
    playwright_enabled: bool = False

    # ── Langfuse observability ────────────────────────────────────────────────
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    # ── Celery task queue ─────────────────────────────────────────────────────
    celery_enabled: bool = False
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    # ── Semantic cache ────────────────────────────────────────────────────────
    semantic_cache_enabled: bool = True
    semantic_cache_threshold: float = 0.92

    # ── Episodic memory ───────────────────────────────────────────────────────
    episodic_memory_enabled: bool = True

    # ── Agent limits ──────────────────────────────────────────────────────────
    max_tool_iterations: int = 10
    max_agent_retries: int = 3
    task_timeout_seconds: int = 300

    @property
    def is_claude_enabled(self) -> bool:
        """Return True when a valid API key is present and the provider allows Claude."""
        return (
            bool(self.anthropic_api_key)
            and self.anthropic_api_key not in ("", "your-key-here")
            and self.llm_provider in ("claude", "hybrid")
        )
