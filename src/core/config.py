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
    llm_provider: Literal["ollama", "groq", "claude", "hybrid"] = "ollama"

    # ── Groq ────────────────────────────────────────────────────────────────
    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.6-27b"
    groq_planning_model: str = ""
    groq_coding_model: str = ""
    groq_review_model: str = ""
    groq_summary_model: str = ""
    groq_fallback_to_ollama: bool = True

    # ── Anthropic / Claude ────────────────────────────────────────────────────
    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-4-20250514"

    # ── Ollama ────────────────────────────────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    ollama_coding_model: str = "qwen2.5-coder:7b"
    ollama_summary_model: str = "qwen2.5-coder:3b"
    ollama_embed_model: str = "nomic-embed-text"
    embedding_dimension: int = Field(default=768, ge=64, le=4096)
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    qdrant_upsert_batch_size: int = Field(default=64, ge=1, le=512)
    rag_retrieval_cache_ttl_seconds: int = Field(default=3600, ge=60, le=86400)
    rag_sparse_model: str = "Qdrant/bm25"
    rag_candidate_count: int = Field(default=30, ge=5, le=200)
    rag_rrf_k: int = Field(default=60, ge=1, le=200)
    rag_reranker_enabled: bool = True
    rag_diversity_per_file: int = Field(default=3, ge=1, le=20)

    # ── Workspace ─────────────────────────────────────────────────────────────
    workspace_dir: Path = Field(default=Path("./workspace"))

    # ── Repository selection ─────────────────────────────────────────────────
    # JSON list in env, e.g. REPOSITORY_ROOTS='["~/Projects"]'.  Selected
    # repositories must resolve beneath one of these roots.
    repository_roots: list[Path] = Field(default_factory=lambda: [Path(".")])
    repository_discovery_max_depth: int = Field(default=3, ge=0, le=8)
    api_allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://127.0.0.1:8000", "http://localhost:8000"]
    )

    # ── Disposable command execution ────────────────────────────────────────
    execution_container_image: str = "agentforge-executor:py312"
    execution_cpu_limit: float = Field(default=1.0, gt=0, le=8)
    execution_memory_mb: int = Field(default=512, ge=128, le=8192)
    execution_pids_limit: int = Field(default=128, ge=16, le=2048)
    execution_tmpfs_mb: int = Field(default=64, ge=16, le=1024)
    execution_max_timeout_seconds: int = Field(default=300, ge=1, le=1800)
    execution_max_output_bytes: int = Field(default=64_000, ge=1024, le=1_000_000)
    execution_max_concurrency: int = Field(default=2, ge=1, le=16)
    execution_lease_dir: Path = Path("./workspace/.execution-locks")
    execution_durable_checkpoints: bool = True
    execution_stale_after_seconds: int = Field(default=300, ge=30, le=3600)
    execution_recover_on_startup: bool = True

    @property
    def resolved_repository_roots(self) -> list[Path]:
        """Return canonical, de-duplicated repository discovery roots."""
        roots: list[Path] = []
        for configured in self.repository_roots:
            resolved = configured.expanduser().resolve()
            if resolved not in roots:
                roots.append(resolved)
        return roots

    # ── PostgreSQL ────────────────────────────────────────────────────────────
    postgres_url: str = (
        "postgresql+asyncpg://agent:agent_password@localhost:5432/multiagent"
    )

    # ── Qdrant ────────────────────────────────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "codebase_v3"

    # ── Redis ─────────────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379"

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
    semantic_cache_collection: str = "safe_inference_cache_v1"
    semantic_cache_ttl_seconds: int = Field(default=3600, ge=60, le=86400)
    inference_exact_cache_ttl_seconds: int = Field(default=900, ge=30, le=86400)
    inference_exact_cache_max_entries: int = Field(default=512, ge=1, le=10000)
    inference_prompt_version: str = "v1"

    # ── Model reliability and token budgets ─────────────────────────────────
    llm_task_token_budget: int = Field(default=60_000, ge=1_000, le=2_000_000)
    llm_call_input_token_limit: int = Field(default=30_000, ge=256, le=500_000)
    llm_small_output_token_limit: int = Field(default=1_024, ge=64, le=8_192)
    llm_large_output_token_limit: int = Field(default=4_096, ge=256, le=32_768)
    llm_transient_retry_attempts: int = Field(default=2, ge=1, le=3)
    llm_retry_base_delay_seconds: float = Field(default=0.25, ge=0.0, le=10.0)
    llm_batch_max_concurrency: int = Field(default=4, ge=1, le=16)

    # ── Four-layer agent memory ───────────────────────────────────────────────
    memory_enabled: bool = True
    memory_collection: str = "agent_memory_v1"
    memory_working_ttl_seconds: int = Field(default=7200, ge=300, le=86400)
    memory_top_k: int = Field(default=6, ge=1, le=20)
    memory_min_similarity: float = Field(default=0.30, ge=0.0, le=1.0)
    memory_max_context_chars: int = Field(default=8000, ge=1000, le=30000)
    memory_episodic_ttl_days: int = Field(default=90, ge=1, le=730)
    memory_semantic_ttl_days: int = Field(default=365, ge=1, le=3650)
    memory_procedural_ttl_days: int = Field(default=365, ge=1, le=3650)

    # ── Autonomous tool governance ───────────────────────────────────────────
    tool_max_calls_per_agent: int = Field(default=30, ge=1, le=200)
    tool_max_writes_per_agent: int = Field(default=12, ge=0, le=100)
    tool_max_commands_per_agent: int = Field(default=8, ge=0, le=50)
    tool_max_output_bytes_per_agent: int = Field(
        default=200_000, ge=10_000, le=2_000_000
    )
    tool_max_single_output_bytes: int = Field(
        default=40_000, ge=1_000, le=200_000
    )
    approval_signing_key: str = ""
    approval_signing_key_file: Path = Path("./data/approval-signing.key")
    approval_ttl_seconds: int = Field(default=300, ge=30, le=1800)
    approval_wait_seconds: int = Field(default=300, ge=1, le=1800)
    approval_poll_seconds: float = Field(default=0.5, ge=0.1, le=5.0)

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

    @property
    def is_groq_enabled(self) -> bool:
        """Return True when Groq is configured as a permitted provider."""
        return (
            bool(self.groq_api_key)
            and self.groq_api_key not in ("", "your-key-here")
            and self.llm_provider in ("groq", "hybrid")
        )
