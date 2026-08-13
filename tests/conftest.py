"""Test-wide isolation from the developer's local configuration.

``Settings`` reads ``.env`` by default, which is correct for the application and
wrong for the suite: a test that passes or fails depending on whether a developer
happens to have a provider key configured is not a test.  Every test therefore
sees documented defaults plus whatever it passes explicitly.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

from src.core.config import Settings

# Anything a real .env may set that would change routing, budgets or gates.
_ISOLATED_PREFIXES = (
    "GROQ_",
    "NVIDIA_",
    "ANTHROPIC_",
    "OLLAMA_",
    "LLM_",
    "MAX_",
    "CODING_MAX_",
    "RUN_",
    "RISK_",
    "HUMAN_GATE_",
    "SPEC_",
    "LOCALIZER_",
    "STATIC_CHECK_",
    "MEMORY_",
    "TOOL_MAX_",
    "EXECUTION_",
    "APPROVAL_",
    "SEMANTIC_CACHE_",
    "INFERENCE_",
    "REPOSITORY_",
    "WORKSPACE_",
    "CELERY_",
    "PLAYWRIGHT_",
    "GITHUB_",
    "LANGFUSE_",
)


@pytest.fixture(autouse=True, scope="session")
def _isolate_settings_from_local_env() -> Iterator[None]:
    """Ignore .env and configuration-shaped environment variables in tests."""
    original_env_file = Settings.model_config.get("env_file")
    Settings.model_config["env_file"] = None
    removed = {
        key: value
        for key, value in os.environ.items()
        if key.startswith(_ISOLATED_PREFIXES)
    }
    for key in removed:
        del os.environ[key]
    try:
        yield
    finally:
        Settings.model_config["env_file"] = original_env_file
        os.environ.update(removed)
