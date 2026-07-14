"""Compatibility checks for the optional Langfuse v4 adapter."""

from unittest.mock import MagicMock

from src.core.config import Settings
from src.observability.tracing import LangfuseTracer


def test_langfuse_v4_observation_lifecycle() -> None:
    tracer = LangfuseTracer(Settings(_env_file=None, langfuse_secret_key=""))
    client = MagicMock()
    root = MagicMock()
    generation = MagicMock()
    client.create_trace_id.return_value = "a" * 32
    client.start_observation.return_value = root
    root.start_observation.return_value = generation
    tracer._client = client

    assert tracer.start_trace("task-id", "Task", "description") is root
    tracer.log_generation(
        "coding", "model", [{"role": "user", "content": "x"}],
        "result", {"prompt_tokens": 2, "completion_tokens": 1}, 0.0, 0.1,
    )
    tracer.end_trace("task-id", "completed", {"ok": True})

    client.start_observation.assert_called_once()
    root.start_observation.assert_called_once()
    generation.end.assert_called_once()
    root.end.assert_called_once()
