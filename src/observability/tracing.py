"""Langfuse distributed tracing for LLM calls.

Wraps the Langfuse SDK so tracing is completely optional — if LANGFUSE_SECRET_KEY
is not set, every method is a no-op and nothing changes in production behaviour.

Usage
-----
The tracer is a singleton stored in app state (_state["tracer"]).
The LLM provider receives the tracer at init and calls log_generation() after
each inference. The orchestrator calls start_trace() / end_trace() per task.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any, TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from src.core.config import Settings

logger = structlog.get_logger(__name__)

# ContextVar lets async tasks carry trace context without passing it explicitly.
# Each asyncio Task has its own copy, so concurrent tasks don't interfere.
_active_trace: ContextVar[Any] = ContextVar("langfuse_trace", default=None)


class LangfuseTracer:
    """Optional Langfuse tracing wrapper.

    All methods are safe to call even when Langfuse is not configured —
    they become no-ops so the rest of the codebase needs no conditional logic.
    """

    def __init__(self, settings: "Settings") -> None:
        self._client: Any = None
        self._enabled = False

        if not settings.langfuse_secret_key:
            logger.info("langfuse_disabled", reason="LANGFUSE_SECRET_KEY not set")
            return

        try:
            from langfuse import Langfuse
            self._client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )
            self._enabled = True
            logger.info("langfuse_enabled", host=settings.langfuse_host)
        except ImportError:
            logger.warning("langfuse_import_error", hint="run: uv add langfuse")
        except Exception as exc:
            logger.warning("langfuse_init_error", error=str(exc))

    @property
    def enabled(self) -> bool:
        return self._enabled

    # ── Trace lifecycle ───────────────────────────────────────────────────────

    def start_trace(self, task_id: str, task_title: str, description: str = "") -> Any:
        """Open a new trace for a task. Stores it in the ContextVar."""
        if not self._client:
            return None
        try:
            trace_id = self._client.create_trace_id(seed=task_id)
            trace = self._client.start_observation(
                trace_context={"trace_id": trace_id},
                name=task_title,
                as_type="agent",
                input={"description": description},
            )
            _active_trace.set(trace)
            logger.debug("langfuse_trace_started", task_id=task_id)
            return trace
        except Exception as exc:
            logger.warning("langfuse_trace_error", error=str(exc))
            return None

    def end_trace(self, task_id: str, status: str, output: Any = None) -> None:
        """Close the current trace with final status."""
        trace = _active_trace.get()
        if not trace:
            return
        try:
            trace.update(output={"status": status, "result": output})
            trace.end()
            _active_trace.set(None)
            logger.debug("langfuse_trace_ended", task_id=task_id, status=status)
        except Exception as exc:
            logger.warning("langfuse_trace_end_error", error=str(exc))

    def flush(self) -> None:
        """Flush pending events to Langfuse (call on shutdown)."""
        if self._client:
            try:
                self._client.flush()
            except Exception:
                pass

    # ── Generation logging ────────────────────────────────────────────────────

    def log_generation(
        self,
        agent_name: str,
        model: str,
        input_messages: list[dict[str, Any]],
        output: str,
        usage: dict[str, Any],
        cost_usd: float,
        latency_s: float,
    ) -> None:
        """Record one LLM call as a generation span on the active trace."""
        trace = _active_trace.get()
        if not self._client or not trace:
            return
        try:
            input_tokens = usage.get("input_tokens", usage.get("prompt_tokens", 0))
            output_tokens = usage.get("output_tokens", usage.get("completion_tokens", 0))
            generation = trace.start_observation(
                name=agent_name,
                as_type="generation",
                model=model,
                input=input_messages,
                output=output,
                usage_details={"input": input_tokens, "output": output_tokens},
                metadata={"cost_usd": cost_usd, "latency_s": round(latency_s, 3)},
            )
            generation.end()
        except Exception as exc:
            logger.warning("langfuse_generation_error", error=str(exc))
