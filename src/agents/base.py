"""Base agent class implementing the core agent loop with tool calling."""

from __future__ import annotations

from typing import Any

import structlog

from src.core.models import AgentType, LLMResponse, RAGContext, Task, ToolResult
from src.core.llm import LLMProvider
from src.rag.retriever import RAGRetriever

# ToolRegistry and MCPClientManager are both accepted (duck-typed).
# Import ToolRegistry for backward compatibility; MCPClientManager is optional.
try:
    from src.tools.registry import ToolRegistry as _ToolRegistry
except ImportError:
    _ToolRegistry = object  # type: ignore[misc,assignment]


class BaseAgent:
    """Base class for all agents. Implements the core agent loop with tool calling.

    Accepts either a ToolRegistry or an MCPClientManager as *tool_registry* —
    both implement the same duck-type interface:
        get_tool_names() -> list[str]
        get_schemas(names) -> list[dict]
        execute(name, args) -> ToolResult
    """

    def __init__(
        self,
        agent_type: AgentType,
        llm_provider: LLMProvider,
        tool_registry: Any,   # ToolRegistry | MCPClientManager
        rag_retriever: RAGRetriever,
        model_preference: str = "local",
    ) -> None:
        self.agent_type = agent_type
        self.llm = llm_provider
        self.tools = tool_registry
        self.rag = rag_retriever
        self.model_preference = model_preference
        self.logger = structlog.get_logger().bind(agent=agent_type.value)
        self.total_cost: float = 0.0
        self.max_tool_iterations: int = 20

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    @property
    def system_prompt(self) -> str:
        """Override in subclasses to define the agent persona."""
        raise NotImplementedError("Subclasses must define system_prompt")

    @property
    def available_tools(self) -> list[str]:
        """Override to restrict which tools this agent can use."""
        return self.tools.get_tool_names()

    def _parse_output(self, content: str) -> dict[str, Any]:
        """Override in subclasses to parse agent-specific output."""
        return {"raw_output": content}

    # ------------------------------------------------------------------
    # Core agent loop
    # ------------------------------------------------------------------

    async def run(self, task: Task, tools: Any = None) -> dict[str, Any]:
        """Execute the agent loop.

        1. Retrieve RAG context for the task.
        2. Build the initial message list (system + RAG + task).
        3. Call the LLM.
        4. If the LLM returns tool calls, execute them, append results, and
           loop back to step 3.
        5. When the LLM returns a plain text response (no tool calls), parse
           it and return the structured output.

        *tools* optionally overrides ``self.tools`` for this call, enabling
        per-task workspace isolation without reconstructing agents.
        """
        effective_tools = tools if tools is not None else self.tools
        self.logger.info("agent_started", task_id=str(task.task_id))

        try:
            # 1. RAG context
            rag_context = await self.rag.retrieve(task.description)

            # 2. Initial messages
            messages = self._build_messages(task, rag_context)

            # 3. Tool schemas scoped to this agent
            tool_schemas = effective_tools.get_schemas(self.available_tools)

            # 4. Agent loop
            iterations = 0
            while iterations < self.max_tool_iterations:
                iterations += 1
                self.logger.debug(
                    "llm_call",
                    iteration=iterations,
                    message_count=len(messages),
                )

                response: LLMResponse = await self.llm.generate(
                    messages, tool_schemas, self.model_preference,
                    span_name=self.agent_type.value,
                )
                self.total_cost += response.cost_usd

                # No tool calls -> final answer
                if not response.tool_calls:
                    self.logger.info(
                        "agent_completed",
                        task_id=str(task.task_id),
                        cost=self.total_cost,
                        iterations=iterations,
                    )
                    return self._parse_output(response.content)

                # Execute every tool call the LLM requested
                tool_results: list[ToolResult] = []
                for tool_call in response.tool_calls:
                    self.logger.info(
                        "tool_call",
                        tool=tool_call.tool_name,
                        args=tool_call.arguments,
                    )
                    result = await effective_tools.execute(
                        tool_call.tool_name, tool_call.arguments
                    )
                    self.logger.info(
                        "tool_result",
                        tool=tool_call.tool_name,
                        success=result.success,
                    )
                    tool_results.append(result)

                # Append assistant + tool results to the conversation
                messages = self._append_tool_interaction(
                    messages, response, tool_results
                )

            # Exhausted iterations without a final answer
            self.logger.warning(
                "max_iterations_reached", task_id=str(task.task_id)
            )
            return {"error": "Max tool iterations reached", "iterations": iterations}

        except Exception as exc:
            self.logger.error(
                "agent_error",
                task_id=str(task.task_id),
                error=str(exc),
                exc_info=True,
            )
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    # Message helpers
    # ------------------------------------------------------------------

    def _build_messages(
        self, task: Task, rag_context: RAGContext
    ) -> list[dict[str, Any]]:
        """Build the initial message list for the LLM.

        Returns a list of dicts compatible with both Ollama and Anthropic
        message formats::

            [
                {"role": "system",    "content": "<persona>"},
                {"role": "user",      "content": "<task + context>"},
            ]
        """
        # Format RAG context into a readable block
        context_block = self._format_rag_context(rag_context)

        user_content_parts: list[str] = []

        # Episodic memory — inject past experiences if available
        episodic_context = task.metadata.get("episodic_context", "") if task.metadata else ""
        if episodic_context:
            user_content_parts.append(episodic_context)

        if context_block:
            user_content_parts.append(
                "## Existing Code Context\n" + context_block
            )
        user_content_parts.append(f"## Task\n{task.description}")

        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "\n\n".join(user_content_parts)},
        ]

    @staticmethod
    def _format_rag_context(rag_context: RAGContext) -> str:
        """Turn RAG chunks into a human-readable context block."""
        if not rag_context.chunks:
            return ""

        sections: list[str] = []
        for chunk, source, score in zip(
            rag_context.chunks, rag_context.sources, rag_context.scores
        ):
            header = f"### {source} (relevance: {score:.2f})"
            sections.append(f"{header}\n```\n{chunk}\n```")
        return "\n\n".join(sections)

    @staticmethod
    def _append_tool_interaction(
        messages: list[dict[str, Any]],
        response: LLMResponse,
        tool_results: list[ToolResult],
    ) -> list[dict[str, Any]]:
        """Append the assistant's tool-calling turn and the tool results.

        Uses Claude's native content-block format so the Anthropic API
        receives proper ``tool_use`` / ``tool_result`` blocks.
        ``_generate_ollama`` flattens these back to plain strings before
        sending to Ollama.
        """
        messages = list(messages)  # shallow copy

        _MAX_TOOL_OUTPUT = 6000  # chars — prevents huge file reads bloating context

        # -- assistant turn: text block (if any) + one tool_use block per call --
        assistant_content: list[dict[str, Any]] = []
        if response.content:
            assistant_content.append({"type": "text", "text": response.content})
        for i, tc in enumerate(response.tool_calls):
            assistant_content.append({
                "type": "tool_use",
                "id": f"toolu_{i:02d}",
                "name": tc.tool_name,
                "input": tc.arguments,
            })
        messages.append({"role": "assistant", "content": assistant_content})

        # -- user turn: one tool_result block per result --
        result_content: list[dict[str, Any]] = []
        for i, (tc, tr) in enumerate(zip(response.tool_calls, tool_results)):
            raw_out = tr.output if hasattr(tr, "output") else str(tr)
            if isinstance(raw_out, str) and len(raw_out) > _MAX_TOOL_OUTPUT:
                raw_out = raw_out[:_MAX_TOOL_OUTPUT] + f"\n... [truncated {len(raw_out) - _MAX_TOOL_OUTPUT} chars]"
            result_content.append({
                "type": "tool_result",
                "tool_use_id": f"toolu_{i:02d}",
                "content": str(raw_out) if raw_out is not None else "",
            })
        messages.append({"role": "user", "content": result_content})

        return messages
