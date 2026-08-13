"""Base agent class implementing the core agent loop with tool calling."""

from __future__ import annotations

from typing import Any
import hashlib
import json

import structlog

from src.core.models import AgentType, LLMResponse, RAGContext, Task, ToolResult
from src.core.model_routing import ModelRole
from src.core.llm import LLMProvider
from src.rag.retriever import RAGRetriever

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
        tool_registry: Any,  # Tool provider protocol (registry or task-scoped MCP)
        rag_retriever: RAGRetriever,
        model_preference: str = "local",
        max_tool_iterations: int | None = None,
    ) -> None:
        self.agent_type = agent_type
        self.llm = llm_provider
        self.tools = tool_registry
        self.rag = rag_retriever
        self.model_preference = model_preference
        self.logger = structlog.get_logger().bind(agent=agent_type.value)
        self.total_cost: float = 0.0
        # Configurable rather than fixed: the implementer benefits from a deeper
        # loop than a step that only needs to read and answer.
        self.max_tool_iterations: int = max_tool_iterations or 20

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

    async def run(
        self,
        task: Task,
        tools: Any = None,
        conversation: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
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

        *conversation* continues a previous run of this agent instead of starting
        over.  A repair that restarts from an empty context makes the model
        rediscover the repository every attempt; continuing lets it build on what
        it already established and react to the new failure only.  The returned
        ``conversation`` is bounded so it stays checkpointable.
        """
        effective_tools = tools if tools is not None else self.tools
        self.logger.info("agent_started", task_id=str(task.task_id))

        try:
            if conversation:
                # Continuing: the history already holds the brief and the context
                # retrieval would re-add, so neither is rebuilt.
                messages = _continued_messages(conversation, task)
            else:
                agentforge = task.metadata.get("_agentforge", {})
                if agentforge.get("workspace_mode") == "repository":
                    selection = agentforge.get("repository", {})
                    rag_context = await self.rag.retrieve(
                        task.description,
                        repository_id=selection.get("repository_id"),
                        revision=selection.get("base_revision"),
                    )
                else:
                    rag_context = await self.rag.retrieve(task.description)
                messages = self._build_messages(task, rag_context)

            # 3. Tool schemas scoped to this agent
            tool_schemas = effective_tools.get_schemas(self.available_tools)

            # 4. Agent loop
            iterations = 0
            repeated_denials: dict[str, int] = {}
            while iterations < self.max_tool_iterations:
                iterations += 1
                self.logger.debug(
                    "llm_call",
                    iteration=iterations,
                    message_count=len(messages),
                )

                response: LLMResponse = await self.llm.generate(
                    messages,
                    tool_schemas,
                    self.model_preference,
                    span_name=self.agent_type.value,
                    role=self._model_role(task),
                    task_id=str(task.task_id),
                    repository_id=(
                        task.metadata.get("_agentforge", {})
                        .get("repository", {})
                        .get("repository_id")
                    ),
                    revision=(
                        task.metadata.get("_agentforge", {})
                        .get("repository", {})
                        .get("base_revision")
                    ),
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
                    final = self._append_final_answer(messages, response)
                    return {
                        **self._parse_output(response.content),
                        "conversation": _bounded_conversation(final),
                    }

                # Execute every tool call the LLM requested
                tool_results: list[ToolResult] = []
                for tool_call in response.tool_calls:
                    self.logger.info(
                        "tool_call",
                        tool=tool_call.tool_name,
                        argument_names=sorted(tool_call.arguments),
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
                    governance = result.metadata.get("governance", {})
                    if governance.get("error_code") in {
                        "unauthorized", "invalid_arguments", "policy_denied",
                        "approval_required", "secret_detected",
                    }:
                        safe_args = {
                            key: value for key, value in tool_call.arguments.items()
                            if key != "idempotency_key"
                        }
                        identity = hashlib.sha256(
                            json.dumps(
                                [tool_call.tool_name, safe_args], sort_keys=True,
                                separators=(",", ":"), default=str,
                            ).encode()
                        ).hexdigest()
                        repeated_denials[identity] = repeated_denials.get(identity, 0) + 1
                        if repeated_denials[identity] >= 2:
                            self.logger.warning(
                                "repeated_policy_denial_stopped",
                                tool=tool_call.tool_name,
                                task_id=str(task.task_id),
                            )
                            return {
                                "error": "Agent repeated the same policy-denied action",
                                "agent": self.agent_type.value,
                                "iterations": iterations,
                                "conversation": _bounded_conversation(messages),
                            }

                # Append assistant + tool results to the conversation
                messages = self._append_tool_interaction(
                    messages, response, tool_results
                )

            # Exhausted iterations without a final answer
            self.logger.warning("max_iterations_reached", task_id=str(task.task_id))
            return {
                "error": "Max tool iterations reached",
                "iterations": iterations,
                "conversation": _bounded_conversation(messages),
            }

        except Exception as exc:
            self.logger.error(
                "agent_error",
                task_id=str(task.task_id),
                error=str(exc),
                exc_info=True,
            )
            return {"error": str(exc)}

    @staticmethod
    def _append_final_answer(
        messages: list[dict[str, Any]], response: LLMResponse
    ) -> list[dict[str, Any]]:
        return [*messages, {"role": "assistant", "content": response.content}]

    def _model_role(self, task: Task) -> ModelRole:
        if self.agent_type == AgentType.CODING:
            return (
                ModelRole.REPAIR
                if task.metadata.get("is_retry")
                else ModelRole.CODING
            )
        return {
            AgentType.REVIEW: ModelRole.REVIEW,
            AgentType.SECURITY: ModelRole.SECURITY,
            AgentType.DOCUMENTATION: ModelRole.SUMMARIZATION,
            # Authoring an acceptance test is writing code, so it routes to the
            # coding model rather than to the general one.
            AgentType.TESTING: ModelRole.CODING,
            # Ranking candidate files is a cheap read-only classification, so it
            # uses the small model and is cacheable per repository revision.
            AgentType.ORCHESTRATOR: ModelRole.CLASSIFICATION,
        }.get(self.agent_type, ModelRole.GENERAL)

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

        # Legacy episodic context remains accepted for older callers.
        episodic_context = (
            task.metadata.get("episodic_context", "") if task.metadata else ""
        )
        if episodic_context:
            user_content_parts.append(episodic_context)

        memory_context = (
            task.metadata.get("memory_context", "") if task.metadata else ""
        )
        if memory_context:
            user_content_parts.append(memory_context)

        repository_summary = (
            task.metadata.get("_agentforge", {}).get("repository_summary")
            if task.metadata
            else None
        )
        if repository_summary:
            import json

            user_content_parts.append(
                "## Deterministic Repository Map\n"
                + json.dumps(repository_summary, indent=2)[:12_000]
            )

        if context_block:
            user_content_parts.append("## Existing Code Context\n" + context_block)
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
        if rag_context.hits:
            for hit in rag_context.hits:
                location = f"{hit.file_path}:{hit.start_line}-{hit.end_line}"
                symbol = f" [{hit.symbol}]" if hit.symbol else ""
                header = f"### {location}{symbol} (relevance: {hit.rerank_score:.3f})"
                sections.append(f"{header}\n```\n{hit.text}\n```")
            return "\n\n".join(sections)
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
            assistant_content.append(
                {
                    "type": "tool_use",
                    "id": f"toolu_{i:02d}",
                    "name": tc.tool_name,
                    "input": tc.arguments,
                }
            )
        messages.append({"role": "assistant", "content": assistant_content})

        # -- user turn: one tool_result block per result --
        result_content: list[dict[str, Any]] = []
        for i, (tc, tr) in enumerate(zip(response.tool_calls, tool_results)):
            raw_out = tr.output if hasattr(tr, "output") else str(tr)
            if isinstance(raw_out, str) and len(raw_out) > _MAX_TOOL_OUTPUT:
                raw_out = (
                    raw_out[:_MAX_TOOL_OUTPUT]
                    + f"\n... [truncated {len(raw_out) - _MAX_TOOL_OUTPUT} chars]"
                )
            result_content.append(
                {
                    "type": "tool_result",
                    "tool_use_id": f"toolu_{i:02d}",
                    "content": str(raw_out) if raw_out is not None else "",
                }
            )
        messages.append({"role": "user", "content": result_content})

        return messages


# A continued conversation is checkpointed, so it must stay bounded in both
# message count and total size.
MAX_CONVERSATION_MESSAGES = 16
MAX_CONVERSATION_CHARS = 60_000


def _is_tool_result_turn(message: dict[str, Any]) -> bool:
    content = message.get("content")
    return isinstance(content, list) and any(
        isinstance(block, dict) and block.get("type") == "tool_result"
        for block in content
    )


def _drop_orphan_tool_results(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop leading tool results that lost the assistant turn they answer.

    A tool_result block without its preceding tool_use is rejected outright by
    Claude and by every OpenAI-compatible endpoint, so a carried history must
    only ever start at an exchange boundary.
    """
    index = 0
    while index < len(messages) and _is_tool_result_turn(messages[index]):
        index += 1
    return messages[index:]


def _bounded_conversation(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep the system turn and the original brief, plus recent whole exchanges.

    The brief is pinned because it is the only statement of what is being built:
    evicting it would leave a repair turn asking the model to fix something it can
    no longer see the goal of.
    """
    if not messages:
        return []
    head = messages[:1] if messages[0].get("role") == "system" else []
    brief = messages[len(head) : len(head) + 1]
    rest = messages[len(head) + len(brief) :]
    kept = _drop_orphan_tool_results(rest[-MAX_CONVERSATION_MESSAGES:])
    while kept and (
        len(json.dumps(head + brief + kept, default=str)) > MAX_CONVERSATION_CHARS
    ):
        kept = _drop_orphan_tool_results(kept[1:])
    return head + brief + kept


def _continued_messages(
    conversation: list[dict[str, Any]], task: Task
) -> list[dict[str, Any]]:
    """Resume a bounded conversation with the new instruction as the next turn."""
    return [
        *_bounded_conversation(conversation),
        {"role": "user", "content": task.description},
    ]
