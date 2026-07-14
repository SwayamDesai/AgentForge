"""Core package — shared models, configuration, and LLM abstraction layer."""

from src.core.config import Settings
from src.core.models import (
    AgentType,
    CodeOutput,
    LLMResponse,
    RAGContext,
    ReviewComment,
    ReviewResult,
    SecurityFinding,
    SecurityReport,
    Severity,
    Task,
    TaskStatus,
    ToolCall,
    ToolResult,
)

__all__ = [
    "AgentType",
    "CodeOutput",
    "LLMProvider",
    "LLMResponse",
    "RAGContext",
    "ReviewComment",
    "ReviewResult",
    "SecurityFinding",
    "SecurityReport",
    "Settings",
    "Severity",
    "Task",
    "TaskStatus",
    "ToolCall",
    "ToolResult",
]


def __getattr__(name: str):
    """Keep the public LLMProvider export without an eager cache/import cycle."""
    if name == "LLMProvider":
        from src.core.llm import LLMProvider
        return LLMProvider
    raise AttributeError(name)
