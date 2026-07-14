"""Fail-closed execution backends for generated code."""

from src.execution.docker import ContainerExecutionConfig, DockerCommandExecutor
from src.execution.models import CommandExecutionResult
from src.execution.control import ExecutionRecord, ExecutionState
from src.execution.checkpoints import checkpoint_dsn, open_checkpointer

__all__ = [
    "CommandExecutionResult", "ContainerExecutionConfig", "DockerCommandExecutor",
    "ExecutionRecord", "ExecutionState",
    "checkpoint_dsn", "open_checkpointer",
]
