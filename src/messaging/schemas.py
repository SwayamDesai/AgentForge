"""Message schemas for the RabbitMQ agent bus."""

from __future__ import annotations

from src.core.models import AgentMessage, AgentType, MessageType

# Topic exchange used by all agent queues
AGENT_EXCHANGE = "agent_exchange"

# Dead-letter exchange for failed messages
DLQ_EXCHANGE = "agent_dlq_exchange"

# Routing key template: agent.<agent_type>
def routing_key(agent_type: AgentType) -> str:
    return f"agent.{agent_type.value}"

# Queue name per agent type
def queue_name(agent_type: AgentType) -> str:
    return f"queue.{agent_type.value}"

# Dead-letter queue name
def dlq_name(agent_type: AgentType) -> str:
    return f"dlq.{agent_type.value}"

__all__ = [
    "AGENT_EXCHANGE",
    "DLQ_EXCHANGE",
    "AgentMessage",
    "AgentType",
    "MessageType",
    "queue_name",
    "dlq_name",
    "routing_key",
]
