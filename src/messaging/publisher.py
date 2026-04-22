"""RabbitMQ message publisher.

Pattern: CQRS write path — commands go through the message bus.
Messages are persistent (delivery_mode=2) so they survive broker restarts.
"""

from __future__ import annotations

import json
from typing import Any

import structlog

from src.core.models import AgentMessage, AgentType
from src.messaging.schemas import AGENT_EXCHANGE, routing_key

logger = structlog.get_logger(__name__)


class MessagePublisher:
    """Publishes AgentMessages to RabbitMQ via a topic exchange."""

    def __init__(self, rabbitmq_url: str) -> None:
        self._url = rabbitmq_url
        self._connection: Any = None
        self._channel: Any = None

    async def connect(self) -> None:
        """Establish connection and declare the topic exchange."""
        import aio_pika
        self._connection = await aio_pika.connect_robust(self._url)
        self._channel = await self._connection.channel()
        await self._channel.declare_exchange(
            AGENT_EXCHANGE,
            aio_pika.ExchangeType.TOPIC,
            durable=True,
        )
        logger.info("publisher_connected", exchange=AGENT_EXCHANGE)

    async def close(self) -> None:
        if self._connection:
            await self._connection.close()

    async def publish(self, target_agent: AgentType, message: AgentMessage) -> None:
        """Publish *message* to the agent's queue via the topic exchange.

        Messages are persistent (delivery_mode=2).
        """
        if self._channel is None:
            await self.connect()

        import aio_pika
        body = json.dumps(message.model_dump(mode="json")).encode()
        rk = routing_key(target_agent)

        await self._channel.default_exchange.publish(
            aio_pika.Message(
                body=body,
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                content_type="application/json",
            ),
            routing_key=rk,
        )
        logger.info(
            "message_published",
            target=target_agent.value,
            routing_key=rk,
            message_id=str(message.message_id),
        )
