"""RabbitMQ message consumer.

Patterns implemented
--------------------
Backpressure     — prefetch_count=1 means each agent worker handles one task
                   at a time; RabbitMQ queues the rest.
Dead Letter Queue — after max_retries nacks, message is routed to the DLQ
                   for later inspection.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, Awaitable

import structlog

from src.core.models import AgentMessage, AgentType
from src.messaging.schemas import (
    AGENT_EXCHANGE,
    DLQ_EXCHANGE,
    queue_name,
    dlq_name,
    routing_key,
)

logger = structlog.get_logger(__name__)

_MAX_RETRIES = 3  # messages nacked more than this go to DLQ


class MessageConsumer:
    """Consumes messages from an agent queue with backpressure and DLQ support."""

    def __init__(self, rabbitmq_url: str, agent_type: AgentType) -> None:
        self._url = rabbitmq_url
        self._agent_type = agent_type
        self._connection: Any = None
        self._channel: Any = None

    async def connect(self) -> None:
        """Set up exchange, DLQ exchange, and the agent queue."""
        import aio_pika
        self._connection = await aio_pika.connect_robust(self._url)
        self._channel = await self._connection.channel()

        # BACKPRESSURE: process one message at a time
        await self._channel.set_qos(prefetch_count=1)

        # Declare dead-letter exchange
        dlq_exc = await self._channel.declare_exchange(
            DLQ_EXCHANGE, aio_pika.ExchangeType.TOPIC, durable=True
        )

        # Declare DLQ queue
        dlq_q = await self._channel.declare_queue(
            dlq_name(self._agent_type), durable=True
        )
        await dlq_q.bind(dlq_exc, routing_key=routing_key(self._agent_type))

        # Declare main agent exchange
        agent_exc = await self._channel.declare_exchange(
            AGENT_EXCHANGE, aio_pika.ExchangeType.TOPIC, durable=True
        )

        # Declare main queue with DLQ routing on rejection
        main_q = await self._channel.declare_queue(
            queue_name(self._agent_type),
            durable=True,
            arguments={
                "x-dead-letter-exchange": DLQ_EXCHANGE,
                "x-dead-letter-routing-key": routing_key(self._agent_type),
                "x-message-ttl": 60_000,          # 60 s TTL before DLQ
                "x-max-retries": _MAX_RETRIES,
            },
        )
        await main_q.bind(agent_exc, routing_key=routing_key(self._agent_type))

        logger.info(
            "consumer_connected",
            agent=self._agent_type.value,
            queue=queue_name(self._agent_type),
        )

    async def consume(
        self,
        callback: Callable[[AgentMessage], Awaitable[None]],
    ) -> None:
        """Start consuming and call *callback* for each message.

        Auto-ack on success; nack + requeue on failure up to _MAX_RETRIES;
        then route to DLQ.
        """
        if self._channel is None:
            await self.connect()

        q = await self._channel.get_queue(queue_name(self._agent_type))

        async def on_message(msg: Any) -> None:
            retry_count = msg.headers.get("x-retry-count", 0) if msg.headers else 0
            try:
                payload = json.loads(msg.body.decode())
                agent_msg = AgentMessage.model_validate(payload)
                await callback(agent_msg)
                await msg.ack()
                logger.info(
                    "message_processed",
                    agent=self._agent_type.value,
                    message_id=str(agent_msg.message_id),
                )
            except Exception as exc:
                logger.error(
                    "message_processing_error",
                    agent=self._agent_type.value,
                    error=str(exc),
                    retry=retry_count,
                )
                if retry_count < _MAX_RETRIES:
                    await msg.nack(requeue=True)
                else:
                    # Send to DLQ
                    await msg.nack(requeue=False)
                    logger.error(
                        "message_sent_to_dlq",
                        agent=self._agent_type.value,
                        retry=retry_count,
                    )

        await q.consume(on_message)
        logger.info("consumer_started", agent=self._agent_type.value)

        # Block until cancelled
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            pass

    async def close(self) -> None:
        if self._connection:
            await self._connection.close()
