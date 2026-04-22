"""WebSocket endpoint for real-time agent status streaming via Redis Pub/Sub."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import UUID

import structlog
from fastapi import WebSocket, WebSocketDisconnect

logger = structlog.get_logger(__name__)

_PUBSUB_PREFIX = "ws:task:"
_WS_TIMEOUT = 300  # 5 minutes max connection


def task_channel(task_id: str) -> str:
    return f"{_PUBSUB_PREFIX}{task_id}"


async def publish_event(redis: Any, task_id: str, event: dict) -> None:
    """Publish a task event to its Redis Pub/Sub channel."""
    try:
        await redis.publish(task_channel(task_id), json.dumps(event))
    except Exception as exc:
        logger.warning("ws_publish_error", task_id=task_id, error=str(exc))


async def websocket_task_handler(websocket: WebSocket, task_id: str, redis_url: str) -> None:
    """Handle a WebSocket connection for a task, streaming agent status events.

    Subscribes to the Redis Pub/Sub channel for the task and forwards all
    messages to the connected WebSocket client.
    """
    await websocket.accept()
    logger.info("ws_connected", task_id=task_id)

    try:
        import redis.asyncio as aioredis
        redis_client = await aioredis.from_url(redis_url, decode_responses=True)
        pubsub = redis_client.pubsub()
        await pubsub.subscribe(task_channel(task_id))

        async def _forward_messages() -> None:
            async for message in pubsub.listen():
                if message["type"] == "message":
                    try:
                        data = json.loads(message["data"])
                        await websocket.send_json(data)
                        # Close cleanly when the task reaches a terminal state
                        if data.get("status") in ("completed", "failed", "blocked"):
                            break
                    except Exception as exc:
                        logger.warning("ws_send_error", error=str(exc))
                        break

        await asyncio.wait_for(_forward_messages(), timeout=_WS_TIMEOUT)

    except WebSocketDisconnect:
        logger.info("ws_disconnected", task_id=task_id)
    except asyncio.TimeoutError:
        logger.info("ws_timeout", task_id=task_id)
        await websocket.close(code=1000, reason="Session timeout")
    except Exception as exc:
        logger.error("ws_error", task_id=task_id, error=str(exc))
        try:
            await websocket.close(code=1011, reason="Internal error")
        except Exception:
            pass
    finally:
        try:
            await pubsub.unsubscribe(task_channel(task_id))
            await redis_client.aclose()
        except Exception:
            pass
        logger.info("ws_closed", task_id=task_id)
