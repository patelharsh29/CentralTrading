"""Event bus: how ingestion, scoring and trading workers talk to each other.

Topics (payloads are small JSON dicts, never full datasets):

    market.bars     {"symbol", "timeframe", "count", "end"}   new bars stored
    news.articles   {"article_ids": [...], "tickers": [...]}  new articles stored
    news.scored     {"article_ids": [...], "scorer"}          sentiment written

Three interchangeable transports behind one interface:

* ``memory`` - synchronous, in-process. Dev and tests: zero setup.
* ``redis``  - Redis Streams with consumer groups. Durable, at-least-once,
               and already part of the stack (Redis is our cache too).
* ``kafka``  - for production-scale fan-out (MSK on AWS). Optional
               dependency: ``pip install central-trading[kafka]``.

Consumers must be idempotent (all our writes are upserts), because every
durable transport here is at-least-once.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from collections.abc import Callable
from functools import lru_cache

from .config import Settings, get_settings
from .providers import ProviderNotConfiguredError, ProviderRegistry

log = logging.getLogger(__name__)
Handler = Callable[[dict], None]


class EventBus(ABC):
    @abstractmethod
    def publish(self, topic: str, payload: dict) -> None: ...

    @abstractmethod
    def consume(self, topic: str, group: str, handler: Handler, *, block_ms: int = 5000) -> None:
        """Block forever, delivering messages for ``topic`` to ``handler``."""


event_bus_registry: ProviderRegistry[EventBus] = ProviderRegistry("event bus")


@event_bus_registry.register("memory")
class InMemoryBus(EventBus):
    def __init__(self, settings: Settings | None = None) -> None:
        self._handlers: dict[str, list[Handler]] = defaultdict(list)
        self.history: deque[tuple[str, dict]] = deque(maxlen=1000)

    def subscribe(self, topic: str, handler: Handler) -> None:
        self._handlers[topic].append(handler)

    def publish(self, topic: str, payload: dict) -> None:
        self.history.append((topic, payload))
        for handler in self._handlers.get(topic, []):
            try:
                handler(payload)
            except Exception:  # one bad consumer must not break the producer
                log.exception("handler for %s failed", topic)

    def consume(self, topic: str, group: str, handler: Handler, *, block_ms: int = 5000) -> None:
        self.subscribe(topic, handler)


@event_bus_registry.register("redis")
class RedisStreamsBus(EventBus):
    def __init__(self, settings: Settings) -> None:
        if not settings.redis_url:
            raise ProviderNotConfiguredError("EVENT_BUS=redis requires REDIS_URL")
        import redis

        self._r = redis.Redis.from_url(settings.redis_url, decode_responses=True)

    def publish(self, topic: str, payload: dict) -> None:
        # Cap stream length so an idle consumer can't grow Redis unboundedly.
        self._r.xadd(topic, {"data": json.dumps(payload)}, maxlen=100_000, approximate=True)

    def consume(self, topic: str, group: str, handler: Handler, *, block_ms: int = 5000) -> None:
        import redis

        try:
            self._r.xgroup_create(topic, group, id="0", mkstream=True)
        except redis.ResponseError as exc:  # group already exists
            if "BUSYGROUP" not in str(exc):
                raise
        consumer = f"{group}-worker"
        while True:
            for _stream, messages in self._r.xreadgroup(group, consumer, {topic: ">"}, count=50, block=block_ms) or []:
                for msg_id, fields in messages:
                    handler(json.loads(fields["data"]))
                    self._r.xack(topic, group, msg_id)  # ack only after success


@event_bus_registry.register("kafka")
class KafkaBus(EventBus):
    def __init__(self, settings: Settings) -> None:
        if not settings.kafka_bootstrap_servers:
            raise ProviderNotConfiguredError("EVENT_BUS=kafka requires KAFKA_BOOTSTRAP_SERVERS")
        try:
            from confluent_kafka import Producer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ProviderNotConfiguredError("pip install 'central-trading[kafka]' to use Kafka") from exc
        self._servers = settings.kafka_bootstrap_servers
        self._producer = Producer({"bootstrap.servers": self._servers, "enable.idempotence": True})

    def publish(self, topic: str, payload: dict) -> None:
        self._producer.produce(topic.replace(".", "-"), json.dumps(payload).encode())
        self._producer.poll(0)

    def consume(self, topic: str, group: str, handler: Handler, *, block_ms: int = 5000) -> None:
        from confluent_kafka import Consumer

        consumer = Consumer({
            "bootstrap.servers": self._servers,
            "group.id": group,
            "enable.auto.commit": False,
            "auto.offset.reset": "earliest",
        })
        consumer.subscribe([topic.replace(".", "-")])
        while True:
            msg = consumer.poll(block_ms / 1000)
            if msg is None or msg.error():
                continue
            handler(json.loads(msg.value()))
            consumer.commit(msg)  # commit only after the handler succeeded


@lru_cache
def get_event_bus() -> EventBus:
    settings = get_settings()
    return event_bus_registry.create(settings.event_bus, settings)
