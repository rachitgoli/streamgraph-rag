"""Stream processor: apply raw-events to the graph, one message at a time.

Delivery semantics
==================

Kafka gives **at-least-once** delivery here: an offset is committed only after
the work for that message is durable, so a message can be delivered again but
is never skipped. The database write is **idempotent**: the dedup ledger
(`processed_events`), the entity upserts and the edge insert share one
transaction, keyed by `event_id`. At-least-once delivery plus an idempotent
upsert gives **effectively-once state**: the graph looks as if every event was
applied exactly once, although messages may be handled more than once.

For each message:

1. Parse. Unreadable messages go to the dead-letter topic.
2. BEGIN. Claim `event_id` in the ledger. Already there: duplicate, no-op.
3. If the event is behind the watermark: ROLLBACK and dead-letter it.
4. Write the event's entities, edges and facts (mappings.py), re-embed any
   description they changed (describe.py), advance the watermark. COMMIT.
5. Commit the Kafka offset.

Embedding happens inside the transaction, so a vector never describes state
that was rolled back, and a redelivered event embeds nothing. The price is
throughput: model time is spent while row locks are held.

Crashes
-------

* Before the DB commit: the transaction rolls back and the offset was not
  committed. The message is redelivered and applied normally.
* **Between the DB commit and the offset commit**: the graph has the event but
  Kafka does not know it was handled, so it is redelivered. The claim in step 2
  finds it in the ledger, nothing is written, and the offset is committed.
  (Unique keys on edges and facts are a second guard against duplicates.)
* After publishing a dead letter, before the offset commit: the message is
  redelivered and published again. "Effectively-once" describes the database
  only; the dead-letter topic is at-least-once, so its readers must dedupe by
  event_id.

Watermark
---------

An event is late when its event_time is more than `allowed_lateness` older than
the newest event_time applied from the same partition. The watermark is stored
in Postgres and advanced in the same transaction as the edge, so it survives
restarts. Step 2 comes before step 3 on purpose: a replayed event may be far
behind the watermark by now, and it must count as a duplicate, not as late.

Late events never enter the ledger or the graph, so they can be replayed from
the dead-letter topic later.

Errors such as a lost database connection are not caught. The process exits
with the offset uncommitted, and the message is redelivered on restart.
"""
from __future__ import annotations

import logging
import time
from collections import Counter
from contextlib import AbstractContextManager
from datetime import datetime, timedelta
from typing import Protocol

from src.embeddings import Embedder
from src.processor.describe import refresh_embeddings
from src.processor.mappings import apply_event, validate
from src.schema import Event

log = logging.getLogger("processor")

DEFAULT_LATENESS = timedelta(minutes=5)


class RejectedByStore(Exception):
    """The database refused this event's data. Retrying cannot help."""


class Transaction(Protocol):
    def claim(self, event_id: str) -> bool:
        """Record event_id in the ledger. False if it was already there."""

    def watermark(self, topic: str, partition: int) -> datetime | None:
        """Newest event_time applied from this partition."""

    def upsert_entity(self, entity_id: str, entity_type: str, name: str, seen_at: datetime) -> None: ...

    def link(self, src: str, dst: str, relation: str, event_id: str, valid_from: datetime) -> None:
        """Add an edge unless an open one already joins src and dst."""

    def end_edges(self, dst: str, relation: str, at: datetime) -> None:
        """Close the open edges of this relation that point at dst."""

    def set_owners(self, property_id: str, owner_ids: list[str], event_id: str, at: datetime) -> None:
        """Make owner_ids the owners from `at`, closing the previous OWNS edges."""

    def add_fact(self, entity_id: str, attribute: str, value, event_id: str, at: datetime, once: bool) -> None:
        """Record an attribute value; with `once`, only if that value is new."""

    def advance_watermark(self, topic: str, partition: int, event_time: datetime) -> None: ...

    # The rest are used only when the processor has an embedder.

    def property_summary(self, property_id: str) -> dict: ...

    def neighborhood_summary(self, neighborhood_id: str) -> dict: ...

    def embedded_description(self, entity_id: str) -> str | None:
        """The text behind the stored vector, or None if there is no vector."""

    def save_embedding(self, entity_id: str, description: str, vector: list[float]) -> None: ...

    def unembedded(self, limit: int) -> list[tuple[str, str]]:
        """(id, type) of entities that should have a vector and do not."""


class Store(Protocol):
    def transaction(self) -> AbstractContextManager[Transaction]:
        """Commit on normal exit, roll back on any exception."""


class DeadLetterSink(Protocol):
    def send(self, msg, reason: str, detail: str) -> None:
        """Return only once the dead letter is durably stored."""


class _Late(Exception):
    """Raised inside the transaction so that the ledger claim is rolled back."""


def parse(raw: bytes | None) -> Event:
    """Decode and validate a message. Raises ValueError, KeyError or TypeError."""
    if raw is None:
        raise ValueError("empty message")
    event = Event.from_json(raw)
    validate(event)
    return event


class Processor:
    def __init__(
        self,
        consumer,
        store: Store,
        dead_letters: DeadLetterSink,
        allowed_lateness: timedelta = DEFAULT_LATENESS,
        embedder: Embedder | None = None,  # None: graph only, no vectors
    ) -> None:
        self.consumer = consumer
        self.store = store
        self.dead_letters = dead_letters
        self.allowed_lateness = allowed_lateness
        self.embedder = embedder
        self.stats: Counter[str] = Counter()

    def handle(self, msg) -> str:
        """Process one message, then commit its offset. Returns the outcome."""
        outcome = self._process(msg)
        # Reached only if the DB transaction (or the dead letter) succeeded.
        self.consumer.commit(message=msg, asynchronous=False)
        self.stats[outcome] += 1
        return outcome

    def run(self, idle_exit: float | None = None) -> None:
        """Poll forever, or until no message arrives for `idle_exit` seconds."""
        last_message = last_log = time.monotonic()
        logged = 0
        while True:
            msg = self.consumer.poll(1.0)
            now = time.monotonic()
            if msg is None:
                if idle_exit is not None and now - last_message >= idle_exit:
                    return
            elif msg.error():
                if msg.error().fatal():
                    raise RuntimeError(f"consumer failed: {msg.error()}")
                log.warning("consumer error: %s", msg.error())
            else:
                self.handle(msg)
                last_message = time.monotonic()
            if now - last_log >= 5 and sum(self.stats.values()) != logged:
                logged, last_log = sum(self.stats.values()), now
                log.info("totals: %s", dict(self.stats))

    def _process(self, msg) -> str:
        try:
            event = parse(msg.value())
        except (ValueError, KeyError, TypeError) as exc:
            return self._dead_letter(msg, "invalid", f"{type(exc).__name__}: {exc}")
        try:
            return "applied" if self._apply(event, msg.topic(), msg.partition()) else "duplicate"
        except _Late as late:
            return self._dead_letter(msg, "late", str(late))
        except RejectedByStore as exc:
            return self._dead_letter(msg, "rejected", str(exc))

    def _apply(self, event: Event, topic: str, partition: int) -> bool:
        with self.store.transaction() as tx:
            if not tx.claim(event.event_id):
                return False
            newest = tx.watermark(topic, partition)
            if newest is not None and newest - event.event_time > self.allowed_lateness:
                raise _Late(
                    f"event_time {event.event_time.isoformat()} is more than "
                    f"{self.allowed_lateness.total_seconds():g}s behind {newest.isoformat()}"
                )
            apply_event(tx, event)
            if self.embedder is not None:
                refresh_embeddings(tx, event, self.embedder)
            tx.advance_watermark(topic, partition, event.event_time)
        return True

    def _dead_letter(self, msg, reason: str, detail: str) -> str:
        self.dead_letters.send(msg, reason, detail)
        log.debug("dead-lettered offset %s as %s: %s", msg.offset(), reason, detail)
        return reason
