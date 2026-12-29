"""Run the stream processor against Redpanda and Postgres.

    python -m src.processor.main                  # run until Ctrl-C
    python -m src.processor.main --idle-exit 15   # drain the topic, then exit
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from datetime import timedelta

from src.config import DEFAULT_DATABASE_URL, database_url
from src.embeddings import MiniLM
from src.processor.describe import backfill
from src.processor.processor import DEFAULT_LATENESS, Processor
from src.processor.store import LegacyData, PostgresStore


class KafkaDeadLetters:
    """Publishes the original bytes, with the reason and origin as headers."""

    def __init__(self, producer, topic: str) -> None:
        self.producer = producer
        self.topic = topic

    def send(self, msg, reason: str, detail: str) -> None:
        errors: list[str] = []

        def on_delivery(err, _msg) -> None:
            if err is not None:
                errors.append(str(err))

        self.producer.produce(
            self.topic,
            key=msg.key(),
            value=msg.value(),
            headers=[
                ("reason", reason),
                ("detail", detail),
                ("source_topic", msg.topic()),
                ("source_partition", str(msg.partition())),
                ("source_offset", str(msg.offset())),
            ],
            on_delivery=on_delivery,
        )
        # Wait for the broker: the source offset is committed right after this.
        undelivered = self.producer.flush(10)
        if errors or undelivered:
            raise RuntimeError(f"dead letter not delivered: {errors or 'timed out'}")


def ensure_topics(bootstrap: str, topics: list[str]) -> None:
    from confluent_kafka import KafkaError, KafkaException
    from confluent_kafka.admin import AdminClient, NewTopic

    admin = AdminClient({"bootstrap.servers": bootstrap})
    futures = admin.create_topics([NewTopic(t, num_partitions=1, replication_factor=1) for t in topics])
    for future in futures.values():
        try:
            future.result(timeout=15)
        except KafkaException as exc:
            if exc.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply events to the knowledge graph.")
    parser.add_argument("--topic", default="raw-events")
    parser.add_argument("--dlq-topic", default="raw-events.dlq")
    parser.add_argument("--group", default="streamgraph-processor")
    parser.add_argument("--bootstrap", default=os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092"))
    parser.add_argument("--database-url", default=database_url())
    parser.add_argument(
        "--allowed-lateness", type=float, default=DEFAULT_LATENESS.total_seconds(),
        help="seconds an event may trail the newest one before it is dead-lettered",
    )
    parser.add_argument("--idle-exit", type=float, help="exit after this many seconds without messages")
    return parser.parse_args(argv)


def _interrupt(_signum, _frame) -> None:
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    from confluent_kafka import Consumer, Producer

    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, _interrupt)

    store = PostgresStore.connect(args.database_url)
    try:
        store.ensure_schema()
    except LegacyData as exc:
        logging.error("%s", exc)
        return 1
    embedder = MiniLM()
    missing = backfill(store, embedder)
    if missing:
        logging.info("embedded %d entities that had no vector", missing)
    ensure_topics(args.bootstrap, [args.topic, args.dlq_topic])
    consumer = Consumer({
        "bootstrap.servers": args.bootstrap,
        "group.id": args.group,
        "enable.auto.commit": False,  # committed by hand, after the DB transaction
        "auto.offset.reset": "earliest",
        # A killed processor's partitions are reassigned after this long.
        "session.timeout.ms": 10_000,
    })
    dead_letters = KafkaDeadLetters(Producer({"bootstrap.servers": args.bootstrap}), args.dlq_topic)
    lateness = timedelta(seconds=args.allowed_lateness)
    processor = Processor(consumer, store, dead_letters, lateness, embedder=embedder)
    consumer.subscribe([args.topic])
    logging.info("consuming %s, dead letters go to %s", args.topic, args.dlq_topic)
    try:
        processor.run(idle_exit=args.idle_exit)
    except KeyboardInterrupt:
        logging.info("stopping")
    finally:
        consumer.close()
        store.conn.close()
        logging.info("totals: %s", dict(processor.stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
