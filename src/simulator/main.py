"""Stream simulated events to Redpanda, or to stdout with --dry-run.

    python -m src.simulator.main --seed 42 --rate 50 --count 5000
    python -m src.simulator.main --dry-run --rate 0 --count 20

The rate only paces delivery; it never changes which events are produced.
Messages are keyed by property id, so one property's events stay in order.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from itertools import islice
from typing import TypeVar

from src.schema import Event
from src.simulator.generator import SimConfig, Simulator

T = TypeVar("T")


def pace(
    items: Iterable[T],
    rate: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[T]:
    """Yield items at `rate` per second (0 = unlimited), without drift."""
    start = clock()
    for i, item in enumerate(items):
        if rate > 0:
            delay = start + i / rate - clock()
            if delay > 0:
                sleep(delay)
        yield item


class StdoutSink:
    def send(self, event: Event) -> None:
        print(event.to_json())

    def close(self) -> None:
        sys.stdout.flush()


class KafkaSink:
    def __init__(self, bootstrap: str, topic: str) -> None:
        from confluent_kafka import Producer  # not needed for --dry-run or tests

        self.topic = topic
        self.error: str | None = None
        self.producer = Producer({
            "bootstrap.servers": bootstrap,
            # Client retries must not add duplicates beyond the simulated ones.
            "enable.idempotence": True,
            "message.timeout.ms": 10_000,
        })

    def _on_delivery(self, err, _msg) -> None:
        if err is not None and self.error is None:
            self.error = str(err)

    def send(self, event: Event) -> None:
        while True:
            try:
                self.producer.produce(
                    self.topic,
                    key=event.property_ref.id,
                    value=event.to_json(),
                    on_delivery=self._on_delivery,
                )
                break
            except BufferError:  # local queue full: let it drain
                self.producer.poll(0.1)
                self._check()
        self.producer.poll(0)
        self._check()

    def close(self) -> None:
        undelivered = self.producer.flush(15)
        self._check()
        if undelivered:
            raise RuntimeError(f"{undelivered} messages were not delivered")

    def _check(self) -> None:
        if self.error:
            raise RuntimeError(f"delivery failed: {self.error}")


def _non_negative(kind: type) -> Callable[[str], float]:
    def parse(raw: str):
        value = kind(raw)
        if value < 0:
            raise argparse.ArgumentTypeError("must be 0 or more")
        return value
    return parse


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = SimConfig()
    parser = argparse.ArgumentParser(description="Stream simulated real estate events.")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--rate", type=_non_negative(float), default=50.0, help="events per second, 0 = unlimited")
    parser.add_argument("--count", type=_non_negative(int), default=5000, help="deliveries to send, 0 = run until Ctrl-C")
    parser.add_argument("--duplicate-rate", type=float, default=defaults.duplicate_rate)
    parser.add_argument("--late-rate", type=float, default=defaults.late_rate)
    parser.add_argument("--topic", default="raw-events")
    parser.add_argument("--bootstrap", default=os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092"))
    parser.add_argument("--dry-run", action="store_true", help="print JSON lines instead of producing")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = SimConfig(seed=args.seed, duplicate_rate=args.duplicate_rate, late_rate=args.late_rate)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    sink = StdoutSink() if args.dry_run else KafkaSink(args.bootstrap, args.topic)
    stats: Counter[str] = Counter()
    stream = islice(Simulator(cfg).deliveries(), args.count or None)
    try:
        try:
            for delivery in pace(stream, args.rate):
                sink.send(delivery.event)
                stats["sent"] += 1
                stats["duplicate"] += delivery.is_duplicate
                stats["late"] += delivery.is_late
                stats[delivery.event.event_type] += 1
        except KeyboardInterrupt:
            print("interrupted, flushing", file=sys.stderr)
        sink.close()
    except BrokenPipeError:  # e.g. --dry-run | head
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(" ".join(f"{name}={n}" for name, n in stats.items()), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
