"""Processor tests with a fake consumer.

Each scenario runs twice: against an in-memory store (no Docker) and against
real Postgres in a throwaway schema (skipped when Postgres is not running).
"""
from __future__ import annotations

import copy
import json
import os
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from itertools import islice

import pytest

from src.processor.main import DEFAULT_DATABASE_URL, KafkaDeadLetters
from src.processor.processor import Processor, RejectedByStore
from src.schema import Event, Ref
from src.simulator.generator import SimConfig, Simulator

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
HOOD = Ref("hood-reston", "Reston")
SCHOOL = Ref("school-reston-1", "Reston Willow Elementary")
AGENT = Ref("agent-1", "Sam Lopez")
ADA = Ref("owner-a", "Ada Abbott", "person")
BOB = Ref("owner-b", "Potomac Homes LLC", "llc")
CAT = Ref("owner-c", "Cat Castro", "person")
HOME = Ref("prop-1", "100 Alder Ct, Reston, VA")


def event(event_type, event_id, minutes=0.0, property_ref=HOME, **fields) -> Event:
    return Event(event_id, T0 + timedelta(minutes=minutes), event_type, property_ref, **fields)


def assessed(event_id="tax-1", minutes=0.0, owners=(ADA,), **fields):
    fields = {"neighborhood": HOOD, "schools": (SCHOOL,), "property_type": "condo", "amount": 400_000, **fields}
    return event("tax_assessed", event_id, minutes, owners=owners, **fields)


def listed(event_id="list-1", minutes=1.0, amount=450_000, agent=AGENT, **fields):
    return event("listing_created", event_id, minutes, neighborhood=HOOD, agent=agent, amount=amount, **fields)


def sold(event_id="sold-1", minutes=2.0, buyers=(BOB,), amount=440_000, **fields):
    return event("status_changed", event_id, minutes, status="sold", owners=buyers, amount=amount, **fields)


# --- fakes ---

class Crash(Exception):
    """The process dies; nothing after this point runs."""


class FakeMessage:
    def __init__(self, value, offset, partition=0):
        self._value, self._offset, self._partition = value, offset, partition

    def value(self):
        return self._value

    def key(self):
        return b"key"

    def topic(self):
        return "raw-events"

    def partition(self):
        return self._partition

    def offset(self):
        return self._offset

    def error(self):
        return None


class FakeConsumer:
    """One partition with Kafka's offset rules: after a restart, reading resumes
    at the last committed offset, not at the last one delivered."""

    def __init__(self, items):
        self.log = [
            FakeMessage(item.to_json().encode() if isinstance(item, Event) else item, offset)
            for offset, item in enumerate(items)
        ]
        self.position = self.committed = 0
        self.crash_before_commit: set[int] = set()

    def poll(self, _timeout=None):
        if self.position >= len(self.log):
            return None
        self.position += 1
        return self.log[self.position - 1]

    def commit(self, message, asynchronous):
        assert not asynchronous
        if message.offset() in self.crash_before_commit:
            self.crash_before_commit.remove(message.offset())
            raise Crash
        self.committed = message.offset() + 1

    def restart(self):
        self.position = self.committed


class FakeDeadLetters:
    def __init__(self):
        self.sent: list[tuple[int, str]] = []

    def send(self, msg, reason, detail):
        self.sent.append((msg.offset(), reason))


class MemoryStore:
    """No unique keys on purpose: the ledger alone must prevent repeats."""

    def __init__(self):
        self.data = {"ledger": set(), "entities": {}, "edges": [], "facts": [], "watermarks": {}}

    @contextmanager
    def transaction(self):
        before = copy.deepcopy(self.data)
        try:
            yield MemoryTransaction(self.data)
        except BaseException:
            self.data = before
            raise

    def ledger(self):
        return set(self.data["ledger"])

    def edges(self):
        return sorted(
            (e["src"], e["relation"], e["dst"], e["event_id"], e["valid_to"] is not None)
            for e in self.data["edges"]
        )

    def facts(self):
        return sorted((f[0], f[1], str(f[2]), f[3]) for f in self.data["facts"])

    def names(self):
        return {entity_id: name for entity_id, (_, name, _) in self.data["entities"].items()}


class MemoryTransaction:
    def __init__(self, data):
        self.data = data

    def claim(self, event_id):
        new = event_id not in self.data["ledger"]
        self.data["ledger"].add(event_id)
        return new

    def watermark(self, topic, partition):
        return self.data["watermarks"].get((topic, partition))

    def upsert_entity(self, entity_id, entity_type, name, seen_at):
        current = self.data["entities"].get(entity_id)
        if current is None or current[2] <= seen_at:
            self.data["entities"][entity_id] = (entity_type, name, seen_at)

    def _open(self, dst, relation):
        return [e for e in self.data["edges"]
                if e["dst"] == dst and e["relation"] == relation and e["valid_to"] is None]

    def _add(self, src, dst, relation, event_id, valid_from, valid_to=None):
        self.data["edges"].append(dict(
            src=src, dst=dst, relation=relation, event_id=event_id, valid_from=valid_from, valid_to=valid_to))

    def link(self, src, dst, relation, event_id, valid_from):
        if not any(e["src"] == src for e in self._open(dst, relation)):
            self._add(src, dst, relation, event_id, valid_from)

    def end_edges(self, dst, relation, at):
        for edge in self._open(dst, relation):
            if edge["valid_from"] <= at:
                edge["valid_to"] = at

    def set_owners(self, property_id, owner_ids, event_id, at):
        later = min((e["valid_from"] for e in self.data["edges"]
                     if e["dst"] == property_id and e["relation"] == "OWNS" and e["valid_from"] > at), default=None)
        if later is None:
            if {e["src"] for e in self._open(property_id, "OWNS")} == set(owner_ids):
                return
            self.end_edges(property_id, "OWNS", at)
        for owner_id in owner_ids:
            self._add(owner_id, property_id, "OWNS", event_id, at, later)

    def add_fact(self, entity_id, attribute, value, event_id, at, once):
        if not (once and any(f[:3] == (entity_id, attribute, value) for f in self.data["facts"])):
            self.data["facts"].append((entity_id, attribute, value, event_id))

    def advance_watermark(self, topic, partition, event_time):
        key = (topic, partition)
        self.data["watermarks"][key] = max(event_time, self.data["watermarks"].get(key, event_time))


@contextmanager
def postgres_store():
    psycopg = pytest.importorskip("psycopg")
    from src.processor.store import PostgresStore

    class QueryableStore(PostgresStore):
        def ledger(self):
            return {row[0] for row in self.conn.execute("SELECT event_id FROM processed_events")}

        def edges(self):
            return sorted(self.conn.execute(
                "SELECT src, relation, dst, event_id, valid_to IS NOT NULL FROM edges").fetchall())

        def facts(self):
            return sorted(
                (e, a, str(v), i) for e, a, v, i in
                self.conn.execute("SELECT entity_id, attribute, value, event_id FROM facts"))

        def names(self):
            return dict(self.conn.execute("SELECT id, name FROM entities").fetchall())

    url = os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)
    try:
        store = QueryableStore.connect(url, connect_timeout=2)
    except psycopg.OperationalError as exc:
        pytest.skip(f"Postgres is not running: {exc}")
    schema = f"test_{uuid.uuid4().hex}"
    store.conn.execute(f"CREATE SCHEMA {schema}")
    try:
        # public stays on the path for the vector type.
        store.conn.execute(f"SET search_path TO {schema}, public")
        store.ensure_schema()
        yield store
    finally:
        store.conn.execute(f"DROP SCHEMA {schema} CASCADE")
        store.conn.close()


@pytest.fixture(params=["memory", "postgres"])
def store(request):
    if request.param == "memory":
        yield MemoryStore()
    else:
        with postgres_store() as pg:
            yield pg


def drain(consumer, processor) -> list[str]:
    outcomes = []
    while (msg := consumer.poll()) is not None:
        outcomes.append(processor.handle(msg))
    return outcomes


def run(store, items, **kwargs):
    consumer, dead = FakeConsumer(items), FakeDeadLetters()
    outcomes = drain(consumer, Processor(consumer, store, dead, **kwargs))
    return outcomes, consumer, dead


def open_edges(store, relation=None):
    return {(src, rel, dst) for src, rel, dst, _, closed in store.edges()
            if not closed and relation in (None, rel)}


def values(store, entity_id, attribute):
    return sorted(v for e, a, v, _ in store.facts() if (e, a) == (entity_id, attribute))


# --- what events do to the graph ---

def test_tax_assessment_creates_the_property_and_its_surroundings(store):
    run(store, [assessed()])
    assert open_edges(store) == {
        ("owner-a", "OWNS", "prop-1"),
        ("prop-1", "IN", "hood-reston"),
        ("prop-1", "NEAR", "school-reston-1"),
    }
    assert values(store, "prop-1", "assessed_value") == ["400000"]
    assert values(store, "owner-a", "kind") == ["person"]


def test_reassessment_keeps_the_original_edges_and_adds_a_value(store):
    run(store, [assessed("tax-1"), assessed("tax-2", minutes=1, amount=410_000)])
    assert [edge[3] for edge in store.edges()] == ["tax-1"] * 3
    assert values(store, "prop-1", "assessed_value") == ["400000", "410000"]
    assert values(store, "owner-a", "kind") == ["person"]


def test_listing_price_change_and_sale(store):
    run(store, [
        assessed(),
        listed(),
        event("price_changed", "price-1", 2, amount=430_000),
        event("status_changed", "pending-1", 3, status="pending"),
        sold(minutes=4),
    ])
    assert open_edges(store, "OWNS") == {("owner-b", "OWNS", "prop-1")}
    assert ("owner-a", "OWNS", "prop-1", "tax-1", True) in store.edges()  # history kept
    assert ("agent-1", "LISTED", "prop-1", "list-1", True) in store.edges()
    assert values(store, "prop-1", "list_price") == ["430000", "450000"]
    assert values(store, "prop-1", "status") == ["active", "pending", "sold"]
    assert values(store, "prop-1", "sale_price") == ["440000"]


def test_relisting_replaces_the_open_listing(store):
    run(store, [listed("list-1"), listed("list-2", minutes=2, agent=Ref("agent-2", "Iris Huang"))])
    assert open_edges(store, "LISTED") == {("agent-2", "LISTED", "prop-1")}


def test_co_buyers_are_linked_once(store):
    other = Ref("prop-2", "200 Alder Ct, Reston, VA")
    run(store, [
        sold("sold-1", buyers=(CAT, BOB)),
        sold("sold-2", minutes=3, buyers=(BOB, CAT), property_ref=other),
    ])
    assert open_edges(store, "CO_INVESTS_WITH") == {("owner-b", "CO_INVESTS_WITH", "owner-c")}
    assert len(open_edges(store, "OWNS")) == 4


def test_joint_owners_on_a_tax_record_are_not_co_investors(store):
    run(store, [assessed(owners=(ADA, CAT))])
    assert open_edges(store, "CO_INVESTS_WITH") == set()


def test_rent_and_permit_events_are_recorded(store):
    run(store, [
        assessed(),
        event("rent_listed", "rent-1", 1, amount=2400),
        event("rent_changed", "rent-2", 2, amount=2500),
        event("permit_filed", "permit-1", 3, permit_type="deck"),
        event("permit_filed", "permit-2", 4, permit_type="deck"),
    ])
    assert values(store, "prop-1", "rent") == ["2400", "2500"]
    assert values(store, "prop-1", "permit") == ["deck", "deck"]  # two permits, two facts


def test_older_transfer_arriving_later_does_not_replace_the_owner(store):
    run(store, [sold("sold-new", minutes=10, buyers=(CAT,)), sold("sold-old", minutes=8, buyers=(BOB,))])
    assert open_edges(store, "OWNS") == {("owner-c", "OWNS", "prop-1")}
    assert ("owner-b", "OWNS", "prop-1", "sold-old", True) in store.edges()


# --- duplicates ---

def test_duplicate_event_is_applied_once(store):
    outcomes, consumer, dead = run(store, [assessed(), assessed()])
    assert outcomes == ["applied", "duplicate"]
    assert len(store.edges()) == 3 and len(store.facts()) == 3
    assert consumer.committed == 2
    assert dead.sent == []


# --- late events ---

def test_late_event_is_dead_lettered_and_not_applied(store):
    outcomes, consumer, dead = run(store, [assessed("tax-new", minutes=20), sold("sold-old", minutes=0)])
    assert outcomes == ["applied", "late"]
    assert dead.sent == [(1, "late")]
    assert consumer.committed == 2
    assert store.ledger() == {"tax-new"}  # rolled back, so it can be replayed
    assert "owner-b" not in store.names()


@pytest.mark.parametrize("seconds_behind, outcome", [(299, "applied"), (300, "applied"), (301, "late")])
def test_watermark_boundary(store, seconds_behind, outcome):
    outcomes, _, _ = run(store, [
        assessed("tax-new", minutes=20),
        assessed("tax-old", minutes=20 - seconds_behind / 60),
    ])
    assert outcomes[1] == outcome


def test_watermark_survives_a_restart(store):
    run(store, [assessed("tax-new", minutes=20)])
    outcomes, _, _ = run(store, [assessed("tax-old", minutes=0)])
    assert outcomes == ["late"]


def test_watermark_is_per_partition(store):
    processor = Processor(FakeConsumer([]), store, FakeDeadLetters())
    newer = FakeMessage(assessed("tax-new", minutes=20).to_json(), 0, partition=0)
    older = FakeMessage(assessed("tax-old", minutes=0).to_json(), 0, partition=1)
    assert [processor.handle(newer), processor.handle(older)] == ["applied", "applied"]


def test_older_event_does_not_overwrite_a_newer_name(store):
    renamed = Ref("owner-a", "Ada Abbott-Lee", "person")
    run(store, [assessed("tax-1", minutes=2, owners=(renamed,)), assessed("tax-2", minutes=1)])
    assert store.names()["owner-a"] == "Ada Abbott-Lee"


# --- crashes ---

def test_crash_between_db_commit_and_offset_commit(store):
    consumer, dead = FakeConsumer([assessed()]), FakeDeadLetters()
    consumer.crash_before_commit = {0}
    with pytest.raises(Crash):
        drain(consumer, Processor(consumer, store, dead))
    assert len(store.edges()) == 3 and consumer.committed == 0  # the gap

    consumer.restart()
    assert drain(consumer, Processor(consumer, store, dead)) == ["duplicate"]
    assert len(store.edges()) == 3 and consumer.committed == 1


def test_replayed_event_behind_the_watermark_is_a_duplicate_not_late(store):
    items = [assessed("tax-1"), assessed("tax-2", minutes=20)]
    run(store, items)
    outcomes, _, dead = run(store, items)  # same log, read again from offset 0
    assert outcomes == ["duplicate", "duplicate"]
    assert dead.sent == []


def test_replay_after_crash_produces_zero_duplicate_edges(store):
    """Crash once before every offset commit on a simulator stream with real
    duplicates and late events, so every message is handled twice."""
    deliveries = list(islice(Simulator(SimConfig(n_properties=80)).deliveries(), 900))
    on_time = [d.event for d in deliveries if not d.is_late and not d.is_duplicate]
    clean = MemoryStore()
    run(clean, on_time)

    consumer, dead = FakeConsumer([d.event for d in deliveries]), FakeDeadLetters()
    consumer.crash_before_commit = set(range(len(deliveries)))
    crashes = 0
    while True:
        try:
            drain(consumer, Processor(consumer, store, dead))
            break
        except Crash:
            crashes += 1
            consumer.restart()

    late = [offset for offset, d in enumerate(deliveries) if d.is_late]
    assert crashes == len(deliveries)
    assert late and any(d.is_duplicate for d in deliveries)
    assert any(e.event_type == "status_changed" and e.status == "sold" for e in on_time)
    assert store.edges() == clean.edges()
    assert store.facts() == clean.facts()
    assert store.ledger() == {e.event_id for e in on_time}
    live = [(src, rel, dst) for src, rel, dst, _, closed in store.edges() if not closed]
    assert len(live) == len(set(live))
    # The dead-letter topic is at-least-once: each late message twice.
    assert dead.sent == [(offset, "late") for offset in late for _ in range(2)]

    # Independently of the store logic: owners match the last record that named them.
    expected = {}
    for e in on_time:
        if e.owners:
            expected[e.property_ref.id] = {o.id for o in e.owners}
    actual = {}
    for src, _, dst in open_edges(store, "OWNS"):
        actual.setdefault(dst, set()).add(src)
    assert actual == expected


def test_crash_inside_the_transaction_leaves_nothing_behind(store):
    class DiesMidway:
        @contextmanager
        def transaction(self):
            with store.transaction() as tx:
                def die(*_args, **_kwargs):
                    raise Crash
                tx.add_fact = die  # after the claim, the entities and the edges
                yield tx

    consumer, dead = FakeConsumer([assessed()]), FakeDeadLetters()
    with pytest.raises(Crash):
        drain(consumer, Processor(consumer, DiesMidway(), dead))
    assert (store.ledger(), store.names(), store.edges(), consumer.committed) == (set(), {}, [], 0)

    consumer.restart()
    assert drain(consumer, Processor(consumer, store, dead)) == ["applied"]


# --- bad input and failures ---

def broken(source: Event, **changes) -> bytes:
    return json.dumps({**json.loads(source.to_json()), **changes}).encode()


@pytest.mark.parametrize("raw", [
    None,
    b"smoke-1234",
    b"[]",
    b'{"event_id": "x"}',
    broken(assessed(), event_time="2026-01-01T00:00:00"),  # no timezone
    broken(assessed(), event_id=None),
    broken(assessed(), event_type="demolished"),
    broken(assessed(), property_ref={"id": "", "name": "x"}),
    broken(assessed(), owners=[]),
    broken(assessed(), owners=[{"id": "o", "name": "x", "kind": "robot"}]),
    broken(assessed(), neighborhood=None),
    broken(assessed(), amount="400000"),
    broken(listed(), agent=None),
    broken(sold(), status="gone"),
    broken(sold(), amount=None),
    broken(event("permit_filed", "p", permit_type="deck"), permit_type=None),
    broken(assessed(), relation="BOUGHT"),                 # unknown field
])
def test_invalid_message_is_dead_lettered_and_does_not_block(store, raw):
    outcomes, consumer, dead = run(store, [raw, assessed()])
    assert outcomes == ["invalid", "applied"]
    assert dead.sent == [(0, "invalid")]
    assert consumer.committed == 2


def test_event_refused_by_the_database_is_dead_lettered():
    class Refuses:
        @contextmanager
        def transaction(self):
            raise RejectedByStore("bad data")
            yield

    outcomes, consumer, dead = run(Refuses(), [assessed()])
    assert outcomes == ["rejected"]
    assert dead.sent == [(0, "rejected")]
    assert consumer.committed == 1


def test_offset_is_not_committed_when_the_database_fails():
    class Down:
        def transaction(self):
            raise ConnectionError("database is down")

    consumer = FakeConsumer([assessed()])
    with pytest.raises(ConnectionError):
        drain(consumer, Processor(consumer, Down(), FakeDeadLetters()))
    assert consumer.committed == 0


def test_database_with_the_old_domain_is_refused():
    from src.processor.store import LegacyData

    with postgres_store() as pg:
        pg.conn.execute("INSERT INTO entities (id, type, name) VALUES ('user-1', 'user', 'Ada')")
        with pytest.raises(LegacyData, match="docker compose down -v"):
            pg.ensure_schema()


class FakeProducer:
    def __init__(self, error=None, undelivered=0):
        self.error, self.undelivered, self.produced = error, undelivered, []

    def produce(self, topic, on_delivery, **message):
        self.produced.append((topic, message))
        self.on_delivery = on_delivery

    def flush(self, _timeout):
        if not self.undelivered:
            self.on_delivery(self.error, None)
        return self.undelivered


def test_dead_letter_keeps_original_bytes_and_says_why():
    producer = FakeProducer()
    KafkaDeadLetters(producer, "dlq").send(FakeMessage(b"junk", 7), "invalid", "not JSON")
    [(topic, message)] = producer.produced
    assert (topic, message["value"]) == ("dlq", b"junk")
    assert dict(message["headers"])["reason"] == "invalid"
    assert dict(message["headers"])["source_offset"] == "7"


@pytest.mark.parametrize("producer", [FakeProducer(error="broker down"), FakeProducer(undelivered=1)])
def test_offset_is_not_committed_when_the_dead_letter_fails(producer):
    consumer = FakeConsumer([b"junk"])
    processor = Processor(consumer, MemoryStore(), KafkaDeadLetters(producer, "dlq"))
    with pytest.raises(RuntimeError):
        drain(consumer, processor)
    assert consumer.committed == 0
