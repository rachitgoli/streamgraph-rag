"""Postgres side of the processor. All SQL lives here."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from src.processor.mappings import OWNS
from src.processor.processor import RejectedByStore

SCHEMA_SQL = Path(__file__).resolve().parents[2] / "db" / "init.sql"


class LegacyData(RuntimeError):
    """The database still holds the old e-commerce graph."""


class PostgresStore:
    def __init__(self, conn: psycopg.Connection) -> None:
        if not conn.autocommit:
            # Otherwise transaction() would only be a savepoint and would not commit.
            raise ValueError("connection must be in autocommit mode")
        self.conn = conn

    @classmethod
    def connect(cls, url: str, **kwargs) -> "PostgresStore":
        return cls(psycopg.connect(url, autocommit=True, **kwargs))

    def ensure_schema(self) -> None:
        """Apply db/init.sql. Docker only runs it on a new volume, so existing
        databases would otherwise miss tables added later."""
        with self.conn.transaction():
            self.conn.execute("SELECT pg_advisory_xact_lock(hashtext('streamgraph-schema'))")
            self._refuse_legacy_data()
            self.conn.execute(SCHEMA_SQL.read_text())

    def _refuse_legacy_data(self) -> None:
        # Its watermark would make the processor drop every new event as late.
        exists = self.conn.execute("SELECT to_regclass(current_schema() || '.entities')").fetchone()[0]
        if exists and self.conn.execute(
            "SELECT 1 FROM entities WHERE type IN ('user', 'product', 'brand') LIMIT 1"
        ).fetchone():
            raise LegacyData(
                "the database holds e-commerce data from before the retheme. "
                "Reset it (deletes all local data): docker compose down -v && make up"
            )

    @contextmanager
    def transaction(self) -> Iterator["PostgresTransaction"]:
        try:
            with self.conn.transaction(), self.conn.cursor() as cur:
                yield PostgresTransaction(cur)
        except (psycopg.DataError, psycopg.IntegrityError) as exc:
            raise RejectedByStore(str(exc)) from exc


class PostgresTransaction:
    def __init__(self, cur: psycopg.Cursor) -> None:
        self.cur = cur

    def claim(self, event_id: str) -> bool:
        self.cur.execute(
            "INSERT INTO processed_events (event_id) VALUES (%s) ON CONFLICT DO NOTHING",
            (event_id,),
        )
        return self.cur.rowcount == 1

    def watermark(self, topic: str, partition: int) -> datetime | None:
        self.cur.execute(
            "SELECT max_event_time FROM stream_watermarks"
            " WHERE topic = %s AND partition_id = %s FOR UPDATE",
            (topic, partition),
        )
        row = self.cur.fetchone()
        return row[0] if row else None

    def upsert_entity(self, entity_id: str, entity_type: str, name: str, seen_at: datetime) -> None:
        # updated_at is event time. An older, out-of-order event never
        # overwrites attributes set by a newer one.
        self.cur.execute(
            "INSERT INTO entities (id, type, name, updated_at) VALUES (%s, %s, %s, %s)"
            " ON CONFLICT (id) DO UPDATE"
            " SET type = EXCLUDED.type, name = EXCLUDED.name, updated_at = EXCLUDED.updated_at"
            " WHERE entities.updated_at <= EXCLUDED.updated_at",
            (entity_id, entity_type, name, seen_at),
        )

    def link(self, src: str, dst: str, relation: str, event_id: str, valid_from: datetime) -> None:
        # edges_open_idx allows one open edge per (src, dst, relation).
        self.cur.execute(
            "INSERT INTO edges (src, dst, relation, event_id, valid_from)"
            " VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            (src, dst, relation, event_id, valid_from),
        )

    def end_edges(self, dst: str, relation: str, at: datetime) -> None:
        self.cur.execute(
            "UPDATE edges SET valid_to = %s"
            " WHERE dst = %s AND relation = %s AND valid_to IS NULL AND valid_from <= %s",
            (at, dst, relation, at),
        )

    def set_owners(self, property_id: str, owner_ids: list[str], event_id: str, at: datetime) -> None:
        self.cur.execute(
            "SELECT min(valid_from) FROM edges WHERE dst = %s AND relation = %s AND valid_from > %s",
            (property_id, OWNS, at),
        )
        later = self.cur.fetchone()[0]  # set if this event is older than a known transfer
        if later is None:
            self.cur.execute(
                "SELECT src FROM edges WHERE dst = %s AND relation = %s AND valid_to IS NULL",
                (property_id, OWNS),
            )
            if {row[0] for row in self.cur.fetchall()} == set(owner_ids):
                return  # unchanged: keep the edge that first established it
            self.end_edges(property_id, OWNS, at)
        for owner_id in owner_ids:
            self.cur.execute(
                "INSERT INTO edges (src, dst, relation, event_id, valid_from, valid_to)"
                " VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                (owner_id, property_id, OWNS, event_id, at, later),
            )

    def add_fact(self, entity_id: str, attribute: str, value, event_id: str, at: datetime, once: bool) -> None:
        self.cur.execute(
            "INSERT INTO facts (entity_id, attribute, value, event_id, valid_from)"
            " SELECT %(entity)s, %(attribute)s, %(value)s, %(event)s, %(at)s"
            " WHERE NOT (%(once)s AND EXISTS (SELECT 1 FROM facts WHERE entity_id = %(entity)s"
            "   AND attribute = %(attribute)s AND value = %(value)s))"
            " ON CONFLICT DO NOTHING",
            {"entity": entity_id, "attribute": attribute, "value": Jsonb(value),
             "event": event_id, "at": at, "once": once},
        )

    def advance_watermark(self, topic: str, partition: int, event_time: datetime) -> None:
        self.cur.execute(
            "INSERT INTO stream_watermarks (topic, partition_id, max_event_time) VALUES (%s, %s, %s)"
            " ON CONFLICT (topic, partition_id) DO UPDATE"
            " SET max_event_time = GREATEST(stream_watermarks.max_event_time, EXCLUDED.max_event_time)",
            (topic, partition, event_time),
        )
