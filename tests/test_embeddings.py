"""The processor's embeddings, against real Postgres + pgvector.

A small deterministic embedder stands in for MiniLM, so these run without the
model. tests/test_retrieval.py also runs against the real one.
"""
from __future__ import annotations

import hashlib
import math
import re

import pytest

from src.processor.describe import backfill
from src.processor.processor import Processor
from tests.test_processor import (
    BOB, CAT, Crash, FakeConsumer, FakeDeadLetters, assessed, drain, event, postgres_store, run, sold,
)


class WordEmbedder:
    """Hashed bag of words: texts that share words are close."""

    def __init__(self) -> None:
        self.encoded: list[str] = []

    def encode(self, texts):
        self.encoded.extend(texts)
        return [self._vector(text) for text in texts]

    def _vector(self, text):
        vector = [0.0] * 384
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % 384] += 1.0
        length = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / length for x in vector]


@pytest.fixture
def pg():
    with postgres_store() as store:
        yield store


def description(store, entity_id):
    return store.conn.execute(
        "SELECT description FROM entities WHERE id = %s AND embedding IS NOT NULL", (entity_id,)
    ).fetchone()[0]


def embedded_types(store):
    return {row[0] for row in store.conn.execute("SELECT type FROM entities WHERE embedding IS NOT NULL")}


def test_property_and_neighborhood_are_embedded_on_upsert(pg):
    run(pg, [assessed()], embedder=WordEmbedder())
    assert embedded_types(pg) == {"property", "neighborhood"}
    assert description(pg, "prop-1") == (
        "100 Alder Ct, Reston, VA. Condo in Reston, Virginia. Near Reston Willow Elementary. "
        "Assessed at about $400,000. Owned by a person.")
    assert description(pg, "hood-reston") == (
        "Reston, a neighborhood in Northern Virginia. Homes, most common first: condo. "
        "Typical assessed value about $400,000. Schools: Reston Willow Elementary.")


def test_description_follows_the_current_state(pg):
    run(pg, [
        assessed(),
        event("rent_listed", "rent-1", 1, amount=2400),
        event("permit_filed", "permit-1", 2, permit_type="deck"),
    ], embedder=WordEmbedder())
    assert "Rented for about $2,400 a month. Latest permit: deck." in description(pg, "prop-1")

    run(pg, [sold("sold-1", minutes=3, buyers=(BOB,), amount=440_000)], embedder=WordEmbedder())
    text = description(pg, "prop-1")
    assert "Last sold for about $440,000." in text and "Owned by an LLC." in text
    assert "Rented" not in text  # the previous owner's rent
    assert BOB.name not in text  # relationships stay in the graph


def test_unchanged_text_and_duplicates_are_not_embedded_again(pg):
    embedder = WordEmbedder()
    run(pg, [assessed("tax-1")], embedder=embedder)
    assert len(embedder.encoded) == 2
    run(pg, [assessed("tax-1"), assessed("tax-2", minutes=1, amount=401_000)], embedder=embedder)
    assert len(embedder.encoded) == 2  # a duplicate, then the same rounded value


def test_embedding_failure_rolls_the_event_back(pg):
    class Broken:
        def encode(self, texts):
            raise Crash

    consumer, dead = FakeConsumer([assessed()]), FakeDeadLetters()
    with pytest.raises(Crash):
        drain(consumer, Processor(consumer, pg, dead, embedder=Broken()))
    assert (pg.ledger(), pg.edges(), consumer.committed) == (set(), [], 0)

    consumer.restart()
    assert drain(consumer, Processor(consumer, pg, dead, embedder=WordEmbedder())) == ["applied"]
    assert embedded_types(pg) == {"property", "neighborhood"}


def test_backfill_embeds_data_that_arrived_without_vectors(pg):
    run(pg, [assessed("tax-1"), sold("sold-1", minutes=1, buyers=(CAT,))])
    assert embedded_types(pg) == set()
    assert backfill(pg, WordEmbedder(), batch=1) == 2
    assert embedded_types(pg) == {"property", "neighborhood"}
    assert backfill(pg, WordEmbedder()) == 0
