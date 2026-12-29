"""Hybrid retrieval: vector search picks seed properties, the graph adds what
is connected to them.

    python -m src.api.retrieval "rented townhouse in Reston with a new deck"

Why hybrid wins
===============

The two methods fail in different places.

* Vector search matches *descriptions*. It finds a similar home across town
  that shares no edge with anything we started from. It cannot see that two
  unlike homes belong to the same LLC: that is not in either description, and
  should not be, because ownership changes with every sale.
* Traversal follows *relationships*. From one home it reaches the owner's
  other homes and the recent sales nearby, exactly and with a citation for each
  step. It cannot find a similar home that nothing connects, and it cannot
  start at all from a question in plain words.

So vector search chooses where to start and traversal collects the evidence.

Shape of the traversal (two hops from each seed)
------------------------------------------------

    seed -> owner -> the owner's other homes          (owner portfolio)
    seed -> neighborhood -> recent sales of the same type      (comps)
    seed: every assessed, list, sale and rent value         (history)

Neighborhoods are hubs, so they are only crossed for comps, with a limit.
Every list is capped, and `truncated` says what was left out.

Context pack
------------

`facts` is a flat list of {subject, predicate, object, event_id, at, current}.
Every statement about the graph is in it, and each cites the event that made it
true. `current` is false for history, so an old rent is never read as today's.
Similarity scores and descriptions are not facts and are not cited.

Limits: MiniLM compares words, not numbers, so "under $500k" needs a filter,
not a vector. Seeds are properties only; neighborhood vectors are not searched.
"""
from __future__ import annotations

import argparse
import json
from contextlib import contextmanager

import psycopg

from src.api.queries import _rows, _stream_time, current_facts
from src.config import database_url
from src.embeddings import Embedder, MiniLM, to_pgvector

DEFAULT_K = 5
MAX_PORTFOLIO = 5  # other homes per owner, newest purchase first
MAX_COMPS = 5      # per seed, newest sale first
MAX_HISTORY = 10   # values per seed, newest first
HISTORY_ATTRIBUTES = ["assessed_value", "list_price", "sale_price", "rent"]


def vector_search(conn: psycopg.Connection, query_vector: list[float], k: int) -> list[dict]:
    """The k properties whose descriptions are closest to the query (cosine)."""
    # An exact scan: correct, and fast enough at this size. No ANN index.
    return _rows(conn, """
        SELECT id AS property_id, 1 - (embedding <=> %(q)s::vector) AS score
        FROM entities WHERE type = 'property' AND embedding IS NOT NULL
        ORDER BY embedding <=> %(q)s::vector, id
        LIMIT %(k)s
    """, {"q": to_pgvector(query_vector), "k": k})


def _open_edges(conn, where: str, params) -> list[dict]:
    return _rows(conn, "SELECT src, relation, dst, event_id, valid_from FROM edges"
                       f" WHERE valid_to IS NULL AND {where} ORDER BY relation, src, dst", params)


def _portfolio(conn, seed: str, owner_id: str) -> list[str]:
    return [row["dst"] for row in _rows(conn, """
        SELECT dst FROM edges WHERE src = %s AND relation = 'OWNS' AND valid_to IS NULL AND dst <> %s
        ORDER BY valid_from DESC, dst
    """, (owner_id, seed))]


def _comps(conn, seed: str, neighborhood_id: str, property_type: str | None, limit: int) -> list[str]:
    """Homes of the same type in the same neighborhood with the newest sales."""
    return [row["id"] for row in _rows(conn, """
        SELECT i.src AS id FROM edges i
        JOIN facts sale ON sale.entity_id = i.src AND sale.attribute = 'sale_price'
        WHERE i.dst = %(hood)s AND i.relation = 'IN' AND i.valid_to IS NULL AND i.src <> %(seed)s
          AND (%(type)s::text IS NULL OR EXISTS (
                SELECT 1 FROM facts t WHERE t.entity_id = i.src AND t.attribute = 'property_type'
                                        AND t.value #>> '{}' = %(type)s))
        GROUP BY i.src
        ORDER BY max(sale.valid_from) DESC, i.src
        LIMIT %(limit)s
    """, {"hood": neighborhood_id, "seed": seed, "type": property_type, "limit": limit})]


def expand(
    conn: psycopg.Connection,
    seed_ids: list[str],
    max_portfolio: int = MAX_PORTFOLIO,
    max_comps: int = MAX_COMPS,
    max_history: int = MAX_HISTORY,
) -> dict:
    """Traverse from the seeds. Returns properties (with how each was reached),
    cited facts, names for the ids in those facts, and what was truncated."""
    found: dict[str, list[dict]] = {seed: [] for seed in seed_ids}
    facts: dict[tuple, dict] = {}
    truncated: list[dict] = []

    def add(subject, predicate, obj, event_id, at, current=True):
        key = (subject, predicate, str(obj), event_id)
        fact = facts.setdefault(key, {"subject": subject, "predicate": predicate, "object": obj,
                                      "event_id": event_id, "at": at, "current": current})
        fact["current"] = fact["current"] or current

    def add_edge(edge):
        add(edge["src"], edge["relation"], edge["dst"], edge["event_id"], edge["valid_from"])

    seed_facts = current_facts(conn, seed_ids)
    for seed in seed_ids:
        direct = _open_edges(conn, "(src = %(id)s OR dst = %(id)s)", {"id": seed})
        for edge in direct:  # owners, neighborhood, schools, listing agent
            add_edge(edge)

        for owner in [e["src"] for e in direct if e["relation"] == "OWNS"]:
            for edge in _open_edges(conn, "relation = 'CO_INVESTS_WITH' AND (src = %(id)s OR dst = %(id)s)",
                                    {"id": owner}):
                add_edge(edge)
            holdings = _portfolio(conn, seed, owner)
            if len(holdings) > max_portfolio:
                truncated.append({"owner_portfolio": owner, "shown": max_portfolio, "total": len(holdings)})
            for property_id in holdings[:max_portfolio]:
                found.setdefault(property_id, []).append(
                    {"via": "owner_portfolio", "from": seed, "owner_id": owner})

        property_type = seed_facts[seed].get("property_type", {}).get("value")
        for edge in direct:
            if edge["relation"] == "IN" and edge["src"] == seed:
                for property_id in _comps(conn, seed, edge["dst"], property_type, max_comps):
                    found.setdefault(property_id, []).append({"via": "neighborhood_comp", "from": seed})

        history = _rows(conn, """
            SELECT attribute, value, event_id, valid_from FROM facts
            WHERE entity_id = %s AND attribute = ANY(%s)
            ORDER BY valid_from DESC, event_id DESC LIMIT %s
        """, (seed, HISTORY_ATTRIBUTES, max_history + 1))
        if len(history) > max_history:
            truncated.append({"price_history": seed, "shown": max_history})
        for row in history[:max_history]:
            add(seed, row["attribute"], row["value"], row["event_id"], row["valid_from"], current=False)

    # Current owner, neighborhood and values of every property in the pack.
    ids = list(found)
    for edge in _open_edges(conn, "relation IN ('OWNS', 'IN') AND (src = ANY(%(ids)s) OR dst = ANY(%(ids)s))",
                            {"ids": ids}):
        if (edge["dst"] if edge["relation"] == "OWNS" else edge["src"]) in found:
            add_edge(edge)
    owner_ids = sorted({f["subject"] for f in facts.values() if f["predicate"] in ("OWNS", "CO_INVESTS_WITH")}
                       | {f["object"] for f in facts.values() if f["predicate"] == "CO_INVESTS_WITH"})
    for entity_id, attributes in current_facts(conn, ids + owner_ids).items():
        for name, fact in attributes.items():
            add(entity_id, name, fact["value"], fact["event_id"], fact["since"])

    mentioned = set(ids) | {f["subject"] for f in facts.values()}
    mentioned |= {f["object"] for f in facts.values() if f["predicate"].isupper()}
    names = {row["id"]: row["name"] for row in _rows(
        conn, "SELECT id, name FROM entities WHERE id = ANY(%s) ORDER BY id", (list(mentioned),))}

    return {
        "properties": [{"property_id": p, "address": names[p], "found_by": how} for p, how in found.items()],
        "facts": sorted(facts.values(), key=lambda f: (f["subject"], f["predicate"], f["at"], f["event_id"])),
        "names": names,
        "truncated": truncated,
    }


def retrieve(conn: psycopg.Connection, embedder: Embedder, query: str, k: int = DEFAULT_K, **limits) -> dict:
    """The context pack for a question: vector seeds, then traversal."""
    [query_vector] = embedder.encode([query])
    seeds = vector_search(conn, query_vector, k)
    pack = expand(conn, [s["property_id"] for s in seeds], **limits)
    scores = {s["property_id"]: s["score"] for s in seeds}
    for item in pack["properties"]:
        item["score"] = scores.get(item["property_id"])
        if item["score"] is not None:
            item["found_by"].insert(0, {"via": "vector"})
    return {"query": query, "stream_time": _stream_time(conn), "seeds": seeds, **pack}


def main(argv: list[str] | None = None) -> None:
    from src.api.main import open_connection

    parser = argparse.ArgumentParser(description="Print the context pack for a question.")
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=DEFAULT_K, help="number of vector seeds")
    args = parser.parse_args(argv)
    with contextmanager(open_connection)(database_url()) as conn:
        pack = retrieve(conn, MiniLM(), args.query, args.k)
    print(json.dumps(pack, indent=2, default=lambda value: value.isoformat()))


if __name__ == "__main__":
    main()
