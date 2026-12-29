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
from dataclasses import asdict

import psycopg

from src.api.queries import _rows, _stream_time, current_facts
from src.api.question import Filters, parse
from src.config import database_url
from src.embeddings import Embedder, MiniLM, to_pgvector

DEFAULT_K = 5
MAX_MATCHES = 10   # price cuts shown
MAX_OWNERS = 5     # owners shown
MAX_SAMPLE = 3     # example homes per owner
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


class _Facts:
    """Cited statements, each kept once."""

    def __init__(self) -> None:
        self.by_key: dict[tuple, dict] = {}

    def add(self, subject, predicate, obj, event_id, at, current=True) -> None:
        fact = self.by_key.setdefault((subject, predicate, str(obj), event_id), {
            "subject": subject, "predicate": predicate, "object": obj,
            "event_id": event_id, "at": at, "current": current})
        fact["current"] = fact["current"] or current

    def add_edge(self, edge: dict) -> None:
        self.add(edge["src"], edge["relation"], edge["dst"], edge["event_id"], edge["valid_from"])

    def sorted(self) -> list[dict]:
        return sorted(self.by_key.values(), key=lambda f: (f["subject"], f["predicate"], f["at"], f["event_id"]))


def _names(conn, ids) -> dict[str, str]:
    return {row["id"]: row["name"] for row in _rows(
        conn, "SELECT id, name FROM entities WHERE id = ANY(%s) ORDER BY id", (list(ids),))}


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
    facts = _Facts()
    truncated: list[dict] = []

    seed_facts = current_facts(conn, seed_ids)
    for seed in seed_ids:
        direct = _open_edges(conn, "(src = %(id)s OR dst = %(id)s)", {"id": seed})
        for edge in direct:  # owners, neighborhood, schools, listing agent
            facts.add_edge(edge)

        for owner in [e["src"] for e in direct if e["relation"] == "OWNS"]:
            for edge in _open_edges(conn, "relation = 'CO_INVESTS_WITH' AND (src = %(id)s OR dst = %(id)s)",
                                    {"id": owner}):
                facts.add_edge(edge)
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
            facts.add(seed, row["attribute"], row["value"], row["event_id"], row["valid_from"], current=False)

    # Current owner, neighborhood and values of every property in the pack.
    ids = list(found)
    for edge in _open_edges(conn, "relation IN ('OWNS', 'IN') AND (src = ANY(%(ids)s) OR dst = ANY(%(ids)s))",
                            {"ids": ids}):
        if (edge["dst"] if edge["relation"] == "OWNS" else edge["src"]) in found:
            facts.add_edge(edge)
    so_far = list(facts.by_key.values())
    owner_ids = sorted({f["subject"] for f in so_far if f["predicate"] in ("OWNS", "CO_INVESTS_WITH")}
                       | {f["object"] for f in so_far if f["predicate"] == "CO_INVESTS_WITH"})
    for entity_id, attributes in current_facts(conn, ids + owner_ids).items():
        for name, fact in attributes.items():
            facts.add(entity_id, name, fact["value"], fact["event_id"], fact["since"])

    mentioned = set(ids) | {f["subject"] for f in facts.by_key.values()}
    mentioned |= {f["object"] for f in facts.by_key.values() if f["predicate"].isupper()}
    names = _names(conn, mentioned)

    return {
        "properties": [{"property_id": p, "address": names[p], "found_by": how} for p, how in found.items()],
        "facts": facts.sorted(),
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


# --- exact conditions ---

def price_cuts(conn: psycopg.Connection, days: int | None, now) -> dict[str, dict]:
    """Homes still listed whose latest asking price is below the one before it,
    within the same listing. `days` limits how long ago the cut was."""
    rows = _rows(conn, """
        WITH listing AS (
            SELECT dst, max(valid_from) AS since FROM edges
            WHERE relation = 'LISTED' AND valid_to IS NULL GROUP BY dst
        ), prices AS (
            SELECT f.entity_id, (f.value #>> '{}')::bigint AS price, f.event_id, f.valid_from,
                   row_number() OVER (PARTITION BY f.entity_id
                                      ORDER BY f.valid_from DESC, f.event_id DESC) AS n
            FROM facts f JOIN listing l ON l.dst = f.entity_id AND f.valid_from >= l.since
            WHERE f.attribute = 'list_price'
        )
        SELECT new.entity_id AS property_id,
               old.price AS was, old.event_id AS was_event_id, old.valid_from AS was_at,
               new.price AS now, new.event_id AS now_event_id, new.valid_from AS now_at
        FROM prices new JOIN prices old ON old.entity_id = new.entity_id AND old.n = 2
        WHERE new.n = 1 AND new.price < old.price
          AND (%(days)s::int IS NULL OR new.valid_from >= %(now)s::timestamptz - make_interval(days => %(days)s))
        ORDER BY new.valid_from DESC, new.entity_id
    """, {"days": days, "now": now})
    return {row.pop("property_id"): row for row in rows}


def find_matches(conn: psycopg.Connection, filters: Filters, now) -> tuple[list[dict], dict]:
    """Every home meeting all the conditions, and what was learned about its owners."""
    cuts = price_cuts(conn, filters.days, now) if filters.price_cut else None
    if cuts is not None:
        candidates = list(cuts)  # newest cut first
    elif filters.owner_ids:
        candidates = [e["dst"] for e in _open_edges(
            conn, "relation = 'OWNS' AND src = ANY(%(ids)s)", {"ids": list(filters.owner_ids)})]
    else:
        candidates = [e["dst"] for e in _open_edges(conn, "relation = 'OWNS'", {})]
    candidates = list(dict.fromkeys(candidates))

    owners_of: dict[str, list[str]] = {}
    for edge in _open_edges(conn, "relation = 'OWNS' AND dst = ANY(%(ids)s)", {"ids": candidates}):
        owners_of.setdefault(edge["dst"], []).append(edge["src"])
    hood_of = {e["src"]: e["dst"] for e in _open_edges(
        conn, "relation = 'IN' AND src = ANY(%(ids)s)", {"ids": candidates})}
    homes = current_facts(conn, candidates) if filters.property_types else {}

    owner_ids = sorted({o for ids in owners_of.values() for o in ids})
    holdings: dict[str, list[str]] = {}
    for edge in _open_edges(conn, "relation = 'OWNS' AND src = ANY(%(ids)s)", {"ids": owner_ids}):
        holdings.setdefault(edge["src"], []).append(edge["dst"])
    held = current_facts(conn, sorted({p for ids in holdings.values() for p in ids}))
    known = current_facts(conn, owner_ids)
    owners = {
        o: {
            "kind": known[o].get("kind", {}).get("value"),
            "holdings": sorted(holdings.get(o, [])),
            "rentals": sorted(p for p in holdings.get(o, []) if "rent" in held[p]),
            "monthly_rent": sum(held[p]["rent"]["value"] for p in holdings.get(o, []) if "rent" in held[p]),
        }
        for o in owner_ids
    }

    def owner_qualifies(owner_id: str) -> bool:
        owner = owners[owner_id]
        return ((not filters.owner_ids or owner_id in filters.owner_ids)
                and filters.owner_kind in (None, owner["kind"])
                and (filters.min_rentals is None or len(owner["rentals"]) >= filters.min_rentals))

    matches = []
    for property_id in candidates:
        if filters.neighborhood_ids and hood_of.get(property_id) not in filters.neighborhood_ids:
            continue
        kind = homes.get(property_id, {}).get("property_type", {}).get("value")
        if filters.property_types and kind not in filters.property_types:
            continue
        good = sorted(o for o in owners_of.get(property_id, []) if owner_qualifies(o))
        if good:
            matches.append({"property_id": property_id, "owner_ids": good,
                            "price_cut": cuts[property_id] if cuts is not None else None})
    return matches, owners


def exact_search(
    conn: psycopg.Connection, filters: Filters, max_matches: int = MAX_MATCHES, max_owners: int = MAX_OWNERS,
) -> dict:
    """Context pack for a question with conditions. Complete counts; evidence for
    what will be shown: homes for a price cut question, owners otherwise."""
    now = _stream_time(conn)
    matches, owners = find_matches(conn, filters, now)

    by_owner: dict[str, list[str]] = {}
    for match in matches:
        for owner_id in match["owner_ids"]:
            by_owner.setdefault(owner_id, []).append(match["property_id"])

    if filters.price_cut:
        shown = matches[:max_matches]
        shown_owners = list(dict.fromkeys(o for m in shown for o in m["owner_ids"]))
    else:
        shown_owners = sorted(by_owner, key=lambda o: (
            -len(owners[o]["rentals"]), -len(owners[o]["holdings"]), o))[:max_owners]
        sample = {p for o in shown_owners for p in by_owner[o][:MAX_SAMPLE]}
        shown = [m for m in matches if m["property_id"] in sample]

    show_rentals = filters.min_rentals is not None or not filters.price_cut
    ids = [m["property_id"] for m in shown]
    rented = sorted({p for o in shown_owners for p in owners[o]["rentals"]}) if show_rentals else []
    current = current_facts(conn, ids + rented + shown_owners)
    facts = _Facts()
    for edge in _open_edges(conn, "relation = 'IN' AND src = ANY(%(ids)s)", {"ids": ids}):
        facts.add_edge(edge)
    for edge in _open_edges(conn, "relation = 'OWNS' AND src = ANY(%(owners)s) AND dst = ANY(%(ids)s)",
                            {"owners": shown_owners, "ids": ids + rented}):
        facts.add_edge(edge)

    def add_current(entity_id: str, attribute: str) -> None:
        fact = current[entity_id].get(attribute)
        if fact:
            facts.add(entity_id, attribute, fact["value"], fact["event_id"], fact["since"])

    for owner_id in shown_owners:
        add_current(owner_id, "kind")
    for property_id in rented:
        add_current(property_id, "rent")
    for match in shown:
        if filters.property_types:
            add_current(match["property_id"], "property_type")
        cut = match["price_cut"]
        if cut:
            facts.add(match["property_id"], "list_price", cut["was"], cut["was_event_id"], cut["was_at"], False)
            facts.add(match["property_id"], "list_price", cut["now"], cut["now_event_id"], cut["now_at"])

    return {
        "stream_time": now,
        "filters": asdict(filters),
        "total_matches": len(matches),
        "total_owners": len(by_owner),
        "matches": shown,
        "owners": {o: {**owners[o], "homes": by_owner[o][:MAX_SAMPLE], "home_count": len(by_owner[o])}
                   for o in shown_owners},
        "facts": facts.sorted(),
        "names": _names(conn, set(ids) | set(rented) | set(shown_owners)
                        | {f["object"] for f in facts.by_key.values() if f["predicate"] == "IN"}),
    }


def context_for(conn: psycopg.Connection, embedder: Embedder, question: str, k: int = DEFAULT_K) -> dict:
    """The context pack for /ask: exact graph queries if the question has
    conditions that can be checked, otherwise hybrid retrieval."""
    neighborhoods = {r["id"]: r["name"] for r in _rows(
        conn, "SELECT id, name FROM entities WHERE type = 'neighborhood'")}
    named = {r["id"]: r["name"] for r in _rows(
        conn, "SELECT id, name FROM entities WHERE type = 'owner' AND strpos(lower(%s), lower(name)) > 0",
        (question,))}
    filters = parse(question, neighborhoods, named)
    if filters.exact:
        return {"mode": "filter", "query": question, "understood_as": filters.describe(neighborhoods, named),
                **exact_search(conn, filters)}
    return {"mode": "search", "understood_as": None, **retrieve(conn, embedder, question, k)}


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
