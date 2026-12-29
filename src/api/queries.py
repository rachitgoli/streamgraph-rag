"""Read-only graph queries. Every edge and fact carries the event_id behind it.

Traversal rule: paths continue through properties and owners only.
Neighborhoods, schools and agents are included but never expanded, because
they are hubs: going through a neighborhood would reach every property in it.
So depth 2 from a property is its owners, neighborhood, schools and agent,
then the owners' other properties and co-investors.
"""
from __future__ import annotations

import psycopg
from psycopg.rows import dict_row

MAX_DEPTH = 4
DEFAULT_MAX_NODES = 100
MAX_NODES = 500

# Current edges only (valid_to IS NULL), followed in both directions. UNION
# drops repeated (id, depth) pairs, so cycles end at the depth limit.
TRAVERSAL = """
WITH RECURSIVE walk (id, depth) AS (
    SELECT %(start)s::text, 0
  UNION
    SELECT step.id, walk.depth + 1
    FROM walk
    JOIN entities here ON here.id = walk.id
    CROSS JOIN LATERAL (
        SELECT dst AS id FROM edges WHERE src = walk.id AND valid_to IS NULL
        UNION ALL
        SELECT src FROM edges WHERE dst = walk.id AND valid_to IS NULL
    ) AS step
    WHERE walk.depth < %(depth)s
      AND (walk.depth = 0 OR here.type IN ('property', 'owner'))
)
SELECT e.id, e.type, e.name, min(walk.depth) AS depth
FROM walk JOIN entities e ON e.id = walk.id
GROUP BY e.id
ORDER BY depth, array_position(ARRAY['owner', 'property', 'neighborhood', 'school', 'agent'], e.type), e.id
LIMIT %(limit)s
"""


def _rows(conn: psycopg.Connection, sql: str, params=None) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(sql, params).fetchall()


def _entity(conn: psycopg.Connection, entity_id: str, entity_type: str) -> dict | None:
    rows = _rows(conn, "SELECT id, name FROM entities WHERE id = %s AND type = %s", (entity_id, entity_type))
    return rows[0] if rows else None


def _stream_time(conn: psycopg.Connection):
    """Newest event applied: "now" as far as the graph knows."""
    return _rows(conn, "SELECT max(max_event_time) AS t FROM stream_watermarks")[0]["t"]


def current_facts(conn: psycopg.Connection, entity_ids: list[str]) -> dict[str, dict]:
    """Latest value of each attribute, minus values that no longer apply."""
    facts: dict[str, dict] = {entity_id: {} for entity_id in entity_ids}
    for row in _rows(conn, """
        SELECT DISTINCT ON (entity_id, attribute) entity_id, attribute, value, event_id, valid_from
        FROM facts WHERE entity_id = ANY(%s)
        ORDER BY entity_id, attribute, valid_from DESC, event_id DESC
    """, (entity_ids,)):
        facts[row["entity_id"]][row["attribute"]] = {
            "value": row["value"], "event_id": row["event_id"], "since": row["valid_from"]}

    owned_since = {row["dst"]: row["since"] for row in _rows(conn, """
        SELECT dst, min(valid_from) AS since FROM edges
        WHERE relation = 'OWNS' AND valid_to IS NULL AND dst = ANY(%s) GROUP BY dst
    """, (entity_ids,))}
    for entity_id, attributes in facts.items():
        # Rent agreed by a previous owner says nothing about the current one.
        if "rent" in attributes and entity_id in owned_since and attributes["rent"]["since"] < owned_since[entity_id]:
            del attributes["rent"]
        if attributes.get("status", {}).get("value") == "sold":
            attributes.pop("list_price", None)
    return facts


def neighborhood(conn: psycopg.Connection, property_id: str, depth: int, max_nodes: int) -> dict | None:
    if not _entity(conn, property_id, "property"):
        return None
    nodes = _rows(conn, TRAVERSAL, {"start": property_id, "depth": depth, "limit": max_nodes + 1})
    truncated = len(nodes) > max_nodes
    nodes = nodes[:max_nodes]
    ids = [node["id"] for node in nodes]
    facts = current_facts(conn, ids)
    edges = _rows(conn, """
        SELECT src, relation, dst, event_id, valid_from AS since FROM edges
        WHERE valid_to IS NULL AND src = ANY(%(ids)s) AND dst = ANY(%(ids)s)
        ORDER BY relation, src, dst
    """, {"ids": ids})
    return {
        "property_id": property_id,
        "depth": depth,
        "max_nodes": max_nodes,
        "truncated": truncated,
        "stream_time": _stream_time(conn),
        "nodes": [{**node, "facts": facts[node["id"]]} for node in nodes],
        "edges": edges,
    }


def portfolio(conn: psycopg.Connection, owner_id: str) -> dict | None:
    owner = _entity(conn, owner_id, "owner")
    if not owner:
        return None
    holdings = _rows(conn, """
        SELECT own.dst AS property_id, p.name AS address, hood.name AS neighborhood,
               own.valid_from AS owned_since, own.event_id AS ownership_event_id
        FROM edges own
        JOIN entities p ON p.id = own.dst
        LEFT JOIN LATERAL (
            SELECT n.name FROM edges i JOIN entities n ON n.id = i.dst
            WHERE i.src = own.dst AND i.relation = 'IN' AND i.valid_to IS NULL LIMIT 1
        ) hood ON true
        WHERE own.src = %s AND own.relation = 'OWNS' AND own.valid_to IS NULL
        ORDER BY own.valid_from DESC, own.dst
    """, (owner_id,))
    ids = [h["property_id"] for h in holdings]
    facts = current_facts(conn, ids + [owner_id])

    co_owners: dict[str, list] = {}
    for row in _rows(conn, """
        SELECT own.dst, e.id, e.name FROM edges own JOIN entities e ON e.id = own.src
        WHERE own.relation = 'OWNS' AND own.valid_to IS NULL AND own.dst = ANY(%s) AND own.src <> %s
        ORDER BY e.id
    """, (ids, owner_id)):
        co_owners.setdefault(row["dst"], []).append({"id": row["id"], "name": row["name"]})

    by_neighborhood: dict[str, int] = {}
    total_value = total_rent = rented = 0
    for holding in holdings:
        known = facts[holding["property_id"]]
        # Most recent valuation: a sale price or a tax assessment.
        valuations = [(known[a]["since"], a == "sale_price", a) for a in ("sale_price", "assessed_value") if a in known]
        value = None
        if valuations:
            basis = max(valuations)[2]
            value = {**known[basis], "basis": basis}
            total_value += value["value"]
        rent = known.get("rent")
        if rent:
            total_rent += rent["value"]
            rented += 1
        hood = holding["neighborhood"] or "unknown"
        by_neighborhood[hood] = by_neighborhood.get(hood, 0) + 1
        holding.update(value=value, monthly_rent=rent, co_owners=co_owners.get(holding["property_id"], []))

    return {
        "owner_id": owner_id,
        "name": owner["name"],
        "kind": facts[owner_id].get("kind", {}).get("value"),
        "property_count": len(holdings),
        # Co-owned properties are counted in full for each owner.
        "total_value": total_value,
        "total_monthly_rent": total_rent,
        "rented_count": rented,
        "by_neighborhood": dict(sorted(by_neighborhood.items(), key=lambda item: (-item[1], item[0]))),
        "stream_time": _stream_time(conn),
        "properties": holdings,
    }


def buyers(conn: psycopg.Connection, neighborhood_id: str, days: int, kind: str | None, limit: int) -> dict | None:
    """Who bought the most here lately. Counts sales, not the initial county roll."""
    hood = _entity(conn, neighborhood_id, "neighborhood")
    if not hood:
        return None
    now = _stream_time(conn)
    rows = _rows(conn, """
        SELECT o.src AS owner_id, e.name, k.kind,
               count(*) AS purchases,
               count(*) FILTER (WHERE o.valid_to IS NULL) AS still_owned,
               sum((price.value #>> '{}')::bigint)::bigint AS total_paid,
               max(o.valid_from) AS latest_purchase,
               array_agg(o.event_id ORDER BY o.valid_from) AS event_ids
        FROM edges o
        JOIN facts price ON price.entity_id = o.dst AND price.attribute = 'sale_price'
                        AND price.event_id = o.event_id
        JOIN edges i ON i.src = o.dst AND i.relation = 'IN' AND i.dst = %(hood)s AND i.valid_to IS NULL
        JOIN entities e ON e.id = o.src
        LEFT JOIN LATERAL (
            SELECT value #>> '{}' AS kind FROM facts
            WHERE entity_id = o.src AND attribute = 'kind' ORDER BY valid_from DESC LIMIT 1
        ) k ON true
        WHERE o.relation = 'OWNS'
          AND o.valid_from >= %(now)s::timestamptz - make_interval(days => %(days)s)
          AND (%(kind)s::text IS NULL OR k.kind = %(kind)s)
        GROUP BY o.src, e.name, k.kind
        ORDER BY purchases DESC, total_paid DESC, o.src
        LIMIT %(limit)s
    """, {"hood": neighborhood_id, "now": now, "days": days, "kind": kind, "limit": limit})
    return {"neighborhood_id": neighborhood_id, "name": hood["name"], "days": days, "stream_time": now, "buyers": rows}
