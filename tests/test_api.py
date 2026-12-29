"""API tests against real Postgres in a throwaway schema (skipped without it).

The graph is built by the real processor from events, not by hand-written SQL.
"""
from __future__ import annotations

from itertools import islice

import pytest

pytest.importorskip("psycopg")
from fastapi.testclient import TestClient

from src.api.main import app, connection, open_connection
from src.config import database_url
from src.schema import Ref
from src.simulator.generator import SimConfig, Simulator
from tests.test_processor import (
    ADA, BOB, CAT, HOME, assessed, event, postgres_store, run, sold,
)

SECOND = Ref("prop-2", "200 Alder Ct, Reston, VA")
NEIGHBOR = Ref("prop-3", "300 Alder Ct, Reston, VA")
DAY = 24 * 60


@pytest.fixture
def api():
    with postgres_store() as store:
        schema = store.conn.execute("SELECT current_schema()").fetchone()[0]

        def test_connection():
            yield from open_connection(database_url(), options=f"-c search_path={schema},public")

        app.dependency_overrides[connection] = test_connection
        try:
            yield TestClient(app), store
        finally:
            app.dependency_overrides.clear()


@pytest.fixture
def graph(api):
    """Ada owns two Reston properties; Cat owns a third next door."""
    client, store = api
    run(store, [
        assessed("tax-1"),
        assessed("tax-2", minutes=0.1, property_ref=SECOND),
        assessed("tax-3", minutes=0.2, property_ref=NEIGHBOR, owners=(CAT,)),
    ])
    return client, store


def get(client, url, status=200):
    response = client.get(url)
    assert response.status_code == status, response.text
    return response.json()


def depths(body):
    return {node["id"]: node["depth"] for node in body["nodes"]}


def node(body, node_id):
    return next(n for n in body["nodes"] if n["id"] == node_id)


def cited(body):
    ids = {edge["event_id"] for edge in body["edges"]}
    return ids | {fact["event_id"] for n in body["nodes"] for fact in n["facts"].values()}


# --- neighborhood ---

def test_depth_2_reaches_the_owners_other_properties(graph):
    client, store = graph
    body = get(client, "/property/prop-1/neighborhood?depth=2")
    assert depths(body) == {
        "prop-1": 0, "owner-a": 1, "hood-reston": 1, "school-reston-1": 1, "prop-2": 2,
    }
    assert body["truncated"] is False
    assert ("owner-a", "OWNS", "prop-2") in {(e["src"], e["relation"], e["dst"]) for e in body["edges"]}
    assert node(body, "prop-1")["facts"]["assessed_value"]["event_id"] == "tax-1"
    assert cited(body) == {"tax-1", "tax-2"} <= store.ledger()


def test_depth_1_is_only_the_direct_neighbors(graph):
    client, _ = graph
    assert set(depths(get(client, "/property/prop-1/neighborhood?depth=1"))) == {
        "prop-1", "owner-a", "hood-reston", "school-reston-1"}


def test_paths_do_not_run_through_neighborhoods_or_schools(graph):
    client, _ = graph
    reached = depths(get(client, "/property/prop-1/neighborhood?depth=4"))
    assert "prop-3" not in reached and "owner-c" not in reached


def test_node_cap_keeps_the_closest_nodes(api):
    client, store = api
    run(store, [assessed(f"tax-{i}", minutes=i / 10, property_ref=Ref(f"prop-{i}", f"{i} Elm")) for i in range(1, 9)])
    body = get(client, "/property/prop-1/neighborhood?max_nodes=5")
    assert body["truncated"] is True
    assert set(depths(body)) == {"prop-1", "owner-a", "hood-reston", "school-reston-1", "prop-2"}
    kept = set(depths(body))
    assert all(e["src"] in kept and e["dst"] in kept for e in body["edges"])


def test_the_answer_changes_after_a_sale(graph):
    client, store = graph
    assert "owner-a" in depths(get(client, "/property/prop-1/neighborhood"))

    run(store, [sold("sold-1", minutes=1, buyers=(BOB,))])

    body = get(client, "/property/prop-1/neighborhood")
    assert depths(body)["owner-b"] == 1
    assert "owner-a" not in depths(body) and "prop-2" not in depths(body)
    assert node(body, "prop-1")["facts"]["sale_price"]["event_id"] == "sold-1"
    assert get(client, "/owner/owner-a/portfolio")["property_count"] == 1
    assert get(client, "/owner/owner-b/portfolio")["property_count"] == 1


# --- portfolio ---

def test_portfolio_totals_and_citations(graph):
    client, store = graph
    run(store, [
        event("rent_listed", "rent-1", 1, amount=2400),
        event("rent_listed", "rent-2", 2, amount=1900, property_ref=SECOND),
        event("rent_changed", "rent-3", 3, amount=2500),
    ])
    body = get(client, "/owner/owner-a/portfolio")
    assert (body["name"], body["kind"]) == (ADA.name, "person")
    assert (body["property_count"], body["total_value"]) == (2, 800_000)
    assert (body["total_monthly_rent"], body["rented_count"]) == (4400, 2)
    assert body["by_neighborhood"] == {"Reston": 2}
    first = next(p for p in body["properties"] if p["property_id"] == "prop-1")
    assert first["ownership_event_id"] == "tax-1"
    assert (first["value"]["basis"], first["value"]["event_id"]) == ("assessed_value", "tax-1")
    assert first["monthly_rent"]["event_id"] == "rent-3"


def test_value_is_the_most_recent_sale_or_assessment(graph):
    client, store = graph
    run(store, [sold("sold-1", minutes=1, amount=440_000)])
    [home] = get(client, "/owner/owner-b/portfolio")["properties"]
    assert (home["value"]["basis"], home["value"]["value"]) == ("sale_price", 440_000)
    run(store, [assessed("tax-9", minutes=2, owners=(BOB,), amount=455_000)])
    [home] = get(client, "/owner/owner-b/portfolio")["properties"]
    assert (home["value"]["basis"], home["value"]["value"]) == ("assessed_value", 455_000)


def test_rent_from_a_previous_owner_is_not_counted(graph):
    client, store = graph
    run(store, [event("rent_listed", "rent-1", 1, amount=2400), sold("sold-1", minutes=2)])
    assert get(client, "/owner/owner-b/portfolio")["total_monthly_rent"] == 0
    assert "rent" not in node(get(client, "/property/prop-1/neighborhood"), "prop-1")["facts"]

    run(store, [event("rent_listed", "rent-2", 3, amount=2700)])
    assert get(client, "/owner/owner-b/portfolio")["total_monthly_rent"] == 2700


def test_co_owned_property_names_the_other_owner(graph):
    client, store = graph
    run(store, [sold("sold-1", minutes=1, buyers=(BOB, CAT))])
    bob = get(client, "/owner/owner-b/portfolio")
    assert bob["properties"][0]["co_owners"] == [{"id": "owner-c", "name": CAT.name}]
    assert bob["total_value"] == 440_000


# --- buyers ---

def test_buyers_counts_sales_in_the_window(graph):
    client, store = graph
    assert get(client, "/neighborhood/hood-reston/buyers")["buyers"] == []  # county roll is not buying
    run(store, [
        sold("sold-old", minutes=1, buyers=(CAT,), amount=300_000),
        sold("sold-1", minutes=4 * DAY, buyers=(BOB,), amount=440_000),
        sold("sold-2", minutes=4 * DAY + 1, buyers=(BOB,), amount=500_000, property_ref=SECOND),
    ])
    top, other = get(client, "/neighborhood/hood-reston/buyers")["buyers"]
    assert (top["owner_id"], top["kind"], top["purchases"], top["still_owned"]) == ("owner-b", "llc", 2, 2)
    assert (top["total_paid"], top["event_ids"]) == (940_000, ["sold-1", "sold-2"])
    assert (other["owner_id"], other["still_owned"]) == ("owner-c", 0)  # since resold to Bob

    recent = get(client, "/neighborhood/hood-reston/buyers?days=1")["buyers"]
    assert [b["owner_id"] for b in recent] == ["owner-b"]
    llcs = get(client, "/neighborhood/hood-reston/buyers?kind=llc")["buyers"]
    assert [b["owner_id"] for b in llcs] == ["owner-b"]


# --- errors ---

@pytest.mark.parametrize("url", [
    "/property/nope/neighborhood",
    "/property/owner-a/neighborhood",
    "/owner/prop-1/portfolio",
    "/neighborhood/prop-1/buyers",
])
def test_unknown_or_wrong_type_is_404(graph, url):
    get(graph[0], url, status=404)


@pytest.mark.parametrize("query", ["depth=0", "depth=5", "max_nodes=0", "max_nodes=501"])
def test_limits_are_enforced(graph, query):
    get(graph[0], f"/property/{HOME.id}/neighborhood?{query}", status=422)


# --- against simulator ground truth ---

def test_portfolios_match_the_simulated_history(api):
    client, store = api
    events = list(islice(Simulator(SimConfig(n_properties=80)).events(), 900))
    run(store, events)
    owners = {}
    for e in events:
        if e.owners:
            owners[e.property_ref.id] = [o.id for o in e.owners]
    holdings: dict[str, set[str]] = {}
    for property_id, ids in owners.items():
        for owner_id in ids:
            holdings.setdefault(owner_id, set()).add(property_id)

    largest = sorted(holdings, key=lambda o: (-len(holdings[o]), o))[:10]
    for owner_id in largest:
        body = get(client, f"/owner/{owner_id}/portfolio")
        assert {p["property_id"] for p in body["properties"]} == holdings[owner_id]

    start = next(iter(holdings[largest[0]]))
    body = get(client, f"/property/{start}/neighborhood?depth=4&max_nodes=500")
    assert cited(body) <= store.ledger()
