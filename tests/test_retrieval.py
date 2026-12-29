"""Hybrid retrieval over a graph built by the real processor.

The two "why hybrid" tests run with the stand-in embedder and, if the model has
been downloaded, with real MiniLM.
"""
from __future__ import annotations

import pytest

from src.api.retrieval import expand, retrieve, vector_search
from src.embeddings import MiniLM
from src.schema import Ref
from tests.test_embeddings import WordEmbedder
from tests.test_processor import (
    ADA, BOB, CAT, assessed, event, listed, postgres_store, run, sold,
)

LEESBURG = Ref("hood-leesburg", "Leesburg")
LEESBURG_SCHOOL = Ref("school-leesburg-1", "Leesburg Sycamore Elementary")


def home(n, street="Alder Ct", town="Reston"):
    return Ref(f"prop-{n}", f"{n}00 {street}, {town}, VA")


def in_leesburg(event_id, minutes, ref, **fields):
    return assessed(event_id, minutes, property_ref=ref, neighborhood=LEESBURG,
                    schools=(LEESBURG_SCHOOL,), **fields)


@pytest.fixture(scope="module")
def minilm():
    try:
        return MiniLM(download=False)
    except (ImportError, OSError) as exc:
        pytest.skip(f"MiniLM is not downloaded: {exc}")


@pytest.fixture(params=["words", "minilm"])
def embedder(request):
    return WordEmbedder() if request.param == "words" else request.getfixturevalue("minilm")


@pytest.fixture
def pg():
    with postgres_store() as store:
        yield store


def ids(pack):
    return {p["property_id"] for p in pack["properties"]}


def reached_by(pack, property_id):
    return {how["via"] for p in pack["properties"] if p["property_id"] == property_id for how in p["found_by"]}


def facts(pack, subject=None, predicate=None, current=None):
    return [f for f in pack["facts"]
            if subject in (None, f["subject"]) and predicate in (None, f["predicate"])
            and current in (None, f["current"])]


def assert_all_cited(pack, store):
    assert pack["facts"]
    assert {f["event_id"] for f in pack["facts"]} <= store.ledger()


# --- why hybrid ---

def test_traversal_finds_the_same_llcs_home_that_vector_search_misses(pg, embedder):
    estate = home(9, "Kestrel Way", "Leesburg")
    run(pg, [
        assessed("tax-1", 0, property_ref=home(1), owners=(BOB,)),
        assessed("tax-2", 0.1, property_ref=home(2), owners=(ADA,)),
        assessed("tax-3", 0.2, property_ref=home(3), owners=(CAT,)),
        in_leesburg("tax-9", 0.3, estate, owners=(BOB,), property_type="single_family", amount=1_400_000),
    ], embedder=embedder)
    query = "condo in Reston"

    [vector] = embedder.encode([query])
    assert estate.id not in {hit["property_id"] for hit in vector_search(pg.conn, vector, k=3)}

    pack = retrieve(pg.conn, embedder, query, k=3)
    assert reached_by(pack, estate.id) == {"owner_portfolio"}
    assert {(f["object"], f["event_id"]) for f in facts(pack, BOB.id, "OWNS", current=True)} == {
        ("prop-1", "tax-1"), ("prop-9", "tax-9")}
    assert_all_cited(pack, pg)


def test_vector_search_finds_a_similar_home_that_traversal_misses(pg, embedder):
    twin = home(7, "Juniper Ln", "Leesburg")
    run(pg, [
        assessed("tax-1", 0, property_ref=home(1), owners=(ADA,)),
        assessed("tax-2", 0.1, property_ref=home(2), owners=(BOB,), property_type="single_family",
                 amount=1_200_000),
        in_leesburg("tax-7", 0.2, twin, owners=(CAT,)),
        event("rent_listed", "rent-1", 1, property_ref=home(1), amount=2200),
        event("rent_listed", "rent-7", 2, property_ref=twin, amount=2200),
        event("permit_filed", "permit-1", 3, property_ref=home(1), permit_type="rooftop deck"),
        event("permit_filed", "permit-7", 4, property_ref=twin, permit_type="rooftop deck"),
    ], embedder=embedder)

    assert twin.id not in ids(expand(pg.conn, ["prop-1"]))  # no shared owner or neighborhood

    pack = retrieve(pg.conn, embedder, "rented condo with a rooftop deck", k=2)
    assert {s["property_id"] for s in pack["seeds"]} == {"prop-1", twin.id}
    assert reached_by(pack, twin.id) == {"vector"}
    assert [f["event_id"] for f in facts(pack, twin.id, "rent", current=True)] == ["rent-7"]
    assert_all_cited(pack, pg)


# --- the context pack ---

def test_price_history_is_cited_and_marks_what_is_current(pg):
    run(pg, [
        assessed("tax-1"),
        event("rent_listed", "rent-1", 1, amount=2400),
        listed("list-1", minutes=2, amount=450_000),
        event("price_changed", "price-1", 3, amount=430_000),
        sold("sold-1", minutes=4, buyers=(BOB,), amount=425_000),
    ], embedder=WordEmbedder())
    pack = expand(pg.conn, ["prop-1"])

    history = [(f["predicate"], f["object"], f["event_id"], f["current"]) for f in pack["facts"]
               if f["subject"] == "prop-1" and isinstance(f["object"], int)]
    assert sorted(history) == [
        ("assessed_value", 400_000, "tax-1", True),
        ("list_price", 430_000, "price-1", False),
        ("list_price", 450_000, "list-1", False),
        ("rent", 2400, "rent-1", False),       # the previous owner's
        ("sale_price", 425_000, "sold-1", True),
    ]
    assert_all_cited(pack, pg)


def test_comps_are_recent_sales_of_the_same_type_in_the_neighborhood(pg):
    events = [assessed(f"tax-{n}", n / 10, property_ref=home(n), owners=(Ref(f"o-{n}", f"Owner {n}", "person"),))
              for n in (1, 2, 3)]
    events += [
        assessed("tax-4", 0.4, property_ref=home(4), owners=(ADA,), property_type="single_family"),
        in_leesburg("tax-5", 0.5, home(5, town="Leesburg"), owners=(CAT,)),
        sold("sold-2", minutes=1, property_ref=home(2)),
        sold("sold-4", minutes=2, property_ref=home(4)),
        sold("sold-5", minutes=3, property_ref=home(5, town="Leesburg")),
    ]
    run(pg, events, embedder=WordEmbedder())

    pack = expand(pg.conn, ["prop-1"])
    assert ids(pack) == {"prop-1", "prop-2"}  # 3 never sold, 4 is another type, 5 is elsewhere
    assert reached_by(pack, "prop-2") == {"neighborhood_comp"}
    assert [f["event_id"] for f in facts(pack, "prop-2", "sale_price")] == ["sold-2"]


def test_a_large_portfolio_is_capped_and_says_so(pg):
    run(pg, [assessed(f"tax-{n}", n / 10, property_ref=home(n), owners=(BOB,)) for n in range(1, 6)],
        embedder=WordEmbedder())
    pack = expand(pg.conn, ["prop-1"], max_portfolio=2)
    assert ids(pack) == {"prop-1", "prop-5", "prop-4"}  # newest first
    assert pack["truncated"] == [{"owner_portfolio": BOB.id, "shown": 2, "total": 4}]


def test_the_context_changes_after_a_sale(pg):
    embedder = WordEmbedder()
    run(pg, [assessed("tax-1"), assessed("tax-2", 0.1, property_ref=home(2))], embedder=embedder)
    before = expand(pg.conn, ["prop-1"])
    assert ids(before) == {"prop-1", "prop-2"}

    run(pg, [sold("sold-1", minutes=1, buyers=(BOB,))], embedder=embedder)
    after = expand(pg.conn, ["prop-1"])
    assert ids(after) == {"prop-1"}
    [owns] = [f for f in facts(after, predicate="OWNS") if f["object"] == "prop-1"]
    assert (owns["subject"], owns["event_id"]) == (BOB.id, "sold-1")
    assert after["names"][BOB.id] == BOB.name


def test_an_empty_graph_gives_an_empty_pack(pg):
    pack = retrieve(pg.conn, WordEmbedder(), "anything")
    assert (pack["seeds"], pack["properties"], pack["facts"]) == ([], [], [])
