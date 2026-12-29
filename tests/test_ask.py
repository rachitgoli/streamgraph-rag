"""POST /ask against real Postgres, with the graph built by the real processor."""
from __future__ import annotations

from dataclasses import replace

import pytest

pytest.importorskip("psycopg")
from fastapi.testclient import TestClient

from src import demo
from src.api import generator as generators
from src.api.main import app, connection, get_embedder, get_generator, open_connection
from src.api.question import Filters, parse
from src.config import database_url
from src.schema import Ref
from tests.test_embeddings import WordEmbedder
from tests.test_processor import AGENT, assessed, event, postgres_store, run, sold

QUESTION = demo.QUESTION
ASHBURN = Ref("hood-ashburn", "Ashburn")
RESTON = Ref("hood-reston", "Reston")
BIG = Ref("owner-big", "Potomac Homes LLC", "llc")      # 6 rentals
SMALL = Ref("owner-small", "Summit Homes LLC", "llc")   # 4 rentals: one short
PERSON = Ref("owner-person", "Ada Abbott", "person")    # 5 rentals, not an LLC
DAY = 24 * 60


def home(n: int, town: str = "Ashburn") -> Ref:
    return Ref(f"prop-{n}", f"{n} Alder Ct, {town}, VA")


def listing(n: int, minutes: float, amount: int = 600_000):
    return event("listing_created", f"list-{n}", minutes, property_ref=home(n),
                 neighborhood=ASHBURN, agent=AGENT, amount=amount)


def cut(n: int, minutes: float, amount: int = 570_000, event_id: str | None = None):
    return event("price_changed", event_id or f"cut-{n}", minutes, property_ref=home(n), amount=amount)


def market():
    """Three owners, each with one Ashburn home for sale; the rest in Reston.
    Only BIG's home (prop-1) can ever match the demo question."""
    owned = {BIG: [1, 11, 12, 13, 14, 15], SMALL: [2, 21, 22, 23], PERSON: [3, 31, 32, 33, 34]}
    events, minutes = [], 0.0
    for owner, numbers in owned.items():
        for n in numbers:
            in_ashburn = n in (1, 2, 3)
            events.append(assessed(f"tax-{n}", minutes, property_ref=home(n, "Ashburn" if in_ashburn else "Reston"),
                                   neighborhood=ASHBURN if in_ashburn else RESTON, owners=(owner,)))
            events.append(event("rent_listed", f"rent-{n}", minutes + 0.01,
                                property_ref=home(n), amount=2000))
            minutes += 0.02
    events += [listing(n, 1 + n / 100) for n in (1, 2, 3)]
    events += [cut(2, 2), cut(3, 2.1)]
    return events


@pytest.fixture
def api():
    with postgres_store() as store:
        schema = store.conn.execute("SELECT current_schema()").fetchone()[0]

        def test_connection():
            yield from open_connection(database_url(), options=f"-c search_path={schema},public")

        app.dependency_overrides[connection] = test_connection
        app.dependency_overrides[get_embedder] = WordEmbedder
        try:
            yield TestClient(app), store
        finally:
            app.dependency_overrides.clear()


@pytest.fixture
def graph(api):
    client, store = api
    run(store, market(), embedder=WordEmbedder())
    return client, store


def ask(client, question=QUESTION) -> dict:
    response = client.post("/ask", json={"question": question})
    assert response.status_code == 200, response.text
    return response.json()


def cited(body) -> set[str]:
    return {c["event_id"] for c in body["citations"]}


def assert_grounded(body, store):
    """Every [n] has a source, and every source is an event that was applied."""
    refs = [c["ref"] for c in body["citations"]]
    assert generators.cited_refs(body["answer"]) == set(refs)
    assert cited(body) <= store.ledger()


# --- the demo ---

def test_a_price_cut_changes_the_answer_and_its_citations(graph):
    client, store = graph
    before = ask(client)
    assert before["answer"].startswith("No home matches")
    assert before["citations"] == []
    assert before["understood_as"] == (
        "homes in Ashburn · asking price cut in the last 7 days · owner is an LLC · owner has 5+ rentals")

    run(store, [cut(1, 3, event_id="price-cut-now")])
    after = ask(client)

    assert after["answer"].startswith("1 home matches")
    assert "1 Alder Ct, Ashburn [" in after["answer"]
    assert "from $600,000 to $570,000 (5.0% lower)" in after["answer"]
    assert "Owner: Potomac Homes LLC, an LLC [" in after["answer"]
    assert "6 rented homes, $12,000 a month in total [" in after["answer"]
    assert "Summit Homes" not in after["answer"] and "Ada Abbott" not in after["answer"]
    # The two prices, plus ownership and rent for each of the six rentals.
    assert {"price-cut-now", "list-1", "tax-1", "rent-1", "tax-15", "rent-15"} <= cited(after)
    assert_grounded(after, store)


def test_the_demo_script_runs_the_story(graph):
    client, store = graph
    printed: list[str] = []
    schema = store.conn.execute("SELECT current_schema()").fetchone()[0]

    def connect():
        import psycopg
        return psycopg.connect(database_url(), options=f"-c search_path={schema},public")

    def publish(injected):
        assert run(store, [injected])[0] == ["applied"]  # not dead-lettered as late

    before, after = demo.story(lambda q: ask(client, q), connect, publish, out=printed.append)

    assert before["citations"] == []
    [injected] = [e for e in cited(after) if e.startswith("demo-price-cut-")]
    assert injected in printed[-1] and "Sources" in "\n".join(printed)


def test_the_demo_lists_the_home_first_if_it_is_not_for_sale(graph):
    client, store = graph
    run(store, [sold("sold-1", minutes=3, property_ref=home(1), buyers=(BIG,), amount=600_000)])
    run(store, [event("rent_listed", "rent-again", 3.1, property_ref=home(1), amount=2100)])
    events = demo.plan_price_cut(store.conn, "x")
    assert [e.event_type for e in events] == ["listing_created", "price_changed"]
    run(store, events)
    assert {"demo-listing-x", "demo-price-cut-x"} <= cited(ask(client))


# --- what counts ---

def test_a_cut_older_than_the_window_does_not_count(graph):
    client, store = graph
    run(store, [cut(1, 3), assessed("later", 9 * DAY, property_ref=home(99), neighborhood=ASHBURN)])
    assert ask(client)["answer"].startswith("No home matches")
    assert ask(client, QUESTION.replace("this week", "this month"))["answer"].startswith("1 home matches")


@pytest.mark.parametrize("then", [
    [cut(1, 4, amount=590_000, event_id="raised")],                      # raised again
    [sold("sold-1", 4, property_ref=home(1), buyers=(PERSON,))],          # no longer for sale
    [replace(listing(1, 4, amount=500_000), event_id="relist")],
], ids=["price raised", "sold", "relisted"])
def test_a_cut_that_no_longer_holds_drops_out(graph, then):
    client, store = graph
    run(store, [cut(1, 3)])
    assert "cut-1" in cited(ask(client))
    run(store, then)
    assert ask(client)["answer"].startswith("No home matches")


def test_one_more_rental_brings_the_smaller_llc_in(graph):
    client, store = graph
    assert "cut-2" not in cited(ask(client))
    run(store, [assessed("tax-24", 3, property_ref=home(24), owners=(SMALL,)),
                event("rent_listed", "rent-24", 3.1, property_ref=home(24), amount=1800)])
    body = ask(client)
    assert {"cut-2", "rent-24"} <= cited(body) and "cut-3" not in cited(body)


# --- other questions ---

def test_owner_question_without_a_price_cut(graph):
    client, store = graph
    body = ask(client, "Which LLCs have 5+ rentals?")
    assert body["answer"].startswith("1 owner matches")
    assert "Potomac Homes LLC" in body["answer"] and "Summit" not in body["answer"]
    assert_grounded(body, store)


def test_owner_named_in_the_question_is_looked_up(graph):
    client, store = graph
    body = ask(client, "What does summit homes llc own?")
    assert body["mode"] == "filter"
    assert "Summit Homes LLC, an LLC" in body["answer"] and "4 matching homes" in body["answer"]
    assert_grounded(body, store)


def test_open_question_uses_hybrid_retrieval(graph):
    client, store = graph
    body = ask(client, "a condo in Reston")
    assert body["mode"] == "search" and body["understood_as"] is None
    assert "not a complete list" in body["answer"]
    assert "The same owner also holds" in body["answer"]  # from traversal
    assert_grounded(body, store)


def test_same_question_same_answer(graph):
    client, _ = graph
    assert ask(client, "a condo in Reston") == ask(client, "a condo in Reston")


@pytest.mark.parametrize("question", [QUESTION, "a condo in Reston"])
def test_an_empty_graph_says_so(api, question):
    body = ask(api[0], question)
    assert "graph is empty" in body["answer"] and body["citations"] == []


def test_blank_question_is_rejected(api):
    assert api[0].post("/ask", json={"question": ""}).status_code == 422


# --- question parsing ---

HOODS = {"hood-ashburn": "Ashburn", "hood-reston": "Reston"}


@pytest.mark.parametrize("question, expected", [
    (QUESTION, Filters(("hood-ashburn",), owner_kind="llc", min_rentals=5, price_cut=True, days=7)),
    ("Price cuts on condos in Reston in the last 3 weeks",
     Filters(("hood-reston",), ("condo",), price_cut=True, days=21)),
    ("Who lowered their asking price today?", Filters(price_cut=True, days=1)),
    ("townhomes with a price reduction", Filters(property_types=("townhouse",), price_cut=True)),
    ("owners with at least 3 rental properties", Filters(min_rentals=3)),
    ("individuals with more than 2 rentals", Filters(owner_kind="person", min_rentals=3)),
    ("homes near good schools", Filters()),
])
def test_parse(question, expected):
    assert parse(question, HOODS, {}) == expected


def test_words_inside_an_owner_name_are_not_conditions():
    found = parse("What does Lower Price Townhomes LLC own?", HOODS, {"o": "Lower Price Townhomes LLC"})
    assert found == Filters(owner_ids=("o",))


# --- generators ---

class Scripted(generators.OllamaGenerator):
    def __init__(self, reply):
        super().__init__("http://unused", "test")
        self.reply = reply

    def complete(self, prompt):
        self.prompt = prompt
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def ask_with(client, backend):
    app.dependency_overrides[get_generator] = lambda: backend
    return ask(client)


def test_ollama_answer_keeps_only_the_sources_it_cites(graph):
    client, store = graph
    run(store, [cut(1, 3)])
    model = Scripted("Potomac Homes LLC cut a price to $570,000 [2].")
    body = ask_with(client, model)
    assert (body["generator"], body["warnings"]) == ("ollama", [])
    assert [c["ref"] for c in body["citations"]] == [2]
    assert QUESTION in model.prompt and "$600,000" in model.prompt


@pytest.mark.parametrize("reply, why", [
    ("A price was cut.", "citations"),
    ("A price was cut [999].", "citations"),
    ("It now asks $123,000 [1].", "amounts"),
    (generators.GeneratorUnavailable("connection refused"), "connection refused"),
])
def test_unusable_model_answers_fall_back_to_the_mock(graph, reply, why):
    client, store = graph
    run(store, [cut(1, 3)])
    body = ask_with(client, Scripted(reply))
    assert body["generator"] == "mock" and why in body["warnings"][0]
    assert "cut-1" in cited(body)


def test_the_model_is_not_used_for_open_questions(graph):
    model = Scripted("Every one of these is a perfect match [1].")
    app.dependency_overrides[get_generator] = lambda: model
    body = ask(graph[0], "a condo in Reston")
    assert body["generator"] == "mock" and "open questions" in body["warnings"][0]
    assert not hasattr(model, "prompt")  # not even loaded


def test_api_backend_is_a_stub(graph):
    body = ask_with(graph[0], generators.make_generator("api"))
    assert body["generator"] == "mock" and "stub" in body["warnings"][0]


def test_an_unreachable_ollama_is_reported():
    with pytest.raises(generators.GeneratorUnavailable):
        generators.OllamaGenerator("http://127.0.0.1:9", "x", timeout=2).complete("hi")


def test_backend_comes_from_the_environment(monkeypatch):
    assert generators.make_generator().name == "mock"
    monkeypatch.setenv("GENERATOR_BACKEND", "ollama")
    assert generators.make_generator().name == "ollama"
    with pytest.raises(ValueError):
        generators.make_generator("gpt")


def test_citation_ranges_round_trip():
    assert generators.marker([5, 3, 4, 9, 3]) == "[3–5, 9]"
    assert generators.cited_refs("a [3–5, 9] b [1][2] c [not]") == {1, 2, 3, 4, 5, 9}
