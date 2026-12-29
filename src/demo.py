"""The product demo, in the terminal.

    make demo                   # ask, inject a price cut, ask again
    make ask Q="..."            # ask one question

Needs `make serve`; the demo also needs `make process` and a filled graph.
The injected events are written to your graph like any other event.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import textwrap
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta

import psycopg

from src.api.queries import _rows, _stream_time, current_facts
from src.api.question import Filters
from src.api.retrieval import find_matches, price_cuts
from src.config import database_url
from src.schema import LISTING_CREATED, PRICE_CHANGED, Event, Ref

QUESTION = "Which Ashburn properties dropped price this week and are owned by LLCs with 5+ rentals?"
HOOD = "hood-ashburn"
SHOWN_SOURCES = 8


def render(result: dict, show_all: bool = False) -> str:
    lines = [f"Q: {result['question']}", ""]
    for line in result["answer"].splitlines():
        # Wrapped text lines up under its own start, past a "1. " if there is one.
        indent = re.match(r"\s*(?:\d+\. )?", line).end()
        lines += textwrap.wrap(line, 100, subsequent_indent=" " * indent) or [""]
    citations = result["citations"]
    if citations:
        lines += ["", "Sources"]
        for source in citations if show_all else citations[:SHOWN_SOURCES]:
            at = datetime.fromisoformat(source["at"])
            lines.append(f"  [{source['ref']}] {source['event_id']}  {at:%Y-%m-%d}  {'; '.join(source['shows'])}")
        hidden = len(citations) - SHOWN_SOURCES
        if hidden > 0 and not show_all:
            lines.append(f"  ... and {hidden} more events (--all lists them)")
    lines += [f"Warning: {warning}" for warning in result["warnings"]]
    return "\n".join(lines)


def plan_price_cut(conn: psycopg.Connection, suffix: str) -> list[Event]:
    """Events that make one more Ashburn home match the demo question: a price
    cut, preceded by a listing if the chosen home is not for sale."""
    now = _stream_time(conn)
    eligible = Filters(neighborhood_ids=(HOOD,), owner_kind="llc", min_rentals=5)
    homes = sorted(match["property_id"] for match in find_matches(conn, eligible, now)[0])
    if not homes:
        raise SystemExit("No Ashburn home is owned by an LLC with 5+ rentals. Run `make simulate` first.")

    listed = {r["dst"] for r in _rows(
        conn, "SELECT dst FROM edges WHERE relation = 'LISTED' AND valid_to IS NULL AND dst = ANY(%s)", (homes,))}
    already = price_cuts(conn, 7, now)
    # Prefer a home that is not in the answer yet, and already listed.
    home = min(homes, key=lambda p: (p in already, p not in listed, p))

    facts = current_facts(conn, [home])[home]
    address = _rows(conn, "SELECT name FROM entities WHERE id = %s", (home,))[0]["name"]
    ref = Ref(home, address)
    events = []
    if home in listed and "list_price" in facts:
        asking = facts["list_price"]["value"]
    else:
        value = next(facts[a]["value"] for a in ("sale_price", "assessed_value") if a in facts)
        asking = round(value * 1.05, -3)
        agent = _rows(conn, "SELECT id, name FROM entities WHERE type = 'agent' ORDER BY id LIMIT 1")[0]
        hood = _rows(conn, "SELECT id, name FROM entities WHERE id = %s", (HOOD,))[0]
        events.append(Event(
            f"demo-listing-{suffix}", now + timedelta(minutes=1), LISTING_CREATED, ref,
            neighborhood=Ref(hood["id"], hood["name"]), agent=Ref(agent["id"], agent["name"]), amount=int(asking)))
    events.append(Event(
        f"demo-price-cut-{suffix}", now + timedelta(minutes=2), PRICE_CHANGED, ref,
        amount=int(round(asking * 0.95, -3))))
    return events


def story(
    ask: Callable[[str], dict],
    connect: Callable[[], psycopg.Connection],
    publish: Callable[[Event], None],
    out: Callable[[str], None] = print,
    show_all: bool = False,
) -> tuple[dict, dict]:
    """Ask, change the world, ask again. `publish` returns once the event is applied."""
    out("━━ 1. Ask ━━")
    before = ask(QUESTION)
    out(render(before, show_all))

    out("\n━━ 2. Something happens ━━")
    with connect() as conn:
        events = plan_price_cut(conn, uuid.uuid4().hex[:8])
    for event in events:
        what = "lists it for" if event.event_type == LISTING_CREATED else "cuts the asking price to"
        out(f"{event.property_ref.name.split(',')[0]}: the seller {what} ${event.amount:,}  ({event.event_id})")
        publish(event)

    out("\n━━ 3. Ask again ━━")
    after = ask(QUESTION)
    out(render(after, show_all))

    seen = {c["event_id"] for c in before["citations"]}
    new = [c["event_id"] for c in after["citations"] if c["event_id"] not in seen]
    injected = [e.event_id for e in events if e.event_id in new]
    out(f"\n{len(new)} citations are new, including the injected: {', '.join(injected) or 'none'}")
    return before, after


def _ask_http(base: str, question: str) -> dict:
    request = urllib.request.Request(
        f"{base}/ask", data=json.dumps({"question": question}).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"The API returned {exc.code}: {exc.read().decode(errors='replace')}")
    except urllib.error.URLError as exc:
        raise SystemExit(f"Cannot reach the API at {base} ({exc.reason}). Is `make serve` running?")


def _publisher(bootstrap: str, topic: str) -> Callable[[Event], None]:
    from confluent_kafka import Producer

    producer = Producer({"bootstrap.servers": bootstrap})

    def publish(event: Event) -> None:
        producer.produce(topic, key=event.property_ref.id, value=event.to_json())
        if producer.flush(10):
            raise SystemExit("Could not reach Redpanda. Is `make up` running?")
        with psycopg.connect(database_url(), autocommit=True) as conn:
            for _ in range(100):
                if conn.execute("SELECT 1 FROM processed_events WHERE event_id = %s", (event.event_id,)).fetchone():
                    return
                time.sleep(0.3)
        raise SystemExit("The event was not applied within 30 s. Is `make process` running?")

    return publish


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Ask the graph, or run the price cut demo.")
    parser.add_argument("question", nargs="?", help="omit to run the demo")
    parser.add_argument("--all", action="store_true", help="list every source")
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--topic", default="raw-events")
    parser.add_argument("--bootstrap", default=os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092"))
    args = parser.parse_args(argv)

    def ask(question: str) -> dict:
        return _ask_http(args.api, question)

    if args.question:
        print(render(ask(args.question), args.all))
    else:
        story(ask, lambda: psycopg.connect(database_url()), _publisher(args.bootstrap, args.topic),
              show_all=args.all)


if __name__ == "__main__":
    main()
