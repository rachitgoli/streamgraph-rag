# streamgraph-rag

A real-time streaming GraphRAG system for investment real estate: live
listing, sale, rent, tax and permit events flow through Redpanda (Kafka API)
into a stateful processor that incrementally maintains a knowledge graph
(entities, edges and facts in Postgres/pgvector). Hybrid retrieval — vector
search to find entities, graph traversal to pull their neighborhood — feeds
a generator that answers with citations back to specific events. A trained
GraphSAGE link-prediction model runs on the same live graph for predicted
links and entity resolution.

Ask a question, inject new events, ask again — the answer changes.

## Why this exists

Most GraphRAG demos index a static document corpus in batch. StreamGraph
treats the graph as a streaming materialized view: effectively-once
ingestion with dedup, late-event handling, incremental entity resolution,
and an eval harness that measures retrieval quality as the graph evolves.

## Domain

| Nodes | Edges |
|---|---|
| Property, Owner (person or LLC), Neighborhood, School, Agent | Owner `OWNS` Property · Property `IN` Neighborhood · Property `NEAR` School · Agent `LISTED` Property · Owner `CO_INVESTS_WITH` Owner |

Events: `tax_assessed`, `listing_created`, `price_changed`, `status_changed`
(active / pending / sold), `rent_listed`, `rent_changed`, `permit_filed`.

**The data is synthetic.** A seeded simulator generates a Northern Virginia
market (Ashburn, Reston, Herndon, Sterling, Leesburg, Centreville, Chantilly,
Fairfax) with landlords, flippers and owner-occupants. Every address, name,
school and price is invented; prices are not market statistics. See
[Plugging in real data](docs/DESIGN.md#plugging-in-real-data).

## Architecture

```
event simulator ──► Redpanda topic: raw-events
                         │
                         ▼
                   stream processor ──► Postgres (entities, edges, facts, pgvector)
                         │                     │
                         └──► dead-letter       ├──► hybrid retrieval ──► generator
                              topic             │    (vector + traversal)   (mock default,
                                                │                             cited answers)
                                                └──► GraphSAGE link prediction
                                                     + entity resolution
```

Design decisions and tradeoffs: [docs/DESIGN.md](docs/DESIGN.md).

## Quickstart (MacBook Air friendly)

Everything heavy runs in two small, memory-capped containers. No paid
APIs, no cloud account, no GPU required locally.

```bash
cp .env.example .env        # local defaults, no API key needed
docker compose up -d        # Redpanda + Postgres/pgvector
make smoke                  # produce/consume one message + pgvector query
make install                # Python deps in a venv
make process                # consume events into the graph (own terminal)
make simulate               # stream synthetic events
make serve                  # query API on :8000
```

If your database holds data from the earlier e-commerce version, reset it
first (this deletes all local data): `docker compose down -v && make up`.


## Query the graph

With `make process`, `make serve` and `make simulate` running (interactive
docs at http://localhost:8000/docs):

| Endpoint | Returns |
|---|---|
| `GET /property/{id}/neighborhood?depth=2` | Property, owners, neighborhood, schools, listing agent, the owners' other properties |
| `GET /owner/{id}/portfolio` | Current holdings, total value, total monthly rent |
| `GET /neighborhood/{id}/buyers?kind=llc` | Who bought the most there in the last 180 days of stream time |

```bash
curl -s 'localhost:8000/neighborhood/hood-ashburn/buyers?kind=llc' | jq
```

Every edge and value carries the `event_id` that produced it. Traversal stops
at neighborhoods, schools and agents so hubs don't pull in the whole graph,
and `max_nodes` (default 100) caps the response; `truncated` says when it did.

## Hybrid retrieval

The processor embeds each property's description and each neighborhood's
profile with MiniLM, locally. The first `make process` downloads the model
(about 90 MB) and embeds anything already in the graph.

```bash
.venv/bin/python -m src.api.retrieval "rented townhouse in Reston with a new deck"
```

This prints a context pack: vector search picks seed properties, traversal adds
their owners' portfolios, neighborhood comps and price history, and every fact
cites the `event_id` behind it.

## Ask

With `make process` and `make serve` running on a filled graph:

```bash
make demo                                        # ask, inject a price cut, ask again
make ask Q="Which LLCs have 5+ rentals in Ashburn?"
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "Who lowered their asking price this week?"}' | jq
```

`POST /ask` returns the answer, its citations (event IDs) and `understood_as`.

- **Exact questions** (price cuts, a time window, LLC or person, `N+ rentals`,
  an owner's name, a neighborhood or property type alongside these) are run as
  graph queries, so the counts are complete. "This week" means the 7 days
  before the newest event, not the wall clock.
- **Other questions** use hybrid retrieval and say the matches are the closest
  ones, not all of them.
- The rules only know those phrasings. Check `understood_as`: a condition that
  is missing from it was not applied.

The generator is `mock` by default: deterministic, no model, $0.
`GENERATOR_BACKEND=ollama make serve` lets a local model reword exact answers
(`ollama pull llama3.2`, about 2.3 GB of memory while loaded). Its reply is
discarded if the citations or dollar amounts do not match the evidence, but
those checks cannot catch a wrongly worded claim. The `api` backend is a stub.

## Status

In progress. Benchmarks and eval results land in `docs/RESULTS.md` as they are
measured — no numbers in this README until they are real.
