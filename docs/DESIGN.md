# StreamGraph — Design Doc

> Fill in the bracketed decisions as you build. This doc is the artifact
> hiring managers actually read; every claim here should be one you can
> defend on a whiteboard.

## Problem

Static RAG goes stale the moment the world changes. In investment real estate,
prices, listing status, rents and ownership change constantly. Rebuilding a knowledge
graph in batch is simple but slow and wasteful. StreamGraph maintains the
graph incrementally from an event stream and answers questions over the
current state, with citations to the events that support each answer.

## System overview

1. **Ingestion** — Redpanda (Kafka API, single binary, low memory — chosen
   over Kafka for laptop-class hardware; same client API, so the design
   transfers). Topic `raw-events`, keyed by property ID so one property's
   events stay in order.
2. **Stream processor** — consumes events, deduplicates, resolves entities,
   upserts entities, edges and facts, embeds entity text locally (MiniLM).
3. **Storage** — Postgres with pgvector. Entities, edges and facts as tables
   (edge-table modeling, not a graph DB) so traversal is explicit SQL and
   the modeling tradeoffs are visible in the code.
4. **Query path** — hybrid retrieval: pgvector similarity to seed entities,
   bounded graph traversal (depth [2?]) to expand context, then a generator
   (deterministic mock by default, optional local Ollama — no paid API)
   composes an answer citing event IDs.
5. **Trained graph model** — GraphSAGE link prediction trained on a
   temporal split of the graph (free Colab GPU), served back into the
   system for predicted links and embedding-based entity resolution.

## Key decisions to make and defend

### Partitioning
- Key by property ID. What breaks if one entity is hot?
  (This is your GEICO hot-partition story, sanitized — write it here.)

### Delivery semantics
- At-least-once delivery + idempotent upserts keyed by `event_id` =
  effectively-once state. Dedup table / unique constraint: [choose].
- Late and out-of-order events: watermark of [? minutes]; events later
  than that go to [dead-letter topic / applied with a `late` flag].

### Entity resolution
- Same entity under variant names (an LLC spelled two ways, one address
  formatted two ways): [exact-match on normalized name first,
  embedding-similarity merge above threshold ?]. False merges are worse
  than duplicates — say why, and how the eval catches them.

### Graph schema
- `entities(id, type, name, embedding, updated_at)` — types: property, owner,
  neighborhood, school, agent.
- `edges(src, dst, relation, event_id, valid_from, valid_to)` — temporal
  edges so "who owned this last year?" is answerable. Kept: ownership changes
  on every sale.
- `facts(entity_id, attribute, value, event_id, valid_from)` — price, rent,
  status, assessed value and permits. Append-only, so each value can be cited
  and history is never overwritten. Current value = latest `valid_from`.

| Edge | Created by | Closed by |
|---|---|---|
| Owner `OWNS` Property | `tax_assessed` (owner of record), sale | next change of owner |
| Property `IN` Neighborhood, `NEAR` School | `tax_assessed`, `listing_created` | never |
| Agent `LISTED` Property | `listing_created` | sale or relisting |
| Owner `CO_INVESTS_WITH` Owner | sale with several buyers | never |

At most one open edge exists per (src, relation, dst), so repeated records
don't pile up. The mapping from events to graph writes is one function,
`apply_event` in `src/processor/mappings.py`; delivery handling knows nothing
about the domain.

### Retrieval
- Hybrid (`src/api/retrieval.py`): vector search picks seed properties, then a
  fixed two-hop traversal adds each owner's other homes, recent same-type sales
  in the neighborhood, and the seed's price history.
- Neither alone is enough. Descriptions carry no ownership, so vector search
  cannot find "the same LLC's other homes"; traversal cannot find a similar
  home that no edge connects. `tests/test_retrieval.py` shows both.
- Every fact in the context pack cites an `event_id` and says whether it is
  current or history.
- Context budget: 5 seeds, 5 portfolio homes per owner, 5 comps per seed, 10
  history values per seed; truncation is reported. The optional model never
  sees the whole pack, only the mock's cited answer (4,096 token context).
  [Tune the limits against recall@k in Step 7.]
- Questions with checkable conditions (price cut, window, owner kind, rental
  count, owner name) skip vector search and run as exact graph queries. A
  similarity search cannot count rentals or tell a cut from a raise. The
  conditions come from fixed rules (`src/api/question.py`), and the response
  says what was understood.
- The mock generator is the default because its claims come straight from
  cited facts. llama3.2 passed citation checks while calling near matches exact
  matches, so it now only rewords exact results.
- Vectors are built from current state and written in the event's transaction,
  so they never disagree with the graph. The cost is ingest throughput; an
  async embedding worker would trade that consistency for speed.
- Known weakness: similarity follows place and property type much better than
  status, rent, owner kind or numbers. Those want filters, not vectors.

### Embeddings: local, not API
- Per-event API calls in the ingestion path don't scale and cost per event.
  Local MiniLM is ~100MB and fast on Apple Silicon. Generation is also
  local (mock default / optional Ollama), so the whole system runs at $0.
  This is an architecture decision, not a budget compromise — state it
  that way.

## Plugging in real data

**Why the data is synthetic.** MLS data is paywalled and licensed, scraping
listing sites violates their terms of service, and paid data APIs don't fit a
$0 budget. Synthetic data also has ground truth: we know each owner's hidden
strategy, so we can check what link prediction learns. The limit: good results
here show the system can learn planted structure, not that it predicts real
investors.

**The seam.** The simulator is just a producer. A real feed replaces it with an
adapter that writes the same `Event` JSON (`src/schema.py`) to `raw-events`,
keyed by property ID. The processor and storage stay as they are.

| Source | Events it would supply |
|---|---|
| MLS feed (e.g. RESO Web API, license required) | `listing_created`, `price_changed`, `status_changed`, `rent_listed`, `rent_changed` |
| ATTOM (paid API) | `tax_assessed`, sales, `permit_filed` |
| County records (access and format vary by county) | `tax_assessed` from the assessor roll, sales from deeds, `permit_filed` |

**What an adapter has to do**
- Build a stable `event_id` from source, record ID and revision, so pulling the
  same record again is deduplicated.
- Use one property ID across sources (county parcel ID), mapping MLS addresses
  to it.
- Turn periodic snapshots into one event per change.
- Resolve owner name variants before they become separate nodes.

**What would have to change**
- **Lateness.** County records arrive days or weeks after the date they
  describe. With `event_time` set to that date and a 5 minute watermark, they
  would be dead-lettered. Either set `event_time` to when the source published
  the record and add an effective-date field (not in the schema yet), or give
  each source its own topic and processor with its own `--allowed-lateness`.
- **Ordering across sources.** An older sale that arrives after a newer one is
  recorded as history. Listing edges and statuses still assume events for one
  property arrive roughly in order.
- **Co-investors.** Two buyers on a deed may be a married couple, so
  `CO_INVESTS_WITH` would need filtering.
- **Privacy and licensing.** Real owner names are personal data, and each
  source limits what may be stored and shown.

## Failure modes

- Processor crash mid-batch → replay from last committed offset; idempotent
  upserts make replay safe. [Test this; link the test.]
- Poison event → dead-letter topic after [n] retries, never blocks partition.
- Generator unavailable, or its citations or amounts don't match the evidence →
  the mock answer is returned with a warning (`tests/test_ask.py`).

## What breaks at 100x

[Your section: partition count, Postgres write throughput, embedding CPU,
traversal fan-out. Name the first bottleneck and the fix you'd reach for.]

## Evaluation

- Labeled question set (`src/eval/questions.jsonl`), recall@k for retrieval,
  answer accuracy judged against expected facts.
- Report numbers in `docs/RESULTS.md` with the exact command to reproduce.
