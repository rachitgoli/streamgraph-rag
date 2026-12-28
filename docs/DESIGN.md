# StreamGraph — Design Doc

> Fill in the bracketed decisions as you build. This doc is the artifact
> hiring managers actually read; every claim here should be one you can
> defend on a whiteboard.

## Problem

Static RAG goes stale the moment the world changes. Rebuilding a knowledge
graph in batch is simple but slow and wasteful. StreamGraph maintains the
graph incrementally from an event stream and answers questions over the
current state, with citations to the events that support each answer.

## System overview

1. **Ingestion** — Redpanda (Kafka API, single binary, low memory — chosen
   over Kafka for laptop-class hardware; same client API, so the design
   transfers). Topic `raw-events`, keyed by entity ID for partition affinity.
2. **Stream processor** — consumes events, deduplicates, resolves entities,
   upserts entities/edges, embeds entity text locally (MiniLM).
3. **Storage** — Postgres with pgvector. Entities and edges as tables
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
- Key by [entity ID / tenant / ?]. What breaks if one entity is hot?
  (This is your GEICO hot-partition story, sanitized — write it here.)

### Delivery semantics
- At-least-once delivery + idempotent upserts keyed by `event_id` =
  effectively-once state. Dedup table / unique constraint: [choose].
- Late and out-of-order events: watermark of [? minutes]; events later
  than that go to [dead-letter topic / applied with a `late` flag].

### Entity resolution
- Same entity under variant names: [exact-match on normalized name first,
  embedding-similarity merge above threshold ?]. False merges are worse
  than duplicates — say why, and how the eval catches them.

### Graph schema
- `entities(id, type, name, embedding, updated_at)`
- `edges(src, dst, relation, event_id, valid_from, valid_to)` — temporal
  edges so "what was true last week?" is answerable. [Keep or cut?]

### Retrieval
- Hybrid: vector seeds + traversal. Why neither alone is enough.
- Context budget: [top-k seeds, max nodes, token cap] and how you chose.

### Embeddings: local, not API
- Per-event API calls in the ingestion path don't scale and cost per event.
  Local MiniLM is ~100MB and fast on Apple Silicon. Generation is also
  local (mock default / optional Ollama), so the whole system runs at $0.
  This is an architecture decision, not a budget compromise — state it
  that way.

## Failure modes

- Processor crash mid-batch → replay from last committed offset; idempotent
  upserts make replay safe. [Test this; link the test.]
- Poison event → dead-letter topic after [n] retries, never blocks partition.
- Generator unavailable → retrieval-only mode returns ranked entities + citations.

## What breaks at 100x

[Your section: partition count, Postgres write throughput, embedding CPU,
traversal fan-out. Name the first bottleneck and the fix you'd reach for.]

## Evaluation

- Labeled question set (`src/eval/questions.jsonl`), recall@k for retrieval,
  answer accuracy judged against expected facts.
- Report numbers in `docs/RESULTS.md` with the exact command to reproduce.
