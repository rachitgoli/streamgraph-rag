# streamgraph-rag

A real-time streaming GraphRAG system: live events flow through Redpanda
(Kafka API) into a stateful processor that incrementally maintains a
knowledge graph (entities + edges in Postgres/pgvector). Hybrid retrieval
— vector search to find entities, graph traversal to pull their
neighborhood — feeds a generator that answers with citations back to
specific events. A trained GraphSAGE link-prediction model runs on the
same live graph for predicted links and entity resolution.

Ask a question, inject new events, ask again — the answer changes.

## Why this exists

Most GraphRAG demos index a static document corpus in batch. StreamGraph
treats the graph as a streaming materialized view: effectively-once
ingestion with dedup, late-event handling, incremental entity resolution,
and an eval harness that measures retrieval quality as the graph evolves.

## Architecture

```
event simulator ──► Redpanda topic: raw-events
                         │
                         ▼
                   stream processor ──► Postgres (entities, edges, pgvector)
                         │                     │
                         └──► dead-letter       ├──► hybrid retrieval ──► generator
                              topic             │    (vector + traversal)   (mock default,
                                                │                             cited answers)
                                                └──► GraphSAGE link prediction
                                                     + entity resolution
```

Design decisions and tradeoffs: [docs/DESIGN.md](docs/DESIGN.md).
Build plan: [docs/MILESTONES.md](docs/MILESTONES.md).

## Quickstart (MacBook Air friendly)

Everything heavy runs in two small, memory-capped containers. No paid
APIs, no cloud account, no GPU required locally.

```bash
cp .env.example .env        # local defaults, no API key needed
docker compose up -d        # Redpanda + Postgres/pgvector
make smoke                  # produce/consume one message + pgvector query
make install                # Python deps in a venv
make simulate               # stream synthetic events
make serve                  # query API on :8000
```


## Cost

$0 beyond local hardware. Infrastructure is local Docker, embeddings are
local MiniLM (~100MB, fast on Apple Silicon), the default generator is a
deterministic mock that composes cited answers from retrieved context
(optional local Ollama backend; no paid API), and graph-model training
runs on free Colab/Kaggle GPU.

## Status

Scaffold. Milestones in [docs/MILESTONES.md](docs/MILESTONES.md).
Benchmarks and eval results land in `docs/RESULTS.md` as they are measured —
no numbers in this README until they are real.
