# Build plan — Dec 28 to Jan 12 (semester starts Jan 13)

One step per session, commit manually every day. Cursor must never run
git — every commit is made by hand after reviewing the diff and running
the tests. Don't merge anything you couldn't explain on a whiteboard.

12 steps, with Steps 3 and 9 likely split across two sessions each:
~14 sessions in the 16 days to Jan 12, leaving ~2 buffer days.

## Phase 1 — Dec 28–Jan 1: infra + streaming core (Steps 1–4)
- [ ] Step 1: `make smoke` — Redpanda + Postgres/pgvector boot, produce/
      consume one message, pgvector query, PASS/FAIL printed
- [ ] Step 2: seeded event simulator (~5% dupes, ~2% late, latent
      interest clusters so the graph has learnable structure)
- [ ] Step 3: processor — dedup ledger, idempotent upsert, DLQ for late
      events, offsets committed only after the DB transaction
- [ ] Step 4: traversal-only neighborhood API with event citations
- Exit test: inject events, watch the graph change live.

## Phase 2 — Jan 2–6: retrieval + generator + evals (Steps 5–7)
- [ ] Step 5: local MiniLM embeddings; hybrid vector + traversal retrieval
- [ ] Step 6: generator interface (mock default, $0), `POST /ask` with
      citations; ask → inject contradicting events → answer changes
- [ ] Step 7: eval harness, 30–50 labeled questions, recall@k baseline
      in `docs/RESULTS.md` (real numbers, even if bad)

## Phase 3 — Jan 7–10: trained graph model (Steps 8–10)
- [ ] Step 8: temporal-split graph dataset export for link prediction
- [ ] Step 9: GraphSAGE vs baselines (common neighbors, Adamic-Adar) on
      free Colab GPU; AUC + Hits@10 table
- [ ] Step 10: serve predicted links + embedding-based entity resolution

## Phase 4 — Jan 11–12: proof and polish (Steps 11–12)
- [ ] Step 11: load + failure tests; measured numbers in RESULTS.md
- [ ] Step 12: README diagram + quickstart from a clean clone, demo GIF,
      DESIGN.md decisions finished, resume bullets from measured numbers
- Exit test: a stranger can clone, boot, and reproduce the demo.

## Cursor guardrails
- Paste Prompt 0 first (git rules, $0 budget, one step per session).
- Claude for architecture/hard steps (3, 5, 9, 10); cheaper models for
  boilerplate and tests (1, 4, 12).
- End of every step: files changed, test command, suggested commit
  message — then Cursor stops and you commit manually.
