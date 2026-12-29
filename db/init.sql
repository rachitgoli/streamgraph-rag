CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS entities (
    id          TEXT PRIMARY KEY,
    type        TEXT NOT NULL,
    name        TEXT NOT NULL,
    embedding   vector(384),          -- MiniLM dimension
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- The text that was embedded. ALTER, so databases created earlier get it too.
ALTER TABLE entities ADD COLUMN IF NOT EXISTS description TEXT;

CREATE TABLE IF NOT EXISTS edges (
    src         TEXT NOT NULL REFERENCES entities(id),
    dst         TEXT NOT NULL REFERENCES entities(id),
    relation    TEXT NOT NULL,
    event_id    TEXT NOT NULL,
    valid_from  TIMESTAMPTZ NOT NULL,
    valid_to    TIMESTAMPTZ,
    PRIMARY KEY (src, dst, relation, event_id)
);

-- At most one open edge per (src, relation, dst).
CREATE UNIQUE INDEX IF NOT EXISTS edges_open_idx
    ON edges (src, dst, relation) WHERE valid_to IS NULL;

-- Attribute history (price, rent, status, permits). Current value: latest valid_from.
CREATE TABLE IF NOT EXISTS facts (
    entity_id   TEXT NOT NULL REFERENCES entities(id),
    attribute   TEXT NOT NULL,
    value       JSONB NOT NULL,
    event_id    TEXT NOT NULL,
    valid_from  TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (entity_id, attribute, event_id)
);

-- Dedup ledger: idempotent ingestion keyed by event_id.
CREATE TABLE IF NOT EXISTS processed_events (
    event_id    TEXT PRIMARY KEY,
    processed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Newest event_time applied per partition; drives late-event detection.
CREATE TABLE IF NOT EXISTS stream_watermarks (
    topic          TEXT NOT NULL,
    partition_id   INTEGER NOT NULL,
    max_event_time TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (topic, partition_id)
);

CREATE INDEX IF NOT EXISTS edges_src_idx ON edges (src);
CREATE INDEX IF NOT EXISTS edges_dst_idx ON edges (dst);
