-- {dim} is replaced with embeddings.dim from providers.yaml by gateway/db.py.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS api_keys (
    id                bigserial PRIMARY KEY,
    name              text        NOT NULL,
    key_hash          text        NOT NULL UNIQUE,
    rpm_limit         integer     NOT NULL,
    daily_token_limit bigint      NOT NULL,
    created_at        timestamptz NOT NULL DEFAULT now(),
    revoked_at        timestamptz
);

CREATE TABLE IF NOT EXISTS usage_log (
    id                bigserial PRIMARY KEY,
    api_key_id        bigint      NOT NULL REFERENCES api_keys (id),
    created_at        timestamptz NOT NULL DEFAULT now(),
    tier              text        NOT NULL,
    provider          text,
    model             text,
    prompt_tokens     integer     NOT NULL,
    completion_tokens integer     NOT NULL,
    cost_usd          numeric(12, 6) NOT NULL,
    cached            boolean     NOT NULL,
    latency_ms        integer     NOT NULL,
    fallbacks         integer     NOT NULL
);
CREATE INDEX IF NOT EXISTS usage_log_key_time ON usage_log (api_key_id, created_at);

CREATE TABLE IF NOT EXISTS documents (
    id           bigserial PRIMARY KEY,
    title        text        NOT NULL,
    content_hash text        NOT NULL UNIQUE,  -- the same file uploaded twice is stored once
    created_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigserial PRIMARY KEY,
    document_id bigint  NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    ord         integer NOT NULL,
    heading     text    NOT NULL,
    content     text    NOT NULL,
    embedding   vector({dim}) NOT NULL
);
-- HNSW: approximate nearest neighbours, fast at query time, no training step
-- (unlike IVFFlat, which needs data before the index is built).
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
