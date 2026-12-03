"""Postgres connection and schema (pgvector for embeddings, a generated tsvector for full-text search)."""

from __future__ import annotations

import psycopg
from pgvector.psycopg import register_vector

SCHEMA = """
create extension if not exists vector;

create table if not exists chunks (
    id           text primary key,
    source       text not null,
    title        text not null,
    heading      text not null,
    content      text not null,
    content_hash text not null,
    embedding    vector({dim}) not null,
    tsv          tsvector generated always as (
                     setweight(to_tsvector('english', title || ' ' || heading), 'A') ||
                     setweight(to_tsvector('english', content), 'B')
                 ) stored,
    updated_at   timestamptz not null default now()
);
create index if not exists chunks_embedding_idx on chunks using hnsw (embedding vector_cosine_ops);
create index if not exists chunks_tsv_idx on chunks using gin (tsv);

create table if not exists rate_limits (
    bucket       text not null,
    window_start timestamptz not null,
    count        integer not null,
    primary key (bucket, window_start)
);

create table if not exists requests (
    id             bigserial primary key,
    created_at     timestamptz not null default now(),
    client_hash    text not null,
    question       text not null,
    retrieved_ids  text[] not null,
    model          text,
    status         text not null,
    stop_reason    text,
    input_tokens   integer,
    output_tokens  integer,
    cost_usd       numeric(12, 6),
    latency_ms     integer,
    first_token_ms integer
);
"""

DROP = "drop table if exists chunks, rate_limits, requests;"


def connect(url: str) -> psycopg.Connection:
    # prepare_threshold=None: no server-side prepared statements, which a transaction-mode pooler
    # (Neon's pooled DATABASE_URL uses PgBouncer) can't reliably keep on one backend.
    conn = psycopg.connect(url, autocommit=True, prepare_threshold=None)
    register_vector(conn)
    return conn


def init_schema(url: str, dim: int, reset: bool = False) -> None:
    # The vector type must exist before register_vector() in connect() can find it.
    with psycopg.connect(url, autocommit=True) as conn:
        if reset:
            conn.execute(DROP)
        conn.execute(SCHEMA.format(dim=int(dim)))
