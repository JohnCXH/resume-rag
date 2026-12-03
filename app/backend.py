"""Everything the chat endpoint needs from the database, behind one small interface so tests can fake it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import psycopg

from app.config import Settings, get_settings
from app.db import connect
from app.embeddings import get_embedder
from app.ratelimit import Decision, check_and_count
from app.store import Retrieved, hybrid_search


@dataclass
class RequestLog:
    client_hash: str
    question: str
    retrieved_ids: list[str] = field(default_factory=list)
    model: str | None = None
    status: str = "ok"
    stop_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    latency_ms: int | None = None
    first_token_ms: int | None = None


class ChatBackend(Protocol):
    def allow(self, client: str) -> Decision: ...

    def retrieve(self, query: str) -> list[Retrieved]: ...

    def log(self, record: RequestLog) -> None: ...

    def close(self) -> None: ...


LOG_SQL = """
insert into requests (client_hash, question, retrieved_ids, model, status, stop_reason,
                      input_tokens, output_tokens, cost_usd, latency_ms, first_token_ms)
values (%(client_hash)s, %(question)s, %(retrieved_ids)s, %(model)s, %(status)s, %(stop_reason)s,
        %(input_tokens)s, %(output_tokens)s, %(cost_usd)s, %(latency_ms)s, %(first_token_ms)s)
"""


class PgBackend:
    """One connection per chat request, opened on first use and closed when the response finishes."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._conn: psycopg.Connection | None = None

    @property
    def conn(self) -> psycopg.Connection:
        if self._conn is None:
            self._conn = connect(self._settings.database_url)
        return self._conn

    def allow(self, client: str) -> Decision:
        s = self._settings
        return check_and_count(self.conn, client, s.rate_limit_per_hour, s.global_limit_per_day)

    def retrieve(self, query: str) -> list[Retrieved]:
        vec = get_embedder().embed_query(query)
        s = self._settings
        return hybrid_search(self.conn, vec, query, s.top_k, s.semantic_candidates, s.keyword_candidates)

    def log(self, record: RequestLog) -> None:
        self.conn.execute(LOG_SQL, record.__dict__)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


def get_backend() -> ChatBackend:
    return PgBackend(get_settings())
