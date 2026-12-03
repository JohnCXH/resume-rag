"""Ingest and hybrid retrieval over the chunks table.

Retrieval runs two searches and fuses them with Reciprocal Rank Fusion (RRF):
- semantic: pgvector cosine distance on the question embedding (finds paraphrases)
- keyword: Postgres full-text search (finds exact terms like "DeepEval" or "AZ-900")
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import psycopg

from app.embeddings import Embedder
from app.kb import Chunk

RRF_K = 60  # the standard constant from the RRF paper: dampens the weight of top ranks


@dataclass(frozen=True)
class Retrieved:
    id: str
    title: str
    heading: str
    content: str
    score: float
    vector_rank: int | None
    keyword_rank: int | None


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Fuse ranked id lists: score(id) = sum over lists of 1 / (k + rank). Ties break by id."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


VECTOR_SQL = "select id from chunks order by embedding <=> %s limit %s"

# plainto_tsquery ANDs every word, which almost never matches a whole question;
# OR the lexemes instead and let ts_rank_cd reward chunks that match more of them.
KEYWORD_SQL = """
with q as (
    select to_tsquery('english', replace(plainto_tsquery('english', %s)::text, ' & ', ' | ')) as q
)
select c.id
from chunks c, q
where c.tsv @@ q.q
order by ts_rank_cd(c.tsv, q.q) desc, c.id
limit %s
"""


def hybrid_search(
    conn: psycopg.Connection,
    query_vec: np.ndarray,
    query_text: str,
    top_k: int,
    semantic_candidates: int,
    keyword_candidates: int,
) -> list[Retrieved]:
    vector_ids = [r[0] for r in conn.execute(VECTOR_SQL, (query_vec, semantic_candidates)).fetchall()]
    keyword_ids = [r[0] for r in conn.execute(KEYWORD_SQL, (query_text, keyword_candidates)).fetchall()]
    fused = rrf([vector_ids, keyword_ids])[:top_k]
    if not fused:
        return []

    ids = [cid for cid, _ in fused]
    rows = conn.execute(
        "select id, title, heading, content from chunks where id = any(%s)", (ids,)
    ).fetchall()
    by_id = {r[0]: r for r in rows}
    v_rank = {cid: i for i, cid in enumerate(vector_ids, start=1)}
    k_rank = {cid: i for i, cid in enumerate(keyword_ids, start=1)}
    return [
        Retrieved(cid, by_id[cid][1], by_id[cid][2], by_id[cid][3], score, v_rank.get(cid), k_rank.get(cid))
        for cid, score in fused
        if cid in by_id
    ]


UPSERT_SQL = """
insert into chunks (id, source, title, heading, content, content_hash, embedding)
values (%s, %s, %s, %s, %s, %s, %s)
on conflict (id) do update set
    source = excluded.source, title = excluded.title, heading = excluded.heading,
    content = excluded.content, content_hash = excluded.content_hash,
    embedding = excluded.embedding, updated_at = now()
"""


def upsert_chunks(conn: psycopg.Connection, chunks: list[Chunk], embedder: Embedder) -> dict[str, int]:
    """Sync the table with the knowledge base: embed only new or changed sections, delete removed ones."""
    existing = dict(conn.execute("select id, content_hash from chunks").fetchall())
    changed = [c for c in chunks if existing.get(c.id) != c.content_hash]
    vectors = embedder.embed_passages([c.text_for_embedding for c in changed]) if changed else []
    stale = sorted(set(existing) - {c.id for c in chunks})

    with conn.transaction():
        for chunk, vec in zip(changed, vectors, strict=True):
            conn.execute(
                UPSERT_SQL,
                (chunk.id, chunk.source, chunk.title, chunk.heading, chunk.content, chunk.content_hash, vec),
            )
        if stale:
            conn.execute("delete from chunks where id = any(%s)", (stale,))

    added = sum(1 for c in changed if c.id not in existing)
    return {
        "added": added,
        "updated": len(changed) - added,
        "unchanged": len(chunks) - len(changed),
        "deleted": len(stale),
    }
