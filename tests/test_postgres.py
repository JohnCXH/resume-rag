"""Integration tests against a real Postgres with pgvector."""

import pytest
from fakes import HashEmbedder

from app.backend import LOG_SQL, RequestLog
from app.db import connect, init_schema
from app.kb import parse_document
from app.ratelimit import check_and_count
from app.store import hybrid_search, upsert_chunks

pytestmark = pytest.mark.integration

KB = """---
title: Experience
status: approved
---
## Evaluation
John runs DeepEval tests in the CI pipeline before every release.
## Speech
Multilingual speech-to-text with Whisper and Azure Speech.
## Mapping
Route planning with the Google Routes and Places APIs.
"""


@pytest.fixture
def conn(database_url):
    init_schema(database_url, dim=384, reset=True)
    with connect(database_url) as c:
        yield c


def search(conn, embedder, text, top_k=2):
    return hybrid_search(conn, embedder.embed_query(text), text, top_k, 20, 3)


def test_ingest_is_incremental(conn):
    emb = HashEmbedder()
    chunks = parse_document(KB, "exp")
    assert upsert_chunks(conn, chunks, emb) == {"added": 3, "updated": 0, "unchanged": 0, "deleted": 0}
    assert upsert_chunks(conn, chunks, emb) == {"added": 0, "updated": 0, "unchanged": 3, "deleted": 0}

    edited_kb = KB.replace("Whisper", "Whisper and GPT-4o Transcribe").replace("## Mapping", "## Gone")
    edited = parse_document(edited_kb, "exp")
    stats = upsert_chunks(conn, edited[:2], emb)
    assert stats == {"added": 0, "updated": 1, "unchanged": 1, "deleted": 1}
    assert conn.execute("select count(*) from chunks").fetchone()[0] == 2


def test_hybrid_search_finds_the_right_section(conn):
    emb = HashEmbedder()
    upsert_chunks(conn, parse_document(KB, "exp"), emb)

    top = search(conn, emb, "Has John used DeepEval?")
    assert top[0].id == "exp#evaluation"
    assert top[0].keyword_rank == 1  # the exact product name is matched by full-text search
    assert search(conn, emb, "speech recognition with whisper")[0].id == "exp#speech"


def test_keyword_search_handles_questions_with_no_useful_words(conn):
    emb = HashEmbedder()
    upsert_chunks(conn, parse_document(KB, "exp"), emb)
    assert len(search(conn, emb, "the and of", top_k=5)) == 3  # stopwords only: semantic results still come back


def test_rate_limit_per_client_and_global(conn):
    assert all(check_and_count(conn, "a", per_hour=2, global_per_day=100).allowed for _ in range(2))
    blocked = check_and_count(conn, "a", per_hour=2, global_per_day=100)
    assert not blocked.allowed and blocked.reason == "client" and 0 < blocked.retry_after <= 3600
    assert check_and_count(conn, "b", per_hour=2, global_per_day=100).allowed

    assert not check_and_count(conn, "c", per_hour=50, global_per_day=4).allowed  # 5th request today overall


def test_request_log_insert(conn):
    record = RequestLog(client_hash="abc", question="q", retrieved_ids=["x#y"], model="m",
                        input_tokens=10, output_tokens=2, cost_usd=0.000002, latency_ms=5, first_token_ms=3)
    conn.execute(LOG_SQL, record.__dict__)
    assert conn.execute("select question, retrieved_ids, cost_usd::float from requests").fetchone() == (
        "q", ["x#y"], 0.000002,
    )
