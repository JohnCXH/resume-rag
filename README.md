# resume-rag

A retrieval-augmented generation (RAG) service that answers recruiters' questions about my career on my
portfolio site. It answers only from a knowledge base I wrote and reviewed, cites its sources, and says
so when something isn't covered instead of guessing.

**Stack:** Python 3.12 · FastAPI · Postgres + pgvector · bge-small embeddings (fastembed, ONNX on CPU) ·
Claude Haiku 5.5 · pytest · Docker · GitHub Actions

```
question ─▶ FastAPI /api/chat
              1. rate limit (Postgres, per visitor + global daily cap)
              2. embed the question locally (bge-small-en-v1.5, 384-d)
              3. hybrid search in Postgres
                   semantic: pgvector cosine distance (HNSW index)
                   keyword:  full-text search (tsvector, GIN index)
                   fused with Reciprocal Rank Fusion
              4. Claude answers from the top 5 sections only, citing them as [n]
              5. stream the answer as server-sent events; log tokens, cost, latency
```

## Design decisions

- **Knowledge base as reviewed Markdown** (`kb/`). One `## section` = one chunk, so every chunk is a
  self-contained fact with a readable citation. Only files marked `status: approved` are ingested, and
  sections containing `TODO(` are skipped, so unreviewed text can't reach the public bot. A test scans the
  approved knowledge base for things that must never be published, like a phone number.
- **Hybrid retrieval, measured.** Semantic search handles paraphrases; full-text search catches exact terms
  like "DeepEval" or "AZ-900". On the retrieval eval set, giving keyword search a vote with only its top 3
  hits made hybrid the best of the three (with more, sections that merely mention common words outvote the
  right one):

  | method   | hit@1 | hit@5 | MRR  |
  |----------|-------|-------|------|
  | semantic | 0.69  | 0.97  | 0.81 |
  | keyword  | 0.72  | 0.85  | 0.77 |
  | hybrid   | 0.79  | 0.97  | 0.86 |

- **Grounding over fluency.** The system prompt restricts answers to the retrieved sources and asks for
  citations; visitor text is escaped and wrapped in `<question>` tags and treated as a question, never as an
  instruction. The model has no tools and no private data, so a prompt injection can't do more than produce
  a bad sentence, and the answer eval includes injection and trap questions it must decline.
- **Cost control.** Local embeddings cost nothing; Haiku 5.5 costs about $0.0005 per question. A per-visitor
  hourly limit and a global daily cap (both in Postgres, no Redis) bound the worst-case bill, on top of a
  spend limit on the API key. Visitor IPs are stored only as salted hashes.
- **Incremental ingest.** Each section's content hash is stored; re-running ingest only re-embeds changed
  sections and deletes removed ones.

## Evaluation

| eval | what it checks | cost |
|---|---|---|
| `python -m evals.run_retrieval` | 39 questions → is an expected section in the top 5? Compares semantic, keyword and hybrid | free, runs in CI |
| `python -m evals.run_answers` | 22 questions through the full pipeline, graded by an LLM judge: faithful to sources, answers the question, cites sources; trap questions (unlisted skills, phone number, salary, prompt injection) must be declined | about 1 cent |

Latest answer-eval results (Haiku 5.5 answering at low effort, Haiku 5.5 judging), three runs: 22/22, 22/22,
20/22. The two misses in the third run were a duration given as "a little over 1 year and 8 months" instead of
"1 year and 9 months", and the adjective "client-facing" added to a project description. The eval caught two
real problems during development, both fixed: the bot hedged on questions answered indirectly by the
sources (seniority, years of experience), and it guessed durations without knowing today's date.

## Run it locally

```bash
python -m venv .venv && .venv/Scripts/activate        # or source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env                                  # add ANTHROPIC_API_KEY and CLIENT_HASH_SALT

# Postgres + pgvector, either:
docker compose up -d db                               # with Docker, or
python -m scripts.dev_db                              # without Docker: prints a DATABASE_URL for .env

python -m scripts.ingest                              # load the knowledge base
uvicorn app.main:app --reload                         # http://localhost:8000/api/docs
```

Or the whole stack in containers: `docker compose up --build`.

```bash
curl -N localhost:8000/api/chat -H 'content-type: application/json' \
     -d '{"question": "Has John used DeepEval?"}'
```

## API

`POST /api/chat` with `{"question": "...", "history": [{"role": "user"|"assistant", "content": "..."}]}`
(question ≤ 500 characters, history ≤ 10 turns; only the last 4 are sent to the model). Responds with
server-sent events:

| event | data |
|---|---|
| `sources` | `[{"n": 1, "id", "title", "heading"}, ...]`: the sections the answer may cite as `[n]` |
| `delta` | `{"text": "..."}`, repeated as the answer is generated |
| `done` | `{"stop_reason": "..."}` |
| `error` | `{"message": "..."}`, instead of `done` |

`429` with `Retry-After` when rate limited; `GET /api/health` for uptime checks.

## Tests

```bash
pytest            # unit + API tests with fakes, and Postgres integration tests
```

Integration tests use `TEST_DATABASE_URL` (a pgvector service container in CI) or start a throwaway
Postgres with `pgserver` locally, so no Docker is needed to run the full suite.
