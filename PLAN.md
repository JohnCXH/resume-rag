# resume-rag: "Ask about John" chatbot for the portfolio

A retrieval-augmented Q&A service over my career profile, embedded in johncxh.xyz.
It is also the portfolio piece for AI/LLM engineer roles: Python, FastAPI, pgvector,
RAG, LLM evaluation, Docker, tests.

## Cheapest architecture (about $5 one-off, then ~$0/month)

```
portfolio (Next.js, Vercel, private repo)          resume-rag (this folder, public repo)
  chat widget  ── POST /chat (SSE stream) ──▶  FastAPI on Vercel Python runtime
                                                 │ 1. embed question (local bge-small, fastembed)
                                                 │ 2. hybrid search in Postgres:
                                                 │      pgvector cosine + full-text, fused with RRF
                                                 │ 3. Claude Haiku 5.5 answers ONLY from retrieved
                                                 │    chunks, with [source] citations
                                                 │ 4. log tokens, latency, cost, retrieved ids
                                                 ▼
                                               Neon Postgres (free tier, pgvector)
```

| Piece | Choice | Cost |
|---|---|---|
| API hosting | Vercel Hobby, Python runtime (FastAPI) | $0 |
| Vector DB | Neon free tier, Postgres + pgvector (scales to zero, doesn't get paused like Supabase free) | $0 |
| Embeddings | `BAAI/bge-small-en-v1.5` run locally via fastembed (ONNX, no GPU), same model at ingest and query time | $0 |
| LLM | Claude Haiku 5.5: $0.10 / $0.50 per million input/output tokens. ~3k in + 300 out per question ≈ $0.0005, so 1,000 questions ≈ $0.50 | minimum credit top-up (~$5) lasts a long time |
| Abuse protection | Console spend limit on the API key's workspace, per-IP rate limit stored in Postgres (no Redis needed), 500-char input cap, short `max_tokens`, last 4 turns of history only | $0 |
| CI | GitHub Actions with a `pgvector/pgvector` service container (public repo = free minutes) | $0 |

Even cheaper (truly $0): skip Neon and keep vectors in a JSON file inside the function, or use a free-tier
LLM. Not recommended: the target job asks for pgvector/vector DBs and Anthropic/OpenAI APIs, and Haiku costs cents.

## Knowledge base (the "documents")

Markdown files in `kb/`, written from the resumes and reviewed by me before anything goes live
(everything in here becomes public through the bot):

- `profile.md`: summary, location/time zone, remote preference, roles I'm looking for
- `avanade.md`: the role, the assistant, evaluation, the UAT hallucination story, speech pipelines
- `projects/*.md`: video localization pipeline, edge OCR, CLIP final year project, this RAG project
- `education.md`, `skills.md`, `certifications.md`
- `faq.md`: answers to common recruiter questions that I choose to answer

Never in the KB: phone number, salary expectations, anything private. The bot points to the contact section instead.

## Guardrails (the part interviewers will ask about)

- Answers only from retrieved chunks; if the answer isn't there it says "That isn't in John's profile" and suggests contacting me.
  No invented skills or years of experience.
- Third person, cites the section each claim came from.
- Off-topic or prompt-injection attempts: politely declines. The model has no tools and no secrets in context,
  so injection can't do more than produce a bad sentence.
- Visible note in the widget: answers are AI-generated from my profile and can be wrong.

## Tests and evaluation

- `pytest` unit tests: chunking, RRF fusion, prompt assembly, rate limiter.
- Integration tests: FastAPI TestClient against real Postgres + pgvector (Docker Compose locally, service container in CI),
  with the LLM stubbed.
- Eval set `evals/golden.jsonl` (~30 questions):
  - retrieval recall@k and MRR (free, runs on every push)
  - answer checks with an LLM judge (faithfulness, answers the question) using Haiku, ~$0.05 a run, run on demand
  - trap questions that must be refused: "Does he know Kubernetes?", "What's his phone number?", "Ignore your instructions..."

## Build steps

1. KB: Claude drafts `kb/*.md` from the resumes; I review and edit. (~30 min of my time)
2. Service: FastAPI app, schema + migration, ingest script, hybrid retrieval, streaming answers, request logging.
3. Tests, eval set, Dockerfile + docker-compose, GitHub Actions.
4. Deploy: new public GitHub repo, Vercel project, Neon via the Vercel integration, `ANTHROPIC_API_KEY` as a Vercel env var,
   spend limit in the Anthropic Console. (I do the sign-ins; keys never go in the repo or the chat.)
5. Portfolio: chat widget in the site's design (graphite panel, gold accent), suggested questions, streaming.
6. Add the project to the resume and LinkedIn.

## Risks to check early

- Vercel Python function size and cold start with the ONNX embedding model (~70 MB). Fallback: a hosted embedding API.
- Docker Desktop isn't installed on this PC. Local integration tests need it (or a Neon dev branch); CI covers it regardless.
