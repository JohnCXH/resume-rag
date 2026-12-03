---
title: "Project: This chatbot (resume-rag)"
status: approved
---

# Project: This chatbot (resume-rag)

## What it is

The assistant answering questions on John's portfolio is itself one of his projects: a retrieval-augmented generation (RAG) service over a knowledge base about his career, built in 2026.

## How it works

The knowledge base is a set of Markdown files that John wrote and reviewed. They are split into sections and embedded with a small open-source embedding model (bge-small) that runs inside the service. Each question is answered by hybrid search in Postgres, combining pgvector similarity with full-text search, followed by Claude Haiku generating an answer only from the retrieved sections, with citations. The API is a Python FastAPI service.

## Guardrails and testing

The assistant is instructed to answer only from John's knowledge base and to say so when something isn't there, rather than guess. It has no tools and no private data. The project has unit and integration tests (pytest, Postgres with pgvector in Docker) and an evaluation set that measures retrieval quality and checks that answers stay faithful, including trap questions it must decline. Token usage, latency and cost are logged for every request.
