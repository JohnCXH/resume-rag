"""FastAPI app: POST /api/chat streams an answer as server-sent events (SSE).

Events, in order:
  sources  [{"n": 1, "id": ..., "title": ..., "heading": ...}, ...]   what the answer may cite as [n]
  delta    {"text": "..."}                                          repeated, the answer as it is generated
  done     {"stop_reason": ...}
  error    {"message": ...}                                         instead of done, if generation fails
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.backend import ChatBackend, RequestLog, get_backend
from app.config import Settings, get_settings
from app.llm import Answerer, Completion, get_answerer
from app.prompts import SYSTEM_PROMPT, build_messages, retrieval_query
from app.ratelimit import client_hash

logger = logging.getLogger("resume_rag")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")

app = FastAPI(title="resume-rag", version="0.1.0", docs_url="/api/docs", openapi_url="/api/openapi.json")
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    history: list[Turn] = Field(default_factory=list, max_length=10)


def sse(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def client_ip(request: Request) -> str:
    # The domain is proxied by Cloudflare, so Vercel sees Cloudflare's address; Cloudflare passes the visitor's
    # in cf-connecting-ip. Without Cloudflare, Vercel and most proxies use x-real-ip / x-forwarded-for.
    forwarded = (
        request.headers.get("cf-connecting-ip")
        or request.headers.get("x-real-ip")
        or request.headers.get("x-forwarded-for", "")
    )
    ip = forwarded.split(",")[0].strip()
    return ip or (request.client.host if request.client else "unknown")


def answerer_dependency() -> Answerer:
    try:
        return get_answerer()
    except Exception as exc:  # missing API key or SDK misconfiguration
        logger.error("answerer unavailable: %s", exc)
        raise HTTPException(503, "The chat isn't available right now.") from exc


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/chat")
def chat(
    req: ChatRequest,
    request: Request,
    backend: Annotated[ChatBackend, Depends(get_backend)],
    answerer: Annotated[Answerer, Depends(answerer_dependency)],
    settings: Annotated[Settings, Depends(get_settings)],
):
    started = time.perf_counter()
    record = RequestLog(
        client_hash=client_hash(client_ip(request), settings.client_hash_salt.get_secret_value()),
        question=req.question,
        model=answerer.model,
    )
    try:
        decision = backend.allow(record.client_hash)
        if not decision.allowed:
            backend.close()
            return JSONResponse(
                {"error": "rate_limited", "message": "Too many questions for now. Please try again later."},
                status_code=429,
                headers={"Retry-After": str(decision.retry_after)},
            )
        sources = backend.retrieve(retrieval_query(req.question, req.history))
    except Exception:
        logger.exception("rate limit or retrieval failed")
        backend.close()
        raise
    record.retrieved_ids = [s.id for s in sources]
    messages = build_messages(req.question, sources, req.history)

    def events() -> Iterator[str]:
        try:
            yield sse(
                "sources",
                [{"n": i, "id": s.id, "title": s.title, "heading": s.heading} for i, s in enumerate(sources, 1)],
            )
            for kind, payload in answerer.stream(SYSTEM_PROMPT, messages):
                if kind == "text":
                    if record.first_token_ms is None:
                        record.first_token_ms = int((time.perf_counter() - started) * 1000)
                    yield sse("delta", {"text": payload})
                elif isinstance(payload, Completion):
                    record.stop_reason = payload.stop_reason
                    record.input_tokens = payload.input_tokens
                    record.output_tokens = payload.output_tokens
                    record.cost_usd = payload.cost_usd
            yield sse("done", {"stop_reason": record.stop_reason})
        except GeneratorExit:
            record.status = "client_disconnected"
            raise
        except Exception:
            logger.exception("generation failed")
            record.status = "error"
            yield sse("error", {"message": "Sorry, something went wrong. Please try again."})
        finally:
            record.latency_ms = int((time.perf_counter() - started) * 1000)
            logger.info(
                "chat status=%s latency_ms=%s first_token_ms=%s tokens=%s/%s cost_usd=%s sources=%s",
                record.status, record.latency_ms, record.first_token_ms,
                record.input_tokens, record.output_tokens, record.cost_usd, record.retrieved_ids,
            )
            try:
                backend.log(record)
            except Exception:
                logger.exception("could not store request log")
            finally:
                backend.close()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
