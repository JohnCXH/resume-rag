"""Test doubles: a deterministic embedder, an in-memory backend and a scripted answerer."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator

import numpy as np

from app.backend import RequestLog
from app.llm import Completion, Event
from app.ratelimit import Decision
from app.store import Retrieved


class HashEmbedder:
    """Bag-of-words hashed into 384 dimensions: texts sharing words get similar vectors, no model download."""

    dim = 384

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)

    def embed_passages(self, texts: list[str]) -> list[np.ndarray]:
        return [self._embed(t) for t in texts]


SOURCES = [
    Retrieved("experience-avanade#llm-evaluation-in-ci-cd", "Experience at Avanade", "LLM evaluation in CI/CD",
              "John set up a DeepEval evaluation pipeline.", 0.03, 1, 1),
    Retrieved("skills#programming-languages", "Skills", "Programming languages", "Python, C#, TypeScript.",
              0.02, 2, None),
]


class FakeBackend:
    def __init__(self, allowed: bool = True, sources: list[Retrieved] | None = None) -> None:
        self.allowed = allowed
        self.sources = SOURCES if sources is None else sources
        self.logged: list[RequestLog] = []
        self.queries: list[str] = []
        self.closed = False

    def allow(self, client: str) -> Decision:
        return Decision(True) if self.allowed else Decision(False, 1200, "client")

    def retrieve(self, query: str) -> list[Retrieved]:
        self.queries.append(query)
        return self.sources

    def log(self, record: RequestLog) -> None:
        self.logged.append(record)

    def close(self) -> None:
        self.closed = True


class FakeAnswerer:
    model = "fake-model"

    def __init__(self, chunks: tuple[str, ...] = ("John uses ", "DeepEval [1]."), fail: bool = False) -> None:
        self.chunks = chunks
        self.fail = fail
        self.calls: list[tuple[str, list[dict]]] = []

    def stream(self, system: str, messages: list[dict]) -> Iterator[Event]:
        self.calls.append((system, messages))
        for c in self.chunks:
            yield ("text", c)
        if self.fail:
            raise RuntimeError("upstream exploded")
        yield ("done", Completion(self.model, "end_turn", 1200, 40, 0.00014))
