"""Answer generation with Claude, streamed token by token."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, Protocol

import anthropic

from app.config import Settings, get_settings

REFUSAL_TEXT = "Sorry, I can't help with that. I can answer questions about John's professional background."


@dataclass(frozen=True)
class Completion:
    model: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float


Event = tuple[Literal["text"], str] | tuple[Literal["done"], Completion]


class Answerer(Protocol):
    model: str

    def stream(self, system: str, messages: list[dict]) -> Iterator[Event]: ...


def cost_usd(input_tokens: int, output_tokens: int, settings: Settings) -> float:
    return (
        input_tokens * settings.price_input_per_mtok + output_tokens * settings.price_output_per_mtok
    ) / 1_000_000


class ClaudeAnswerer:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.model = settings.anthropic_model
        key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
        # Without an explicit key the SDK falls back to ANTHROPIC_API_KEY or a saved `ant auth login` profile.
        self._client = anthropic.Anthropic(api_key=key, timeout=30.0, max_retries=2)

    def stream(self, system: str, messages: list[dict]) -> Iterator[Event]:
        emitted = False
        with self._client.messages.stream(
            model=self.model,
            max_tokens=self._settings.max_output_tokens,
            system=system,
            messages=messages,
            output_config={"effort": self._settings.effort},
        ) as stream:
            for text in stream.text_stream:
                emitted = True
                yield ("text", text)
            final = stream.get_final_message()

        if final.stop_reason == "refusal" and not emitted:
            yield ("text", REFUSAL_TEXT)
        usage = final.usage
        yield (
            "done",
            Completion(
                model=final.model,
                stop_reason=final.stop_reason,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cost_usd=cost_usd(usage.input_tokens, usage.output_tokens, self._settings),
            ),
        )


@lru_cache(maxsize=1)
def get_answerer() -> Answerer:
    return ClaudeAnswerer(get_settings())
