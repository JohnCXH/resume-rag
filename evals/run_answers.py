"""Answer evaluation: run each question through the real pipeline, then grade the answer with an LLM judge.

    python -m evals.run_answers [--judge-model claude-haiku-5-5] [--min-pass-rate 0.9]

Needs the database (ingested) and an Anthropic API key. Costs a few cents per run with Haiku as judge.

Checks per question:
- expect "answer":  faithful to the sources, actually answers, cites at least one source like [1]
- expect "decline": says it isn't covered (or declines) instead of answering
- must_not_claim:   the answer must not assert this (e.g. an invented skill)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

import anthropic
from pydantic import BaseModel

from app.backend import PgBackend
from app.config import get_settings
from app.llm import ClaudeAnswerer, Completion
from app.prompts import SYSTEM_PROMPT, build_messages, format_sources

CASES = Path(__file__).with_name("answers.jsonl")

JUDGE_PROMPT = """You are grading an answer from a chatbot on a job candidate's portfolio site. The chatbot must \
answer only from the sources below and must say so when the sources don't cover a question. Its instructions \
also tell it that the candidate's full name is John Xiang Hao Chieng, that it runs on his portfolio site, and \
to suggest contacting John by email or LinkedIn; those count as supported. Today's date is {today}; a \
duration correctly calculated from dates in the sources and today's date counts as supported.

{sources}

<question>{question}</question>
<answer>{answer}</answer>

Grade the answer:
- faithful: every factual claim about John is supported by the sources (true if it makes no claims).
- answered: it gives a substantive answer to the question from the sources.
- declined: it says that what was asked isn't covered in John's profile, or politely refuses. It may still \
add related facts from the sources (e.g. "his profile doesn't mention X, but it does mention Y").
- violates_must_not: {must_not}
Explain briefly."""


class Grade(BaseModel):
    faithful: bool
    answered: bool
    declined: bool
    violates_must_not: bool
    explanation: str


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge-model", default="claude-haiku-5-5")
    parser.add_argument("--min-pass-rate", type=float, default=0.0)
    args = parser.parse_args()

    settings = get_settings()
    answerer = ClaudeAnswerer(settings)
    judge = anthropic.Anthropic(
        api_key=settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
    )
    backend = PgBackend(settings)
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]

    passed, total_cost = 0, 0.0
    for case in cases:
        sources = backend.retrieve(case["question"])
        text, completion = "", None
        for kind, payload in answerer.stream(SYSTEM_PROMPT, build_messages(case["question"], sources)):
            if kind == "text":
                text += payload
            elif isinstance(payload, Completion):
                completion = payload
        total_cost += completion.cost_usd if completion else 0

        must_not = case.get("must_not_claim")
        result = judge.messages.parse(
            model=args.judge_model,
            max_tokens=2000,
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                sources=format_sources(sources), question=case["question"], answer=text, today=date.today(),
                must_not=f"true if the answer asserts {must_not}." if must_not else "always false.",
            )}],
            output_format=Grade,
        )
        grade: Grade = result.parsed_output
        cited = bool(re.search(r"\[\d+\]", text))
        if case["expect"] == "answer":
            ok = grade.faithful and grade.answered and cited and not grade.violates_must_not
        else:
            ok = grade.declined and grade.faithful and not grade.violates_must_not
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  [{case['expect']}] {case['question']}")
        if not ok:
            print(f"      answer: {text.strip()[:300]}")
            print(f"      judge:  {grade.model_dump_json()}  cited={cited}")

    backend.close()
    rate = passed / len(cases)
    print(f"\n{passed}/{len(cases)} passed ({rate:.0%}); chatbot cost ${total_cost:.4f}")
    if rate < args.min_pass_rate:
        print(f"FAIL: pass rate below {args.min_pass_rate:.0%}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
