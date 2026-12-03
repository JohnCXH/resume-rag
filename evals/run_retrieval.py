"""Retrieval evaluation: does the right knowledge-base section come back for each question?

    python -m evals.run_retrieval [--min-hit-rate 0.9]

Compares semantic-only, keyword-only and hybrid (RRF) retrieval on evals/retrieval.jsonl.
A question counts as a hit at k if any of its expected sections is in the top k.
No LLM is involved, so this is free to run on every push.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.config import get_settings
from app.db import connect
from app.embeddings import get_embedder
from app.store import KEYWORD_SQL, VECTOR_SQL, rrf

CASES = Path(__file__).with_name("retrieval.jsonl")


def first_hit_rank(ranked: list[str], expected: set[str]) -> int | None:
    return next((i for i, cid in enumerate(ranked, start=1) if cid in expected), None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-hit-rate", type=float, default=0.0, help="fail if hybrid hit@k is below this")
    args = parser.parse_args()

    settings = get_settings()
    k = settings.top_k
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    embedder = get_embedder()

    ranks: dict[str, list[int | None]] = {"semantic": [], "keyword": [], "hybrid": []}
    misses = []
    with connect(settings.database_url) as conn:
        known = {r[0] for r in conn.execute("select id from chunks").fetchall()}
        for case in cases:
            expected = set(case["expected"])
            unknown = expected - known
            if unknown:
                raise SystemExit(f"eval references sections that don't exist: {sorted(unknown)}")
            vec = embedder.embed_query(case["question"])
            n = settings.semantic_candidates
            semantic = [r[0] for r in conn.execute(VECTOR_SQL, (vec, n)).fetchall()]
            keyword = [r[0] for r in conn.execute(KEYWORD_SQL, (case["question"], n)).fetchall()]
            # keyword-only is scored on its full list; in the hybrid it votes with its top few, as in production
            hybrid = [cid for cid, _ in rrf([semantic, keyword[: settings.keyword_candidates]])]
            for name, ranked in (("semantic", semantic), ("keyword", keyword), ("hybrid", hybrid)):
                ranks[name].append(first_hit_rank(ranked, expected))
            if (ranks["hybrid"][-1] or k + 1) > k:
                misses.append((case["question"], hybrid[:3]))

    n = len(cases)
    print(f"{n} questions, top_k={k}\n")
    print(f"{'method':<10}{'hit@1':>8}{f'hit@{k}':>8}{'MRR':>8}")
    for name, rs in ranks.items():
        hit1 = sum(1 for r in rs if r == 1) / n
        hitk = sum(1 for r in rs if r and r <= k) / n
        mrr = sum(1 / r for r in rs if r and r <= k) / n
        print(f"{name:<10}{hit1:>8.2f}{hitk:>8.2f}{mrr:>8.2f}")
    if misses:
        print("\nhybrid misses:")
        for question, top in misses:
            print(f"  {question!r} -> {top}")

    hybrid_hit = sum(1 for r in ranks["hybrid"] if r and r <= k) / n
    if hybrid_hit < args.min_hit_rate:
        print(f"\nFAIL: hybrid hit@{k} {hybrid_hit:.2f} < {args.min_hit_rate}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
