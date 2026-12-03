"""Load the approved knowledge base into Postgres: python -m scripts.ingest [--reset]"""

import argparse
from pathlib import Path

from app.config import get_settings
from app.db import connect, init_schema
from app.embeddings import get_embedder
from app.kb import load_kb
from app.store import upsert_chunks

KB_DIR = Path(__file__).resolve().parent.parent / "kb"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="drop and recreate all tables first")
    args = parser.parse_args()

    settings = get_settings()
    chunks = load_kb(KB_DIR)
    print(f"{len(chunks)} approved sections in {KB_DIR}")
    init_schema(settings.database_url, settings.embedding_dim, reset=args.reset)
    with connect(settings.database_url) as conn:
        stats = upsert_chunks(conn, chunks, get_embedder())
    print(", ".join(f"{k} {v}" for k, v in stats.items()))


if __name__ == "__main__":
    main()
