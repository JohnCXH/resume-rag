"""Local Postgres + pgvector without Docker (via pgserver): python -m scripts.dev_db

Starts a server with its data in .pgdata/ (it keeps running after this script exits)
and prints the DATABASE_URL to put in .env.
"""

from pathlib import Path

import pgserver

DATA_DIR = Path(__file__).resolve().parent.parent / ".pgdata"


def main() -> None:
    server = pgserver.get_server(DATA_DIR, cleanup_mode=None)
    print(f"DATABASE_URL={server.get_uri()}")


if __name__ == "__main__":
    main()
