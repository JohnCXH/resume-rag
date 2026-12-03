import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def database_url(tmp_path_factory) -> str:
    """Postgres with pgvector: $TEST_DATABASE_URL in CI (Docker service), otherwise a throwaway local pgserver."""
    url = os.environ.get("TEST_DATABASE_URL")
    if url:
        return url
    pgserver = pytest.importorskip("pgserver", reason="set TEST_DATABASE_URL or install pgserver")
    server = pgserver.get_server(tmp_path_factory.mktemp("pg"), cleanup_mode="stop")
    return server.get_uri()
