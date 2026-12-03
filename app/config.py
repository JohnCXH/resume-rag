"""Settings, read from environment variables (or a local .env file)."""

import os
from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://postgres:postgres@localhost:5432/resume_rag"
    anthropic_api_key: SecretStr | None = None

    # Generation
    anthropic_model: str = "claude-haiku-5-5"
    effort: str = "low"
    max_output_tokens: int = 2000
    # USD per million tokens for the model above (Claude Haiku 5.5, prompts up to 100K tokens)
    price_input_per_mtok: float = 0.10
    price_output_per_mtok: float = 0.50

    # Retrieval
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    # On Vercel only /tmp is writable: the model downloads there on a cold start and stays while the instance is warm.
    fastembed_cache: str = "/tmp/fastembed" if os.environ.get("VERCEL") else ".cache/fastembed"
    top_k: int = 5
    semantic_candidates: int = 20
    # Keyword search only gets to vote with its strongest few matches: with more, sections that merely
    # mention common words ("work", "John") outvote the right one. Chosen with evals/run_retrieval.py.
    keyword_candidates: int = 3

    # Abuse and cost protection
    allowed_origins: list[str] = ["https://johncxh.xyz", "https://www.johncxh.xyz", "http://localhost:3000"]
    rate_limit_per_hour: int = 20
    global_limit_per_day: int = 500
    client_hash_salt: SecretStr = SecretStr("dev-only-salt")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
