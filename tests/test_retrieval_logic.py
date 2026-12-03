from datetime import UTC, datetime

from app.config import Settings
from app.llm import cost_usd
from app.ratelimit import client_hash, seconds_until_next
from app.store import rrf


def test_rrf_rewards_agreement():
    fused = rrf([["a", "b", "c"], ["c", "a"]])
    assert [i for i, _ in fused] == ["a", "c", "b"]


def test_rrf_scores():
    (top, score), *_ = rrf([["x"], ["x"]], k=60)
    assert top == "x"
    assert abs(score - 2 / 61) < 1e-12


def test_rrf_ties_are_deterministic():
    assert [i for i, _ in rrf([["b"], ["a"]])] == ["a", "b"]


def test_rrf_empty():
    assert rrf([[], []]) == []


def test_client_hash_is_salted_and_stable():
    assert client_hash("1.2.3.4", "s1") == client_hash("1.2.3.4", "s1")
    assert client_hash("1.2.3.4", "s1") != client_hash("1.2.3.4", "s2")
    assert "1.2.3.4" not in client_hash("1.2.3.4", "s1")


def test_seconds_until_next_window():
    now = datetime(2026, 12, 3, 10, 59, 30, tzinfo=UTC)
    assert seconds_until_next("hour", now) == 30
    assert seconds_until_next("day", now) == 13 * 3600 + 30


def test_cost_uses_configured_prices():
    s = Settings(price_input_per_mtok=0.10, price_output_per_mtok=0.50)
    assert abs(cost_usd(3000, 300, s) - 0.00045) < 1e-12
