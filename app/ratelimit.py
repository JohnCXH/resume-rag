"""Fixed-window rate limiting stored in Postgres, so no Redis is needed on the free tier.

Two limits: per visitor per hour, and a global daily cap that bounds the worst-case API bill.
Visitors are identified by a salted hash of their IP address; raw IPs are never stored.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from datetime import UTC, datetime

import psycopg

GLOBAL_BUCKET = "__global__"

COUNT_SQL = """
insert into rate_limits (bucket, window_start, count)
values (%s, date_trunc(%s, now()), 1)
on conflict (bucket, window_start) do update set count = rate_limits.count + 1
returning count
"""


@dataclass(frozen=True)
class Decision:
    allowed: bool
    retry_after: int = 0
    reason: str = ""


def client_hash(ip: str, salt: str) -> str:
    return hmac.new(salt.encode(), ip.encode(), hashlib.sha256).hexdigest()[:32]


def seconds_until_next(unit: str, now: datetime | None = None) -> int:
    now = now or datetime.now(UTC)
    seconds = now.minute * 60 + now.second
    if unit == "hour":
        return 3600 - seconds
    return 86400 - (now.hour * 3600 + seconds)


def check_and_count(conn: psycopg.Connection, client: str, per_hour: int, global_per_day: int) -> Decision:
    with conn.transaction():
        mine = conn.execute(COUNT_SQL, (client, "hour")).fetchone()[0]
        everyone = conn.execute(COUNT_SQL, (GLOBAL_BUCKET, "day")).fetchone()[0]
        if mine == 1:  # first request in a new window: a good moment to drop old windows
            conn.execute("delete from rate_limits where window_start < now() - interval '2 days'")
    if everyone > global_per_day:
        return Decision(False, seconds_until_next("day"), "global")
    if mine > per_hour:
        return Decision(False, seconds_until_next("hour"), "client")
    return Decision(True)
