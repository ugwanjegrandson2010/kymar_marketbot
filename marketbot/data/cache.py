"""SQLite candle cache.

Free market APIs are rate limited, and a 3-year backtest over 50 symbols is
hundreds of requests. Caching by (provider, symbol, interval) with a TTL turns
that into a handful of network calls and makes backtests reproducible.
"""

from __future__ import annotations

import json
import time
from typing import Iterable, Optional

from ..config import Config
from ..model import Candle, candles_from_rows
from .base import sqlite_connect


_SCHEMA = """
CREATE TABLE IF NOT EXISTS candles (
    provider   TEXT NOT NULL,
    symbol     TEXT NOT NULL,
    interval   TEXT NOT NULL,
    ts         INTEGER NOT NULL,
    open       REAL NOT NULL,
    high       REAL NOT NULL,
    low        REAL NOT NULL,
    close      REAL NOT NULL,
    volume     REAL NOT NULL DEFAULT 0,
    fetched_at REAL NOT NULL,
    PRIMARY KEY (provider, symbol, interval, ts)
);
CREATE INDEX IF NOT EXISTS idx_candles_lookup
    ON candles (provider, symbol, interval, ts);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


class CandleCache:
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.ttl = self.config.cache_ttl_seconds
        self.conn = sqlite_connect(self.config.cache_db)
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- reads -----------------------------------------------------------
    def get(
        self,
        provider: str,
        symbol: str,
        interval: str,
        *,
        min_ts: Optional[int] = None,
        max_ts: Optional[int] = None,
    ) -> list[Candle]:
        sql = (
            "SELECT ts, open, high, low, close, volume FROM candles "
            "WHERE provider=? AND symbol=? AND interval=?"
        )
        args: list = [provider, symbol.upper(), interval]
        if min_ts is not None:
            sql += " AND ts>=?"
            args.append(int(min_ts))
        if max_ts is not None:
            sql += " AND ts<=?"
            args.append(int(max_ts))
        sql += " ORDER BY ts ASC"
        rows = self.conn.execute(sql, args).fetchall()
        return candles_from_rows(
            [
                {"ts": r[0], "open": r[1], "high": r[2], "low": r[3], "close": r[4], "volume": r[5]}
                for r in rows
            ]
        )

    def is_fresh(
        self, provider: str, symbol: str, interval: str, *, min_ts: Optional[int] = None
    ) -> bool:
        """True when the cache holds rows at or after min_ts fetched within TTL."""
        sql = (
            "SELECT MAX(ts), MAX(fetched_at) FROM candles "
            "WHERE provider=? AND symbol=? AND interval=?"
        )
        args: list = [provider, symbol.upper(), interval]
        if min_ts is not None:
            sql += " AND ts>=?"
            args.append(int(min_ts))
        row = self.conn.execute(sql, args).fetchone()
        if not row or row[0] is None:
            return False
        return (time.time() - (row[1] or 0.0)) < self.ttl

    def coverage(self, provider: str, symbol: str, interval: str) -> Optional[dict]:
        row = self.conn.execute(
            "SELECT COUNT(*), MIN(ts), MAX(ts), MAX(fetched_at) FROM candles "
            "WHERE provider=? AND symbol=? AND interval=?",
            (provider, symbol.upper(), interval),
        ).fetchone()
        if not row or not row[0]:
            return None
        return {
            "bars": row[0],
            "first_ts": row[1],
            "last_ts": row[2],
            "fetched_at": row[3],
            "stale_seconds": round(time.time() - (row[3] or 0.0), 1),
        }

    # -- writes ----------------------------------------------------------
    def put(
        self,
        provider: str,
        symbol: str,
        interval: str,
        candles: Iterable[Candle],
    ) -> int:
        now = time.time()
        rows = [
            (
                provider,
                symbol.upper(),
                interval,
                int(c.ts),
                float(c.open),
                float(c.high),
                float(c.low),
                float(c.close),
                float(c.volume or 0.0),
                now,
            )
            for c in candles
            if c.close > 0
        ]
        if not rows:
            return 0
        self.conn.executemany(
            "INSERT OR REPLACE INTO candles "
            "(provider, symbol, interval, ts, open, high, low, close, volume, fetched_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        self.conn.commit()
        return len(rows)

    def invalidate(self, provider: str, symbol: str, interval: Optional[str] = None) -> int:
        if interval is None:
            cur = self.conn.execute(
                "DELETE FROM candles WHERE provider=? AND symbol=?",
                (provider, symbol.upper()),
            )
        else:
            cur = self.conn.execute(
                "DELETE FROM candles WHERE provider=? AND symbol=? AND interval=?",
                (provider, symbol.upper(), interval),
            )
        self.conn.commit()
        return cur.rowcount

    def set_meta(self, key: str, value: object) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?,?)",
            (key, json.dumps(value)),
        )
        self.conn.commit()

    def get_meta(self, key: str) -> Optional[object]:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        if not row:
            return None
        try:
            return json.loads(row[0])
        except (TypeError, ValueError):
            return row[0]

    def stats(self) -> dict:
        row = self.conn.execute("SELECT COUNT(*), COUNT(DISTINCT symbol) FROM candles").fetchone()
        return {"bars": row[0], "symbols": row[1], "db": str(self.config.cache_db)}
