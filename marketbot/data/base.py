"""Data provider interface and a polite, retrying HTTP client.

Providers return lists of Candle. The cache lives in SQLite so repeated runs and
long backtests do not re-hit rate-limited free APIs.
"""

from __future__ import annotations

import json
import sqlite3
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, Optional

from ..config import Config
from ..model import Candle


class DataError(Exception):
    """Raised when a provider cannot return usable data."""


class Http:
    """Minimal HTTP GET with retries, backoff, and a shared rate limiter.

    CoinGecko's free endpoint is IP-shared and returns 429 aggressively; a
    module-level minimum interval between requests keeps us on the right side of
    it without each provider needing its own throttle.

    When a CoinGecko demo API key is configured it is sent as the
    `x-cg-demo-api-key` header, which raises the rate limits on the free plan.
    The key is never logged or written to results.
    """

    _last_request: float = 0.0

    def __init__(self, config: Optional[Config] = None):
        cfg = config or Config()
        self.timeout = cfg.http_timeout
        self.user_agent = cfg.user_agent
        self.max_retries = cfg.max_retries
        self.backoff = cfg.retry_backoff
        self.min_interval = cfg.request_min_interval
        self.extra_headers: dict = {}
        if cfg.coingecko_api_key:
            self.extra_headers["x-cg-demo-api-key"] = cfg.coingecko_api_key

    def _throttle(self) -> None:
        now = time.monotonic()
        gap = now - Http._last_request
        if gap < self.min_interval:
            time.sleep(self.min_interval - gap)
        Http._last_request = time.monotonic()

    def get_bytes(self, url: str, headers: Optional[dict] = None) -> bytes:
        merged = {"User-Agent": self.user_agent, **self.extra_headers}
        if headers:
            merged.update(headers)
        req = urllib.request.Request(url, headers=merged)
        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return resp.read()
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code == 429:
                    time.sleep(self.backoff ** attempt * 2)
                    e.close()
                    continue
                if 500 <= e.code < 600:
                    time.sleep(self.backoff ** attempt)
                    e.close()
                    continue
                e.close()
                raise DataError(f"HTTP {e.code} for {url}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last_err = e
                time.sleep(self.backoff ** attempt)
        raise DataError(f"request failed after {self.max_retries} attempts: {url} ({last_err})")

    def get_json(self, url: str) -> object:
        raw = self.get_bytes(url)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise DataError(f"invalid JSON from {url}: {e}") from e


class Provider(ABC):
    """Base class for market data sources."""

    name = "base"

    def __init__(self, config: Optional[Config] = None, http: Optional[Http] = None):
        self.config = config or Config()
        self.http = http or Http(self.config)

    @abstractmethod
    def fetch_candles(
        self,
        symbol: str,
        interval: str = "1d",
        limit: int = 365,
        *,
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
    ) -> list[Candle]:
        """Return candles ordered oldest -> newest."""
        raise NotImplementedError

    def resolve(self, symbol: str) -> str:
        """Map a user-facing symbol to this provider's native id."""
        return symbol

    def health(self) -> dict:
        return {"provider": self.name, "ok": True}


def candle_sort_key(c: Candle) -> tuple:
    return (c.ts, c.close)


def dedupe_candles(candles: Iterable[Candle]) -> list[Candle]:
    """Sort by timestamp and drop duplicate bars, keeping the last."""
    seen: dict[int, Candle] = {}
    for c in candles:
        seen[c.ts] = c
    return [seen[ts] for ts in sorted(seen)]


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def sqlite_connect(path: Path) -> sqlite3.Connection:
    ensure_parent(path)
    conn = sqlite3.connect(str(path), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn
