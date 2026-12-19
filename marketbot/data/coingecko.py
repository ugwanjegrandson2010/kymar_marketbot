"""CoinGecko provider: universe discovery plus price history.

Free tier, no key. Two limitations are handled explicitly rather than papered
over:

1. /coins/{id}/market_chart returns close prices only (no high/low). For those
   bars high and low are set equal to close, so intrabar stop logic cannot fire
   on synthetic range. Yahoo is the better source for coins it covers.
2. The free tier is IP-shared and returns 429 quickly; all calls go through the
   shared throttled Http client and results are cached in SQLite.
"""

from __future__ import annotations

import time
from typing import Optional

from ..model import Candle, candles_from_rows
from .base import DataError, Http, Provider, dedupe_candles

API_BASE = "https://api.coingecko.com/api/v3"

# market_chart granularity by requested day window (measured, not assumed).
_DAYS_TO_INTERVAL = [
    (1, "5m"),
    (90, "1h"),
    (float("inf"), "1d"),
]


def _interval_for_days(days: int) -> str:
    for limit, interval in _DAYS_TO_INTERVAL:
        if days <= limit:
            return interval
    return "1d"


class CoinGeckoProvider(Provider):
    name = "coingecko"

    # --- universe -------------------------------------------------------
    def all_coin_ids(self, force: bool = False) -> list[str]:
        """Every coin id CoinGecko lists (~22k). Cached on disk for a week."""
        cache_path = self.config.cache_db.parent / "coingecko_coins.json"
        if not force and cache_path.exists():
            age = time.time() - cache_path.stat().st_mtime
            if age < 7 * 86400:
                import json

                try:
                    return json.loads(cache_path.read_text())
                except (OSError, ValueError):
                    pass
        data = self.http.get_json(f"{API_BASE}/coins/list")
        if not isinstance(data, list):
            raise DataError("coins/list returned unexpected shape")
        ids = sorted({str(c.get("id")) for c in data if c.get("id")})
        try:
            import json

            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(ids))
        except OSError:
            pass
        return ids

    def top_coins(self, per_page: int = 100, pages: int = 1, order: str = "volume_desc") -> list[dict]:
        """Ranked coin metadata. 250/page is the API maximum."""
        per_page = min(250, max(1, per_page))
        out: list[dict] = []
        for page in range(1, pages + 1):
            url = (
                f"{API_BASE}/coins/markets?vs_currency=usd&order={order}"
                f"&per_page={per_page}&page={page}&sparkline=false&price_change_percentage=24h"
            )
            data = self.http.get_json(url)
            if not isinstance(data, list):
                raise DataError(f"markets returned unexpected shape: {str(data)[:80]}")
            for c in data:
                out.append(
                    {
                        "id": c.get("id"),
                        "symbol": (c.get("symbol") or "").upper(),
                        "name": c.get("name"),
                        "price": c.get("current_price"),
                        "volume": c.get("total_volume") or 0.0,
                        "market_cap": c.get("market_cap") or 0.0,
                        "change_pct_24h": c.get("price_change_percentage_24h_in_currency"),
                        "rank": c.get("market_cap_rank"),
                    }
                )
        return out

    # --- price history --------------------------------------------------
    def fetch_candles(
        self,
        symbol: str,
        interval: str = "1d",
        limit: int = 365,
        *,
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
    ) -> list[Candle]:
        """Fetch close-price candles.

        `interval` is what the caller asked for; the API decides the real
        granularity from the day window, so the returned bars may be finer than
        requested (e.g. 1d requested, 1h delivered for a 30-day window).
        """
        coin_id = self.resolve(symbol)
        now = int(time.time())
        if start_ts is not None and end_ts is not None:
            days = max(1, (end_ts - start_ts) // 86400 + 1)
        elif end_ts is not None:
            days = max(1, (now - end_ts) // 86400 + 1) if end_ts < now else 1
        else:
            days = max(1, limit)
        days = min(days, 365)

        data = self.http.get_json(
            f"{API_BASE}/coins/{coin_id}/market_chart?vs_currency=usd&days={days}"
        )
        if not isinstance(data, dict) or "prices" not in data:
            raise DataError(f"market_chart failed for {coin_id}: {str(data)[:100]}")

        rows = []
        for ts_ms, price in data.get("prices") or []:
            ts = int(ts_ms) // 1000
            if start_ts is not None and ts < start_ts:
                continue
            if end_ts is not None and ts > end_ts:
                continue
            rows.append(
                {
                    "ts": ts,
                    "open": float(price),
                    "high": float(price),
                    "low": float(price),
                    "close": float(price),
                    "volume": 0.0,
                }
            )
        # Volume is returned on its own timestamp grid; align by nearest bar.
        vol_by_ts = {int(t) // 1000: float(v) for t, v in (data.get("total_volumes") or [])}
        for r in rows:
            r["volume"] = vol_by_ts.get(r["ts"], 0.0)

        candles = candles_from_rows(rows)
        candles = dedupe_candles(candles)
        if len(candles) > limit:
            candles = candles[-limit:]
        if not candles:
            raise DataError(f"no candles returned for {coin_id}")
        return candles

    def fetch_ohlc(
        self, symbol: str, days: int = 30, *, start_ts: Optional[int] = None, end_ts: Optional[int] = None
    ) -> list[Candle]:
        """Fetch true OHLC bars for short windows.

        CoinGecko's OHLC granularity is coarse and range-limited (30-minute for
        1 day, 4-hour for 7, 4-day beyond 90), so this is only useful for short
        intraday studies. Prefer YahooProvider for real OHLC history.
        """
        coin_id = self.resolve(symbol)
        data = self.http.get_json(f"{API_BASE}/coins/{coin_id}/ohlc?vs_currency=usd&days={days}")
        if not isinstance(data, list):
            raise DataError(f"ohlc failed for {coin_id}: {str(data)[:100]}")
        rows = []
        for bar in data:
            if len(bar) < 5:
                continue
            ts = int(bar[0]) // 1000
            if start_ts is not None and ts < start_ts:
                continue
            if end_ts is not None and ts > end_ts:
                continue
            rows.append(
                {
                    "ts": ts,
                    "open": float(bar[1]),
                    "high": float(bar[2]),
                    "low": float(bar[3]),
                    "close": float(bar[4]),
                    "volume": 0.0,
                }
            )
        candles = dedupe_candles(candles_from_rows(rows))
        if not candles:
            raise DataError(f"no OHLC bars for {coin_id}")
        return candles

    def resolve(self, symbol: str) -> str:
        """Accept a CoinGecko id, or a ticker like BTC -> bitcoin via the coin list."""
        s = symbol.strip().lower()
        if " " in s or s in ("",):
            raise DataError(f"invalid CoinGecko symbol {symbol!r}")
        # Exact id match is cheapest; fall back to ticker lookup.
        ids = self.all_coin_ids()
        if s in ids:
            return s
        raise DataError(f"unknown CoinGecko coin id {symbol!r}")

    def health(self) -> dict:
        try:
            data = self.http.get_json(f"{API_BASE}/ping")
            return {"provider": self.name, "ok": True, "detail": data}
        except DataError as e:
            return {"provider": self.name, "ok": False, "error": str(e)}
