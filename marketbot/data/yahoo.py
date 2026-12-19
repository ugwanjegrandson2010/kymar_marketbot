"""Yahoo Finance provider via the public v8 chart endpoint.

Chosen over the yfinance package deliberately: it needs no install (disk is
tight and the network is throttled here), it returns true OHLCV, and the v8
endpoint serves both stocks/ETFs and crypto majors (BTC-USD, ETH-USD, ...).

Note: this is an unofficial, unauthenticated endpoint. It is fine for research
and paper trading; it is not a licensed market data feed.
"""

from __future__ import annotations

import re
from typing import Optional

from ..model import Candle, candles_from_rows
from .base import DataError, Provider, dedupe_candles

CHART_BASE = "https://query1.finance.yahoo.com/v8/finance/chart"

_INTERVALS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
    "1w": 604800,
}

_RANGE_FOR_INTERVAL = {"1m": "1mo", "5m": "1mo", "15m": "1mo", "30m": "1mo", "1h": "2y", "4h": "5y", "1d": "10y", "1w": "30y"}

# CoinGecko ticker -> Yahoo symbol for the majors CoinGecko covers.
_CG_TO_YAHOO = {
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "SOL": "SOL-USD",
    "XRP": "XRP-USD",
    "ADA": "ADA-USD",
    "DOGE": "DOGE-USD",
    "AVAX": "AVAX-USD",
    "DOT": "DOT-USD",
    "LINK": "LINK-USD",
    "MATIC": "MATIC-USD",
    "LTC": "LTC-USD",
    "BCH": "BCH-USD",
    "ATOM": "ATOM-USD",
    "XLM": "XLM-USD",
    "UNI": "UNI-USD",
    "AAVE": "AAVE-USD",
}


class YahooProvider(Provider):
    name = "yahoo"

    def resolve(self, symbol: str) -> str:
        s = symbol.strip().upper()
        if s in _CG_TO_YAHOO:
            return _CG_TO_YAHOO[s]
        # Anything already containing a dash (BTC-USD) or an = (EURUSD=X) passes.
        if "-" in s or "=" in s or s.endswith(".F") or s.endswith(".DE") or s.endswith(".L"):
            return s
        if not re.fullmatch(r"[A-Z0-9.\-^=]{1,12}", s):
            raise DataError(f"invalid Yahoo symbol {symbol!r}")
        return s

    def fetch_candles(
        self,
        symbol: str,
        interval: str = "1d",
        limit: int = 365,
        *,
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
    ) -> list[Candle]:
        ysym = self.resolve(symbol)
        interval = interval if interval in _INTERVALS else "1d"
        period1 = start_ts if start_ts is not None else 0
        period2 = end_ts if end_ts is not None else int(1e12)
        if period1 and period2:
            url = f"{CHART_BASE}/{ysym}?period1={period1}&period2={period2}&interval={interval}&events=div,split"
        else:
            rng = _RANGE_FOR_INTERVAL.get(interval, "10y")
            url = f"{CHART_BASE}/{ysym}?range={rng}&interval={interval}&events=div,split"

        data = self.http.get_json(url)
        if not isinstance(data, dict):
            raise DataError(f"unexpected chart payload for {ysym}")
        result = (data.get("chart") or {}).get("result")
        error = (data.get("chart") or {}).get("error")
        if error and not result:
            raise DataError(f"Yahoo error for {ysym}: {error}")
        if not result:
            raise DataError(f"no data for {ysym}")
        result = result[0]

        ts = result.get("timestamp") or []
        quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
        opens = quote.get("open") or []
        highs = quote.get("high") or []
        lows = quote.get("low") or []
        closes = quote.get("close") or []
        volumes = quote.get("volume") or []

        rows = []
        for i, t in enumerate(ts):
            try:
                close = float(closes[i]) if i < len(closes) and closes[i] is not None else None
            except (TypeError, ValueError):
                close = None
            if close is None or close <= 0:
                continue  # market closed / no trade that bar
            rows.append(
                {
                    "ts": int(t),
                    "open": _f(opens, i, close),
                    "high": _f(highs, i, close),
                    "low": _f(lows, i, close),
                    "close": close,
                    "volume": _f(volumes, i, 0.0),
                }
            )
        candles = dedupe_candles(candles_from_rows(rows))
        if len(candles) > limit:
            candles = candles[-limit:]
        if not candles:
            raise DataError(f"no candles for {ysym}")
        return candles

    def health(self) -> dict:
        try:
            self.fetch_candles("BTC-USD", interval="1d", limit=5)
            return {"provider": self.name, "ok": True}
        except DataError as e:
            return {"provider": self.name, "ok": False, "error": str(e)}


def _f(seq: list, i: int, default: Optional[float]) -> float:
    """Read seq[i] as float, falling back to default when missing/null."""
    if i >= len(seq):
        return float(default or 0.0)
    v = seq[i]
    if v is None:
        return float(default or 0.0)
    try:
        return float(v)
    except (TypeError, ValueError):
        return float(default or 0.0)
