"""Universe management: which symbols are actually tradable.

Two filters matter and both are applied rather than assumed:
  * liquidity — a coin with no volume cannot be entered or exited at size;
  * data availability — a symbol is only usable if a provider returns candles.

The default universe is the liquid majors plus a configurable long tail, so a
backtest runs quickly; `--all-coingecko` widens it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable, Optional

from ..config import Config
from ..model import Candle
from .base import DataError, Provider
from .cache import CandleCache
from .coingecko import CoinGeckoProvider
from .yahoo import YahooProvider


@dataclass
class Asset:
    symbol: str                 # canonical symbol, e.g. "BTC-USD"
    provider: str               # "yahoo" | "coingecko"
    name: str = ""
    kind: str = "crypto"        # crypto | stock | etf | fx | commodity
    price: Optional[float] = None
    volume: Optional[float] = None
    market_cap: Optional[float] = None
    rank: Optional[int] = None
    native_id: str = ""         # provider's own id
    tags: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# Liquid majors. These are the symbols a first backtest should run on: deep
# markets, reliable data on both providers, and meaningful history.
#
# MATIC-USD used to be here. Polygon migrated to POL in 2024 and Yahoo delisted
# MATIC-USD entirely, so the symbol 404s on Yahoo and `matic-network` returns no
# candles on CoinGecko — a dead entry that silently dropped a row from every
# default-universe run. LTC-USD is the verified replacement (400 daily bars,
# real OHLCV, slug `litecoin`). Verify any change with:
#   python -m marketbot universe --verify
DEFAULT_CRYPTO = [
    ("BTC-USD", "bitcoin", "Bitcoin"),
    ("ETH-USD", "ethereum", "Ethereum"),
    ("SOL-USD", "solana", "Solana"),
    ("XRP-USD", "ripple", "XRP"),
    ("ADA-USD", "cardano", "Cardano"),
    ("DOGE-USD", "dogecoin", "Dogecoin"),
    ("AVAX-USD", "avalanche-2", "Avalanche"),
    ("DOT-USD", "polkadot", "Polkadot"),
    ("LINK-USD", "chainlink", "Chainlink"),
    ("LTC-USD", "litecoin", "Litecoin"),
]

DEFAULT_STOCKS = [
    ("AAPL", "", "Apple Inc."),
    ("MSFT", "", "Microsoft Corp."),
    ("NVDA", "", "NVIDIA Corp."),
    ("AMZN", "", "Amazon.com Inc."),
    ("GOOGL", "", "Alphabet Inc."),
    ("META", "", "Meta Platforms Inc."),
    ("TSLA", "", "Tesla Inc."),
    ("JPM", "", "JPMorgan Chase & Co."),
    ("XOM", "", "Exxon Mobil Corp."),
    ("TMO", "", "Thermo Fisher Scientific"),
]


class Universe:
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.cache = CandleCache(self.config)
        self.coingecko = CoinGeckoProvider(self.config)
        self.yahoo = YahooProvider(self.config)

    def close(self) -> None:
        self.cache.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- construction ----------------------------------------------------
    def defaults(self, include_stocks: bool = True) -> list[Asset]:
        assets: list[Asset] = []
        for symbol, native, name in DEFAULT_CRYPTO:
            assets.append(
                Asset(
                    symbol=symbol,
                    provider="yahoo",
                    native_id=native,
                    name=name,
                    kind="crypto",
                    tags=["major"],
                )
            )
        if include_stocks:
            for symbol, native, name in DEFAULT_STOCKS:
                assets.append(
                    Asset(symbol=symbol, provider="yahoo", name=name, kind="stock", tags=["major"])
                )
        return assets

    def from_coingecko_top(
        self, pages: int = 4, per_page: int = 100, *, min_volume_usd: float = 5_000_000.0
    ) -> list[Asset]:
        """Top CoinGecko coins by 24h volume, filtered to genuinely liquid ones.

        4 pages x 100 = the 400 most-traded coins. The volume floor drops
        long-tail tokens that cannot be traded at any realistic size.
        """
        coins = self.coingecko.top_coins(per_page=per_page, pages=pages)
        out = []
        for c in coins:
            vol = float(c.get("volume") or 0.0)
            if vol < min_volume_usd:
                continue
            out.append(
                Asset(
                    symbol=(c["symbol"] or "").upper() + "-USD" if c.get("symbol") else c["id"],
                    provider="coingecko",
                    native_id=c["id"] or "",
                    name=c.get("name") or c["id"],
                    kind="crypto",
                    price=c.get("price"),
                    volume=vol,
                    market_cap=c.get("market_cap"),
                    rank=c.get("rank"),
                    tags=["coingecko-top"],
                )
            )
        return out

    def verify(self, assets: Iterable[Asset], *, interval: str = "1d", min_bars: int = 60) -> dict:
        """Probe each asset and report which ones actually return usable data.

        A symbol that fails here is excluded from backtests rather than
        silently producing zero trades.

        The id sent to each provider is provider-specific: `native_id` is the
        CoinGecko slug (e.g. "cardano"), which Yahoo would only ever 404 on.
        A yahoo asset must be queried by its canonical symbol ("ADA-USD").
        """
        ok, failed = [], []
        for a in assets:
            provider = self._provider_for(a)
            query = a.native_id if provider is self.coingecko else a.symbol
            try:
                candles = provider.fetch_candles(query, interval=interval, limit=min_bars)
            except DataError as e:
                failed.append({"symbol": a.symbol, "error": str(e)})
                continue
            except Exception as e:
                # A transport error must not abort verification of the rest of
                # the universe; report it as a per-asset failure instead.
                failed.append({"symbol": a.symbol, "error": f"{type(e).__name__}: {e}"})
                continue
            if len(candles) < min_bars:
                failed.append(
                    {"symbol": a.symbol, "error": f"only {len(candles)} bars (<{min_bars})"}
                )
                continue
            a.price = candles[-1].close
            ok.append(a)
        return {"ok": [a.to_dict() for a in ok], "failed": failed, "total": len(ok) + len(failed)}

    def _provider_for(self, asset: Asset) -> Provider:
        return self.yahoo if asset.provider == "yahoo" else self.coingecko

    # -- persistence -----------------------------------------------------
    def save(self, assets: Iterable[Asset], path: Optional[Path] = None) -> Path:
        path = path or (self.config.cache_db.parent / "universe.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([a.to_dict() for a in assets], indent=2))
        return path

    def load(self, path: Optional[Path] = None) -> list[Asset]:
        path = path or (self.config.cache_db.parent / "universe.json")
        if not path.exists():
            return []
        raw = json.loads(path.read_text())
        return [Asset(**{k: v for k, v in d.items() if k in Asset.__dataclass_fields__}) for d in raw]

    def build_default(self, *, include_stocks: bool = True, long_tail_pages: int = 0) -> list[Asset]:
        assets = self.defaults(include_stocks=include_stocks)
        if long_tail_pages > 0:
            existing = {a.symbol for a in assets}
            for a in self.from_coingecko_top(pages=long_tail_pages):
                if a.symbol not in existing:
                    assets.append(a)
        self.save(assets)
        return assets
