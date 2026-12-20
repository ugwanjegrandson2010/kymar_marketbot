# MarketBot

+------------------------------------------------------------------------+
|                                                                        |
|                     K Y M A R _ M A R K E T B O T                      |
|                                                                        |
+------------------------------------------------------------------------+

An algorithmic trading system: backtest, paper trade, and — only behind an explicit
opt-in — trade live. Covers crypto (CoinGecko) and stocks/ETFs (Yahoo Finance).
Standard library only: no pandas, no numpy, no yfinance, no install step.

```
python -m marketbot backtest --symbol BTC-USD --strategy sma_crossover
python -m marketbot compare --symbol ETH-USD
python -m marketbot firm --symbol BTC-USD
./marketbot-tui                    # or: python -m marketbot.tui_main
python -m marketbot.api            # HTTP + dashboard on 127.0.0.1:8000
```

---

## The one thing to know before anything else

**Live trading cannot be reached by accident.** It requires all three of:

1. `MARKETBOT_LIVE_TRADING=1` in the environment
2. an exchange name and API credentials
3. the literal confirmation phrase: `I understand this trades real money`

`broker/live.py` refuses to construct without all three, and `load_broker()`
returns a `PaperBroker` on every other path. There is no code path that enables
live trading implicitly, and no HTTP endpoint that places a live order.

`python -m marketbot live-status` reports which of the three is missing, and
never prints a credential:

```json
{
  "live_enabled": false,
  "reason": "MARKETBOT_LIVE_TRADING is not enabled (refusing live trading)",
  "exchange": null,
  "has_key": false,
  "has_secret": false,
  "sandbox": false,
  "confirmation_required": "I understand this trades real money"
}
```

**This is educational software. Nothing here is financial advice.** Backtested
results are not predictions. Most strategies in this repo lose money.

---

## What is here

| Area | Contents |
| --- | --- |
| `data/` | CoinGecko provider (all ~22k coins, paginated, demo-key aware), Yahoo provider (stocks, ETFs, crypto majors — full OHLCV), SQLite candle cache with TTL, universe builder with a liquidity floor |
| `indicators/` | 62 indicators across trend, momentum, volatility, volume, and candlestick patterns, plus a name registry |
| `strategies/` | 36 strategies: classic indicator systems, 12 attributed to named traders, and a composite strategy that votes across every indicator |
| `backtest/` | Event-driven engine with fees, slippage, and next-bar execution; metrics; walk-forward optimizer with parameter-stability analysis |
| `risk/` | Position sizing from stop distance (not conviction), quarter-Kelly, volatility targeting, and hard drawdown / daily-loss kill switches |
| `broker/` | Paper broker and a locked live broker behind a shared interface |
| `ai/` | Pluggable advisor (local rules or Hermes CLI) plus a multi-agent firm: analysts → bull/bear debate → trader → risk veto → portfolio approval |
| `art.py` | Terminal component library: palette with 256-colour detection, banner, rule, notice, panel, table, sparkline, gauge, stat — all width-aware for double-width glyphs |
| `report.py` | The explained-statistics renderer. Every number is printed with the sentence that says what it means and when it is meaningless |
| `tui.py` | Curses terminal UI: Markets, Backtest, Compare, Optimize, AI Firm, Indicators, Risk |
| `api.py` + `dashboard/` | FastAPI service (13 routes) and a dark web dashboard |
| `scripts/` | `verify_indicators.py`, `debug_harness.py`, `audit_exit_paths.py` |
| `verify.sh` | The four-gate verification suite — see [Verification](#verification) |

## Design decisions that matter

**No look-ahead.** A signal generated at bar *i* is filled at bar *i+1*'s open.
The strategy only ever receives `candles[:i+1]`. Every indicator returns a list
aligned to its input with `None` in warm-up positions, and
`scripts/verify_indicators.py` checks that truncating the future leaves past
values unchanged.

**Breakouts compare against prior bars.** A Donchian channel computed through bar
*i* contains bar *i*'s own high, so `close > channel_high` can never fire. Every
breakout strategy compares against the channel at *i-1*. This is the kind of bug
that produces a perfect-looking backtest with zero trades; `test_backtest.py`
now asserts that strategies actually trade.

**A strategy that can only go long is a strategy that never exits.** Most
strategies here flip direction and therefore test both sides of the market. A
few do not, and `scripts/audit_exit_paths.py` names them rather than letting a
bull-market-only result look like skill:

```
structurally one-directional: ['atr_breakout', 'connors_2rsi', 'minervini_sepa']
```

Run it after adding a strategy. A long-only strategy on a single uptrend window
has demonstrated one entry, not repeated trading skill.

**Fees and slippage are real.** 0.1% per side plus 0.05% adverse slippage by
default. A test asserts that a non-zero fee produces a different result from a
zero fee, so the cost model cannot silently vanish.

**Risk is external to strategy.** Position size comes from `risk_per_trade` and
the stop distance, never from how confident the signal feels. A breached
drawdown or daily-loss limit halts trading until explicitly reset, and the risk
manager's veto cannot be overridden by the portfolio manager.

**CoinGecko's limits are respected, not hidden.** Its `market_chart` endpoint
returns close prices only — no high/low — so bars from it carry `high == low`
and cannot trigger intrabar stops. Yahoo is the primary source for coins it
covers, because it supplies real OHLCV. The volume floor in the universe
builder drops long-tail tokens that cannot be traded at size.

**Statistics are explained, not just printed.** A Sharpe ratio over two trades
is noise, and a win rate over zero trades does not exist. `report.py` prints
each metric next to the caveat that applies to it, so a table cannot be read as
a stronger claim than the sample supports.

## Commands

The market-facing commands take `--symbol`, `--interval`, and `--bars`;
`backtest`, `compare`, `optimize`, `paper`, and `firm` also take `--json`, which
is the form the API and dashboard consume.

| Command | What it does |
| --- | --- |
| `universe` | Build (`--build`, `--long-tail-pages N`, `--crypto-only`) or verify (`--verify`) the tradable universe |
| `indicators` | List the registry (`--list`) or compute one indicator for one symbol (`--name`, `--period`) |
| `backtest` | One strategy, one symbol, full metrics and trade list |
| `compare` | Rank strategies on one symbol (`--strategy` / `--strategies` subset) |
| `optimize` | Walk-forward with a train/test split and out-of-sample scoring (`--score sharpe\|sortino\|calmar`) |
| `paper` | Run the strategy against freshly fetched candles through the paper broker |
| `live-status` | Report exactly which of the three live-trading gates is unmet |
| `advise` | Ask the advisor for a recommendation (`--advisor local\|hermes`) |
| `firm` | The multi-agent pipeline (`--advisor local\|hermes\|none`, `--kind crypto\|stock`) |

`paper` is a single simulated run over live-fetched candles, not a background
loop — it starts a fresh paper account, replays the fetched window, and reports
the resulting positions and equity. It is a dry run, not a session.

## Quick start

```bash
cd ~/market-bot

# no install needed
python -m marketbot indicators --list

# build and check the tradable universe
python -m marketbot universe --build
python -m marketbot universe --verify

# backtest one strategy
python -m marketbot backtest --symbol BTC-USD --strategy turtle_breakout

# rank every strategy on one symbol
python -m marketbot compare --symbol ETH-USD

# walk-forward optimize (train/test split, out-of-sample scoring)
python -m marketbot optimize --strategy sma_crossover --symbol BTC-USD

# what going live would still require
python -m marketbot live-status

# the multi-agent firm
python -m marketbot firm --symbol BTC-USD

# terminal UI
./marketbot-tui

# web dashboard + API
python -m marketbot.api          # then open http://127.0.0.1:8000
```

## The terminal UI

`marketbot-tui` is a small shell launcher for `python -m marketbot.tui_main`, so
it works from any directory. Curses from the standard library, deliberately: no
install, works over SSH, cannot be broken by a dependency update.

```
Tab / Shift-Tab or 1-7   switch screen
Up/Down, PgUp/PgDn       move the selection
Enter                    run / refresh
r                        refresh data
/                        jump to the symbol input
q                        quit
```

Fetches run in worker threads and each screen renders whatever is available, so
a slow or unreachable API dims a panel instead of freezing the UI.

## The HTTP API

`python -m marketbot.api` serves the dashboard at `/` plus 12 API routes:
`/api/health`, `/api/live-status`, `/api/strategies`, `/api/indicators`,
`/api/universe`, `/api/market/{symbol}`, `/api/indicators/{symbol}`,
`/api/backtest`, `/api/compare`, `/api/optimize`, `/api/firm`, `/api/advise`.

FastAPI is imported lazily and is **not** required by anything else. A missing
FastAPI produces a diagnosis with the interpreter path and the three commands
that still work, instead of a bare ImportError.

## Configuration

Every setting is overridable by a `MARKETBOT_*` environment variable. A `.env`
file in the project root is read even when the bot is launched from elsewhere,
and an exported variable always wins over the file.

| Variable | Default | Meaning |
| --- | --- | --- |
| `MARKETBOT_LIVE_TRADING` | `false` | Must be explicitly on for live trading |
| `MARKETBOT_COINGECKO_API_KEY` | — | Demo API key; sent as `x-cg-demo-api-key` |
| `MARKETBOT_EXCHANGE` | — | Exchange id, e.g. `binance` |
| `MARKETBOT_<EXCHANGE>_API_KEY` / `_SECRET` / `_SANDBOX` | — | Credentials, e.g. `MARKETBOT_BINANCE_API_KEY`; `MARKETBOT_API_KEY` / `_SECRET` / `_SANDBOX` are the fallbacks |
| `MARKETBOT_STARTING_CASH` | `10000` | Paper/live account size |
| `MARKETBOT_FEE_RATE` | `0.001` | Per side |
| `MARKETBOT_SLIPPAGE_RATE` | `0.0005` | Per side, adverse |
| `MARKETBOT_ALLOW_SHORT` | `true` | Permit short positions |
| `MARKETBOT_RISK_PER_TRADE` | `0.01` | Fraction of equity risked per trade |
| `MARKETBOT_MAX_POSITION_PCT` | `0.20` | Never more than this in one name |
| `MARKETBOT_MAX_OPEN_POSITIONS` | `5` | Concurrent position cap |
| `MARKETBOT_MAX_DRAWDOWN_PCT` | `0.20` | Halt trading below this drawdown |
| `MARKETBOT_MAX_DAILY_LOSS_PCT` | `0.03` | Halt for the day below this loss |
| `MARKETBOT_KELLY_FRACTION` | `0.25` | Quarter-Kelly, never full Kelly |
| `MARKETBOT_MAX_SYMBOL_WEIGHT` | `0.35` | Cap on one symbol's portfolio contribution |
| `MARKETBOT_REQUEST_MIN_INTERVAL` | `2.0` | Seconds between API calls |
| `MARKETBOT_CACHE_TTL` | `1800` | Seconds a cached candle window stays fresh |
| `MARKETBOT_HTTP_TIMEOUT` | `25` | Per-request timeout |
| `MARKETBOT_DATA_DIR` / `_CACHE_DB` / `_STATE_DB` | `data/` | Storage locations |

Copy `.env.example` to `.env` to set these persistently; `.env` and `data/` are
both git-ignored. The key is never logged, never written to results, and never
sent anywhere except the exchange it belongs to — `Config.__repr__` masks every
field whose name contains `key` or `secret`, and `masked_summary()` is the only
form safe to log or return from the API.

## The AI layer

Two ways to plug a model in.

`--advisor hermes` drives the Hermes agent CLI with a structured prompt and
parses a structured reply, so the model chooses a strategy and parameters while
the deterministic layer keeps control of sizing and risk.

`firm` runs the multi-agent pipeline modelled on Tauric Research's TradingAgents:
five analysts (technical, momentum, volatility, sentiment, fundamental) produce
views, a bull/bear debate reconciles them, the trader decides, and the risk
manager holds a veto the portfolio manager cannot override. The sentiment role
is explicit that it uses price/volume as a proxy when no news feed is configured.

The model never places an order. It returns an `Advice` object; the caller
decides whether to act, and risk limits sit outside its reach.

## Verification

```bash
./verify.sh                                  # all four gates, exits non-zero on failure
```

| Gate | Command | What it proves |
| --- | --- | --- |
| Unit tests | `python -m unittest discover -s tests -v` | 153 tests |
| Indicator integrity | `python scripts/verify_indicators.py` | Hand-computed values, RSI bounds, band ordering, no look-ahead — on live data |
| Error hunt | `python scripts/debug_harness.py` | 58 checks across every backend and live-broker path; 1 skips without `ccxt` |
| End-to-end | `backtest` / `compare` / `firm` | The three headline commands actually run |

`scripts/audit_exit_paths.py` is a separate audit, not a gate: it classifies
every strategy by the signal directions it can emit.

The counts in the table above are asserted against the registries by
`tests/test_readme.py`, so adding an indicator or strategy without updating
this file fails the suite instead of silently making the README wrong.

Coverage: indicators (alignment, no-look-ahead, hand-computed values), risk
sizing and kill switches, every strategy running end-to-end, engine mechanics
(fees, next-bar fills, drawdown halts), the data layer and cache, the AI layer
and the risk veto, the art/report renderers, and the TUI driven through a
pseudo-terminal.

Network tests skip when the API is unreachable, so the suite runs offline: on a
machine with no outbound DNS the network-gated tests report as skipped and the
run still passes.
