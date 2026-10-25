# Options-Trading

Volatility-selling backtest on sector ETF options (HAR-RV forecast vs implied vol). Python 3.12 via uv (`uv sync`, `uv run ...`).

| Path | Open when... |
|---|---|
| `notes/prelimary-notes.md` | checking data-source research, known data biases, or open decisions |
| `notes/vol-selling-backtest/plan.md` | implementing any phase; the four-phase plan and its tests |
| `notes/vol-selling-backtest/{understanding,existing-structure,similar-patterns}.md` | needing the goal, data facts, or layout templates behind the plan |
| `pyproject.toml`, `uv.lock` | adding or changing dependencies (`uv add <pkg>`) |
| `vrp/config.py` | changing tickers, dates, `HOLDOUT_START`, snapshot time, quote filters or data paths |
| `vrp/data/schema.py` | changing the canonical chain table (contract for phases 2-4; update `tests/test_schema.py`) |
| `vrp/data/fetch_options.py`, `calendar.py` | changing ThetaData downloads, caching/retries/per-call deadline, trading days or early-close snapshot time |
| `vrp/data/fetch_underlying.py`, `fetch_rates.py` | changing yfinance OHLC/splits or the FRED T-bill rate |
| `vrp/data/quality.py` | changing quote flags, coverage check or the quality summary |
| `vrp/data/build.py` | running phase 1: `uv run python -m vrp.data.build [--tickers ..] [--start ..] [--end ..]` |
| `vrp/vol/realized.py`, `har.py` | changing realized-vol estimators, the forward target, or the HAR spec/fit |
| `vrp/vol/walkforward.py` | changing monthly refits, the 21-row gap, the t-1 lag or the forecast-error band |
| `vrp/vol/implied.py`, `surface.py` | changing BS/IV inversion, implied forward, 15:45 spot, 30-day ATM IV or the IV grid |
| `vrp/vol/evaluate.py`, `vrp/signal.py` | changing forecast scoring or the signal variants (band_z k=1 is the primary) |
| `vrp/vol/build.py` | running phase 2: `uv run python -m vrp.vol.build [--tickers ..]` (pre-holdout only) |
| `vrp/backtest/selection.py`, `costs.py`, `margin.py` | changing which straddle is sold, fill modes/commissions/hedge cost, or the CBOE margin rule |
| `vrp/backtest/position.py`, `cash.py` | changing a straddle's life (marks, hedge, settlement, assignment) or T-bill interest on cash |
| `vrp/backtest/engine.py`, `strategies.py` | changing the daily ladder loop, the look-ahead/holdout guard, or filtered/always/random strategies |
| `vrp/backtest/build.py` | running phase 3: `uv run python -m vrp.backtest.build [--strategies ..] [--fill ..] [--zero-costs] ...` (pre-holdout only) |
| `vrp/analysis/metrics.py`, `inference.py` | changing Sharpe/drawdown/CVaR/turnover metrics, the block bootstrap, deflated Sharpe or the once-only holdout evaluation |
| `vrp/analysis/robustness.py`, `figures.py` | changing the variant grid, registry/freeze guard, crisis windows or the figures |
| `vrp/run_all.py` | running phase 4: `uv run python -m vrp.run_all [--from-stage analysis] [--freeze] [--run-holdout]` |
| `README.md` | updating the write-up; results stay marked pending until the real runs are done |
| `tests/synthetic.py` | needing seeded GBM paths or a Black-Scholes chain in tests |
| `tests/`, `pytest.ini` | adding tests; `-m live` runs ThetaData tests (skipped by default and in CI) |
| `.github/workflows/tests.yml` | changing CI (uv sync + pytest, no live tests) |
| `.env` | never commit; holds `THETADATA_API_KEY` (read by `thetadata.ThetaClient`) |
| `.gitignore` | adding generated files; `data/` stays ignored (vendor data is not redistributable) |

Notes:
- Notes root for /write-plan and /review-plan: `notes/` in this repo.
- `thetadata` imports `dotenv` without declaring it, so `python-dotenv` is an explicit dependency.
- ThetaData EOD bid/ask is the 17:15 ET NBBO (often wide or stale); use intraday quotes for fills.
