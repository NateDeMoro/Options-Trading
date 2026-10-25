---
slug: vol-selling-backtest
kind: feature
status: reviewed
last_updated: 2026-10-24
---

# Plan: Volatility-selling backtest on sector ETF options

## Change spec

### 0. Target branch

Repo `options-trading` (remote `NateDeMoro/Options-Trading`, private), worktree `/Users/natedemoro/Code/Options-Trading`, base `main`. Four sequential PRs, each cut from `main` after the previous one merges:
- Phase 1: branch `feat/phase-1-data`.
- Phase 2: branch `feat/phase-2-vol-model`.
- Phase 3: branch `feat/phase-3-backtest`.
- Phase 4: branch `feat/phase-4-analysis`.
The coordinator runs implement and gate once per phase; the next phase starts only after the user merges the previous PR.

Before phase 1: `main` currently has an uncommitted `CLAUDE.md` edit and the untracked `notes/vol-selling-backtest/` folder. Both go into the phase 1 PR as its first commit (they are the plan and index the PR implements), so nothing is left dangling on `main`.

### 1. Abstract

Build a reproducible research pipeline that tests whether selling delta-hedged at-the-money straddles on XLE, XLF, XLK and SPY works better when filtered by a volatility forecast. Phase 1 downloads and cleans option and price data. Phase 2 computes implied volatility, forecasts realized volatility with HAR-RV using walk-forward fitting, scores the forecasts, and turns the gap between the two into a trading signal. Phase 3 simulates a daily ladder of short straddles with hedging, costs and margin, for the filtered strategy and two baselines. Phase 4 measures performance, tests robustness and statistical significance with a locked holdout, and produces the README and figures. The result is reported honestly whether positive or negative.

### 2. Scope

All four phases, one PR each. Universe XLE, XLF, XLK, SPY. Option history 2016-01-01 to the latest available date; underlying price history from 1998-12 (for HAR training). Daily decisions at the 15:45 ET option snapshot (15 minutes before the close on early-close days), with hedging at the same snapshot.

Holdout: every date on or after `HOLDOUT_START` (default 2024-07-01, see section 11) is locked. Phases 2 and 3 build and report only on dates before it; only the phase 4 holdout step reads later dates, once, after choices are frozen.

### 3. Files touched

New package `vrp/` (variance risk premium) at the repo root, plus tests and CI.

Phase 1 (data):
- `vrp/__init__.py` — package marker.
- `vrp/config.py` — tickers, date range, `HOLDOUT_START`, snapshot time (15:45, minute boundary), early-close snapshot offset (15 minutes before the scheduled close), maximum days to expiry kept (60), moneyness window kept (forward ±15%), relative-spread cap, stale-quote day threshold, data paths under `data/`.
- `vrp/data/schema.py` — the canonical chain table (date, ticker, expiration, strike, right, bid, ask, mid, bid_size, ask_size, volume, quote_time, dte) and `normalize_thetadata` converting raw vendor frames into it. The volume column on day t is the previous trading day's end-of-day volume (named accordingly), because day t's end-of-day report is generated at 17:15, after the 15:45 decision.
- `vrp/data/fetch_options.py` — ThetaData downloads via `ThetaClient.option_at_time_quote` with `expiration="*"`, `max_dte=60`, `time_of_day` at 15:45 (or the early-close time) and a one-day date range per call (the client documents that `expiration="*"` requests go day by day and that sub-minute times can hang); plus `ThetaClient.option_history_eod` per day for volume only. Disk cache per ticker per day; skip if cached; retry with backoff; resumable, with a concurrency setting so the full download fits in the subscription month; moneyness filter applied locally (the vendor `strike_range` filter is unreliable on old data).
- `vrp/data/calendar.py` — trading days and early closes from `ThetaClient.calendar_year` (holiday data starts 2012, which covers the option period), cached; used for the snapshot time and the coverage check.
- `vrp/data/fetch_underlying.py` — daily OHLC, dividend and split history from yfinance, cached per ticker. yfinance OHLC is split-adjusted retroactively, so the module restores the as-traded price level for settlement using the split series (no-op if no split falls in the option period). Stooq is the documented fallback.
- `vrp/data/fetch_rates.py` — FRED 3-month T-bill (DTB3) CSV, cached; missing values (FRED's "." entries) forward-filled; converted from the discount-basis quote to a continuously compounded rate.
- `vrp/data/quality.py` — per-quote flags: zero or crossed bid/ask, relative spread above the cap, stale quote (unchanged bid/ask and zero prior-day volume over consecutive days, using only data available at the snapshot), parity outlier (the implied forward from each strike's call-put pair, using the discount factor from rates, disagrees with that expiry's median implied forward by more than the pair's bid/ask width; this needs no underlying price), and non-standard contracts (roots or deliverables adjusted by a corporate action, for example XLF options around the September 2016 XLRE distribution, if the vendor exposes them); plus a per-day coverage check against the trading calendar. Produces flags on the chain and a summary table.
- `vrp/data/build.py` — command-line entry point (`uv run python -m vrp.data.build`, with optional ticker and date-range arguments) that fetches, normalizes, runs quality checks, and writes `data/processed/chains/<ticker>.parquet` and `data/processed/quality_report.csv`.
- `tests/conftest.py`, `tests/fixtures/` — small hand-built raw ThetaData frames and an underlying series.
- `tests/test_schema.py`, `tests/test_quality.py`, `tests/test_fetch_cache.py`, `tests/test_fetch_rates.py`, `tests/test_calendar.py`, `tests/test_data_build_integration.py`.
- `pytest.ini` — `testpaths = tests`, a `live` marker for tests that hit ThetaData (skipped by default and in CI).
- `.github/workflows/tests.yml` — uv sync and pytest on push and pull request, no live tests.
- `.gitignore` — add `.artifacts/` (review pages written into the repo must not be committed to a repo that goes public).
- `pyproject.toml`, `uv.lock` — add pandas, numpy, pyarrow, yfinance; dev group pytest.
- `CLAUDE.md` — add rows for the new modules.

Phase 2 (vol model and signal):
- `vrp/vol/realized.py` — close-to-close, Parkinson, Garman-Klass (with overnight term) and Yang-Zhang daily variance estimators; annualization; forward realized-vol target over h trading days. The HAR target and the vol compared against IV is close-to-close realized vol, because that is what a daily-hedged straddle earns against; range estimators are inputs and robustness variants only, since they sit at a different level from close-to-close and would bias the IV-minus-forecast gap.
- `vrp/vol/implied.py` — Black-Scholes price and vega with continuous rate and implied forward; implied volatility by bracketed root finding; implied forward from put-call parity at the strikes nearest the money (removes the need to estimate dividends for pricing); the 15:45 spot for hedging, taken as the discounted implied forward of the nearest expiry with no ex-dividend date before it (falling back to the discounted forward plus the present value of the known dividend); ATM IV per expiry from out-of-the-money options; 30-calendar-day constant-maturity ATM IV by interpolating total variance in time.
- `vrp/vol/surface.py` — per-date IV grid by moneyness and expiry for the surface figure (raw interpolation; SVI deferred).
- `vrp/vol/har.py` — HAR-RV on log realized vol with daily, weekly (5) and monthly (22) lag terms; target is log close-to-close realized vol over the next 21 trading days; zero-variance days floored before taking logs; OLS fit; back-transform with the log-normal bias correction.
- `vrp/vol/walkforward.py` — expanding-window refits once per month; drops the last 21 training rows whose targets are not yet complete at refit time (the gap); minimum three years of training. The forecast used for a decision on day t is built from OHLC through day t-1 only, because the day-t close (16:00) comes after the 15:45 decision. Emits one out-of-sample forecast per ticker per day, plus a forecast-error band: the standard deviation of the trailing 252 out-of-sample errors (in annualized vol points) whose outcome windows closed before the forecast date, required to have at least 126 such errors or the band is missing.
- `vrp/vol/evaluate.py` — RMSE and MAE on volatility, QLIKE on variance, Mincer-Zarnowitz regression with Newey-West standard errors (lag 21); baselines: trailing 21-day realized vol and 30-day IV, compared on their common sample, pre-holdout only.
- `vrp/signal.py` — signal variants computed per ticker per day: spread (IV minus forecast), ratio (IV over forecast), band z-score (spread divided by the forecast-error band from walkforward), and premium-adjusted z-score (spread minus its trailing 252-day median, divided by the band). Each returns a sell flag for a given threshold; a missing input (forecast, band, or trailing window not yet filled) gives no trade.
- `vrp/vol/build.py` — entry point writing `data/processed/forecasts.parquet`, `data/processed/iv30.parquet`, and `data/results/forecast_eval.csv` (pre-holdout dates only).
- Tests: `tests/test_realized.py`, `tests/test_implied.py`, `tests/test_har.py`, `tests/test_walkforward.py`, `tests/test_evaluate.py`, `tests/test_signal.py`, `tests/test_vol_integration.py`.
- Add scipy and statsmodels.

Phase 3 (backtest engine):
- `vrp/backtest/selection.py` — each day pick the expiration closest to 30 calendar days within 21 to 45, and the strike nearest the implied forward; both legs must pass quality flags or the day is skipped and logged.
- `vrp/backtest/costs.py` — fill model (sell at bid and buy at ask, or midpoint, or a fraction of the half-spread), option commission per contract, hedge cost in basis points of traded notional.
- `vrp/backtest/margin.py` — CBOE-style naked short straddle requirement (the larger side's naked requirement plus the other side's premium), recomputed daily.
- `vrp/backtest/position.py` — one straddle: entry fills, daily mark at the 15:45 mid, per-leg delta from Black-Scholes using that leg's IV, hedge share count traded at the 15:45 spot from `vrp/vol/implied.py` (the same price for the hedge trade and the hedge mark, so options and hedge are valued at the same instant), P&L split into option, hedge and cost components; settlement at intrinsic value against the expiry-day as-traded close (an approximation of physical settlement, documented); early-assignment rule: a short in-the-money call whose remaining time value is below the next dividend is assumed assigned on the day before the ex-dividend date. Contracts may be fractional (research sizing, documented).
- `vrp/backtest/engine.py` — day loop over the ladder: mark all open positions, settle expiries, open today's position if the strategy says sell, re-hedge each open position's delta at the snapshot, record portfolio P&L, margin in use, and turnover. Data access goes through a dated view that, on day t, exposes the day-t option snapshot and 15:45 spot but underlying OHLC, forecasts inputs and end-of-day volume only through t-1, and refuses any date on or after `HOLDOUT_START` unless explicitly opened by the phase 4 holdout step.
- `vrp/backtest/strategies.py` — filtered (signal plus threshold), always-sell, and random-sell (same per-ticker entry rate as the filtered strategy, many seeded draws).
- `vrp/backtest/build.py` — entry point writing `data/results/daily_pnl.parquet` and `data/results/positions.parquet` per strategy and parameter set, per ticker and for the combined portfolio.
- Tests: `tests/test_selection.py`, `tests/test_costs.py`, `tests/test_margin.py`, `tests/test_position.py`, `tests/test_engine.py`, `tests/test_strategies.py`, `tests/test_backtest_integration.py`, plus shared synthetic fixtures in `tests/synthetic.py`.

Phase 4 (analysis and deliverables):
- `vrp/analysis/metrics.py` — return on capital (fixed capital base), annualized return and volatility, Sharpe, max drawdown and its duration, worst day, week and month, 5% CVaR, skew, turnover, share of days with an open position, peak margin as a share of capital (flagged above 100%).
- `vrp/analysis/inference.py` — stationary block bootstrap of the Sharpe difference (filtered minus always-sell) with an automatically chosen mean block length, deflated Sharpe ratio given the number and dispersion of variants in the registry, and the holdout evaluation run once on frozen choices.
- `vrp/analysis/robustness.py` — grids over signal variant, threshold, fill model, cost level, hedge frequency (daily vs weekly) and ticker, pre-holdout only; crisis-window tables (2018-02, 2020-03, 2022 pre-holdout; 2024-08 and 2025-04 reported only after the holdout run); a registry recording every variant run and a freeze record.
- `vrp/analysis/figures.py` — vol surface (one calm and one stressed date), forecast vs realized vol per ticker, equity curves of filtered vs always-sell vs random band, drawdowns, threshold sensitivity heatmap.
- `vrp/run_all.py` — runs phases 1 to 4 end to end from cache.
- `README.md` — hypothesis, data and its limitations, method, results, robustness, limitations, how to reproduce (with the note that data must be downloaded with the reader's own ThetaData key).
- `figures/` — committed PNGs (derived, not vendor data).
- Tests: `tests/test_metrics.py`, `tests/test_inference.py`, `tests/test_robustness.py`, `tests/test_analysis_integration.py`.
- Add matplotlib.

### 4. Approach

Mimic the sibling project's layout (`prediction-market-ev-engine`: one package, vendor adapters separate from pure logic, flat `tests/test_<topic>.py`, integration tests named `*_integration.py`). Vendor and network calls live only in the fetch modules and `vrp/data/calendar.py`; everything downstream reads normalized parquet files, so all tests except `live` ones run offline. There is no code precedent for the engine; the design risk is managed with a synthetic end-to-end test whose answer is known in advance (option P&L under constant IV and known true vol).

### 5. Changes by structure

a. Migrations: none (no database). On-disk layout under ignored `data/`: `raw/options/<ticker>/<yyyy>/<date>.parquet`, `raw/underlying/<ticker>.parquet`, `raw/rates.parquet`, `raw/calendar/`, `processed/`, `results/`.

b. Data and business logic: everything in section 3. Key rules: 15:45 snapshot for option quotes (15 minutes before the close on early-close days); the spot derived from the implied forward is the 15:45 underlying for hedging and marking; HAR on log close-to-close vol with a 21-day horizon and a 21-row gap; monthly refits; error band from realized out-of-sample errors only; a decision at 15:45 on day t uses that snapshot plus data dated through t-1 (no day-t close, no day-t end-of-day volume); settlement against the official as-traded close; nothing on or after `HOLDOUT_START` is read before the phase 4 holdout step.

c. Endpoints: none. Entry points are `python -m vrp.data.build`, `vrp.vol.build`, `vrp.backtest.build`, `vrp.run_all`.

d. Views: none.

e. Components: none.

f. Utils: `vrp/config.py` (single source of parameters); `tests/synthetic.py` (seeded GBM paths plus Black-Scholes chain generator shared by phase 2 to 4 tests).

### 6. Core commitment

The primary hypothesis, fixed before any results: on the daily ladder, for the equal-capital combined portfolio of XLE, XLF and XLK (SPY reported separately as the liquid reference), the band z-score filter at k = 1 (as defined in `vrp/signal.py` and `vrp/vol/walkforward.py` above) has a higher Sharpe ratio than always-sell after bid/ask fills and costs, from the first date with a defined signal to `HOLDOUT_START`, and the difference survives the block bootstrap and the deflated Sharpe correction; it is then checked once on the holdout. It lands in `vrp/signal.py` (signal), `vrp/backtest/engine.py` (simulation) and `vrp/analysis/inference.py` (test).

### 7. Behaviour preserved

Greenfield. Across phases: the canonical chain schema from phase 1 is the contract for phases 2 to 4; changing it requires updating `tests/test_schema.py`.

### 8. Out of scope

- SVI surface fitting — deferred because the raw IV grid serves the figure and the strategy only uses ATM IV.
- Intraday hedging and intraday realized vol — deferred because the data is end-of-day plus one snapshot.
- American-option pricing (binomial trees) — deferred; Black-Scholes with the implied forward is an approximation, documented as a limitation, with the early-assignment rule covering the main dividend risk on calls (early exercise of deep in-the-money puts at high rates is not modelled, documented).
- Single stocks and other sectors — deferred by scope.
- Live trading or paper trading — out of scope.

### 9. Conflict and sequencing

No open PRs. Phases are strictly sequential: each depends on the previous phase's outputs and schema. No other contributors.

### 10. Resume checklist

1. `cd /Users/natedemoro/Code/Options-Trading`, `git checkout main && git pull`, then create the phase branch (`feat/phase-N-...`) from `main`. Phase 1 only: commit the pending `CLAUDE.md` edit and `notes/vol-selling-backtest/` first.
2. `uv sync`. No services to start; ThetaData needs only the `.env` key (live tests and downloads only).
3. TDD starts with the phase's first unit test in the Testing order (phase 1: `tests/test_schema.py`).
4. Run tests with `uv run pytest tests/<file>`; live tests with `uv run pytest -m live tests/<file>`.
5. Implementer commits its own work with `--no-verify`. Never stage `.env`, `data/` or `.artifacts/`.
6. Phase 1 only: after merge, run the full download (`uv run python -m vrp.data.build`) before phase 2 starts, since phase 2's manual steps need real data.
7. Update `CLAUDE.md` rows for every new module in the same PR.

### 11. Decisions for the user (non-blocking, with recommendations)

- Holdout: recommend `HOLDOUT_START` = 2024-07-01, locked until all choices are frozen (covers August 2024 and April 2025). Taken as the default; phases 2 and 3 truncate at it.
- Primary portfolio for the pre-registered test: recommend the equal-capital combined XLE, XLF, XLK portfolio, with SPY and each ticker reported as secondary results. Taken as the default in section 6; alternatives are including SPY in the pool or testing each ticker separately (four tests, which raises the multiple-testing bar).
- Band definition for the pre-registered signal: standard deviation of the trailing 252 out-of-sample errors in vol points, minimum 126. Taken as the default so the hypothesis is fully specified before results.
- Fill model: recommend bid/ask as the main case, midpoint as the optimistic bound, half-spread as a middle case.
- Position sizing: recommend a fixed notional per new straddle (each ticker's capital divided by 21 per entry, fractional contracts allowed) so the ladder is roughly fully deployed; capital base fixed at the start.
- Hedge frequency: daily as main, weekly as a robustness check.
- Underlying source: recommend yfinance OHLC plus its dividend and split series; Stooq as a fallback if yfinance is unreliable.
- Random baseline: 1,000 seeded draws matched to the filter's per-ticker entry rate.
- Prior-day volume gaps (settled during phase 1 gate): if the prior-day EOD report is empty, the day is recorded as a retryable failure and not cached; contracts missing from a non-empty report get NaN `prev_day_volume` (not 0), and the stale flag treats NaN as not stale. The prior-day EOD request widens `max_dte` by the calendar gap between the two dates; the local 0-60 DTE filter remains the guard.
- Holdout in phase 1 (settled during phase 1 gate): downloads still run through yesterday and the chain parquet keeps every day, but `quality_report.csv` and `coverage_missing.csv` exclude dates on or after `HOLDOUT_START` unless `--include-holdout` is passed.
- Parity-outlier tolerance (settled during phase 1 on real XLE data, where the plan's bare pair-width rule flagged about 34% of quotes): flag a strike only when its implied-forward deviation from the expiry median exceeds max(3 x the pair's bid/ask width, 1% of the forward). Both numbers are parameters in `vrp/config.py` (`PARITY_WIDTH_MULT`, `PARITY_FORWARD_FLOOR`).
- Premium-adjusted signal gaps (settled during phase 2 gate): `premium_z` computes its trailing spread median on the trading calendar (each ticker's series reindexed to `TradingCalendar` days, so a missing day is an empty slot rather than a skipped row) and needs at least `PREMIUM_MIN_FRAC` (0.8) of the window filled, else NaN. One gap no longer blanks the next 252 rows; sparse history still gives NaN.
- Missing rates (settled during phase 2 gate): phase 2 raises a clear error when the rates file is missing or a needed rate is NaN (including dates before the first observation) instead of falling back to r = 0.
- Dividend schedule past the holdout (settled during phase 2 gate): the 15:45 spot back-out uses the full dividend series, so a late-June chain day still adds back an ex-dividend that falls after `HOLDOUT_START` but before its expiry. Prices, forecasts, chains and evaluation stay cut at the holdout; only the dividend schedule extends past it. Rationale: SPDR distribution calendars are published in advance and dividend dates reveal nothing about returns or vol; truncating would bias spot low by about 0.3-1% on the last ~60 days before the holdout. Documented as a limitation (this is the hindsight-only dividend path, alongside the spot fallback).
- Cash-account accounting (decided at phase 3 start): the engine keeps a cash balance that starts at the capital base and earns the continuous T-bill rate from `data/raw/rates.parquet` (`rate`, previous day's rate over the calendar-day gap) on positive balances and pays it on negative ones. The excess baseline is a benchmark account holding the capital base in T-bills (compounded daily, so an idle account has zero excess). The balance includes option premium received and paid, hedge share purchases and sales, hedge dividends, costs and settlement flows; margin is reported but does not move cash (collateral is assumed held in T-bills, so it earns the same rate). Results report total return and excess return (total minus the T-bill return on the fixed capital base); Sharpe and strategy comparisons use excess return. Tests: `tests/test_cash.py` (daily accrual, positive and negative cash) plus an integration assertion that with zero rates total equals the sum of option, hedge and cost components and excess equals total.
- Phase 3 modelling choices (documented approximations): hedge shares earn or pay the ex-dividend cash; an unmarkable leg (flagged or missing quote) is marked with Black-Scholes at its last IV; on expiry day the options settle and the hedge unwinds at the as-traded close (no 15:45 trade that day); an assigned call is treated as bought back at intrinsic at that day's 15:45 spot with no spread; fixed-notional sizing is contracts = capital / 21 / (100 x spot) per entry; `vrp/backtest/cash.py` is a new module not in the file list above.

## Manual steps (human)

No running app; these are command-line checks run in the repo after each phase merges. All checks in phases 1 to 3 look only at dates before `HOLDOUT_START`.

Phase 1:
1. Run the build for one ticker and a short range (ticker and date arguments). Pass: raw cache files appear under `data/raw/options/XLE/`, and a second run makes no network calls (it finishes almost instantly).
2. Open `data/processed/quality_report.csv`. Pass: per ticker per year, the share of flagged quotes is shown; SPY has the lowest spreads; 2020-03 shows wider spreads than 2019.
3. Run the full download. Pass: every trading day from 2016-01-04 has a file for each ticker, or the coverage report lists the missing days; an early-close day (for example 2019-11-29) has quotes stamped before its close.
Failure looks like: missing days not reported, files rewritten on rerun, bid/ask taken from the 17:15 end-of-day report, or early-close days carrying post-close stale quotes.

Phase 2:
1. Run the vol build. Pass: `data/results/forecast_eval.csv` lists RMSE, MAE, QLIKE and Mincer-Zarnowitz intercept and slope for HAR, trailing RV and IV per ticker, with no date on or after `HOLDOUT_START`.
2. Plot 30-day IV against realized vol for SPY up to `HOLDOUT_START` (quick notebook or script). Pass: IV sits above realized vol most of the time, and spikes in 2018-02 and 2020-03.
Failure looks like: forecasts that exist before three years of training, or HAR beating IV by an implausibly large margin (a sign of look-ahead).

Phase 3:
1. Run the backtest for always-sell on SPY with midpoint fills and zero costs. Pass: positive average P&L with large losses in 2020-03, and the output ends before `HOLDOUT_START`.
2. Rerun with bid/ask fills. Pass: P&L drops noticeably; the drop is reported as cost drag.
Failure looks like: no losses in 2020-03, hedge P&L that is near zero every day, or any row on or after `HOLDOUT_START`.

Phase 4:
1. Run `uv run python -m vrp.run_all`. Pass: tables and figures regenerate, and the README numbers match them.
2. Read the README limitations section. Pass: it names the 15:45 snapshot and hedging, the European approximation and physical-settlement approximation, data licensing, and the number of variants tried.

## Testing

Integration (one per phase):
- `tests/test_data_build_integration.py` — fixture raw frames through normalize, quality and write produce the canonical parquet with expected flags; red until the build exists. A `live` variant pulls one XLE day from ThetaData via `option_at_time_quote`.
- `tests/test_vol_integration.py` — on a synthetic GBM path with known vol, walk-forward HAR forecasts exist only after the minimum training span and the gap, and the forecast for day t is unchanged when day t's close is altered; implied vol recovered from a synthetic Black-Scholes chain equals the input IV.
- `tests/test_backtest_integration.py` — the end-to-end known-answer test over a fixed set of seeded paths: true vol 15% and a chain priced at IV 20%, zero costs, zero rates and dividends, daily ladder, always-sell: mean P&L per straddle is positive and within a stated tolerance of the theoretical gamma-weighted variance premium; with IV equal to true vol, the mean is within two standard errors of zero; with bid/ask costs, P&L is lower by the summed half-spreads and commissions.
- `tests/test_analysis_integration.py` — run_all on synthetic outputs regenerates every table and figure file.
Manual steps for Claude: run each integration test file; after phase 1 merges, run the live test file with the `live` marker.

Unit, phase 1:
- `tests/test_schema.py`: normalize maps vendor columns and computes mid and dte; rejects missing required columns; right values normalized to C and P; the volume on day t is the prior day's end-of-day volume.
- `tests/test_calendar.py`: early-close day gets a snapshot 15 minutes before its close; a holiday is not a trading day.
- `tests/test_quality.py`: zero bid flagged; crossed quote flagged; wide spread flagged above the cap and not below; stale quote flagged only after the consecutive-day threshold and never using same-day volume; parity outlier flagged only when a strike's implied forward is outside its bid/ask width of the expiry median; coverage check lists a missing trading day; empty chain returns an empty flagged frame.
- `tests/test_fetch_cache.py`: cached day is not refetched (client mock called zero times); missing day fetched once and written; the options call uses a minute-boundary time and a one-day range; moneyness filter keeps only strikes inside the window; retry gives up after the configured attempts and records the failure; underlying cache is reused; a split in the split series restores the as-traded close.
- `tests/test_fetch_rates.py`: discount-basis quote converts to the expected continuous rate; FRED missing values are forward-filled.

Unit, phase 2:
- `tests/test_realized.py`: each estimator matches a hand-computed value on a three-day OHLC sample; constant prices give zero variance; forward target uses exactly the next h days (no look-ahead).
- `tests/test_implied.py`: Black-Scholes matches a known textbook value; IV inversion round-trips across moneyness and maturities; price below intrinsic returns no IV; implied forward from parity recovers the input forward; 15:45 spot recovered from the implied forward with and without a dividend before expiry; 30-day interpolation between two expiries matches total-variance interpolation; surface grid on a flat-IV synthetic chain is flat.
- `tests/test_har.py`: fit recovers known coefficients on simulated HAR data; lag features use only past values; a zero-variance day does not produce an infinite log; bias correction applied on back-transform.
- `tests/test_walkforward.py`: no training row's target window extends past the refit date (gap rule); refits happen monthly; the forecast for day t uses OHLC only through t-1; error band uses only errors whose outcome dates are before the forecast date and is missing below the minimum count.
- `tests/test_evaluate.py`: RMSE, MAE, QLIKE match hand values; perfect forecast gives MZ intercept 0 and slope 1; QLIKE penalizes under-forecasts more than over-forecasts; evaluation excludes dates on or after `HOLDOUT_START`.
- `tests/test_signal.py`: each variant's sign and scale on a hand-built example; threshold gives a flag only when strictly above; missing forecast, band or trailing window gives no trade.

Unit, phase 3:
- `tests/test_selection.py`: picks the expiry closest to 30 days within the window; skips the day when no expiry qualifies or a leg fails quality.
- `tests/test_costs.py`: each fill mode gives the expected price; commissions scale with contracts; hedge cost scales with traded notional.
- `tests/test_margin.py`: matches a hand-computed CBOE example for each side being larger.
- `tests/test_position.py`: expiry settlement at intrinsic; hedge shares equal the negative position delta; hedge trades and marks use the 15:45 spot, not the close; P&L components sum to the total; early-assignment rule triggers only when time value is below the dividend.
- `tests/test_engine.py`: the dated view raises on a future date, raises on day t's underlying close or end-of-day volume, and raises on any date on or after `HOLDOUT_START` unless opened for the holdout; ladder holds the expected number of overlapping positions; skipped days are logged; with zero vol, zero rates and the strike at spot, P&L equals premium minus costs.
- `tests/test_strategies.py`: always-sell enters every eligible day; random-sell matches the target per-ticker entry rate and is reproducible by seed.

Unit, phase 4:
- `tests/test_metrics.py`: drawdown, Sharpe, CVaR and turnover match hand values; a flat series gives zero drawdown; peak margin above capital is flagged.
- `tests/test_inference.py`: bootstrap of identical series centres on zero difference; deflated Sharpe decreases as the variant count rises.
- `tests/test_robustness.py`: every run is written to the variant registry; crisis windows slice the correct dates and holdout windows are withheld before the holdout run; the holdout evaluation refuses to run if the registry shows changes after freezing.

Coverage gap: no test exercises real ThetaData quirks beyond one live day per phase; real-data checks rely on the quality report and manual steps.
