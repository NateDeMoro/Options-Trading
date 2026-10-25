# Volatility selling on sector ETF options

Does a volatility forecast make selling at-the-money straddles worth doing? This repo tests that
on XLE, XLF, XLK and SPY options with a daily ladder of delta-hedged short straddles, filtered by
the gap between implied volatility and a walk-forward HAR-RV forecast, against always-selling and
a random-entry baseline. The result is reported whether it is positive or negative.

## Status

Code, tests and the analysis pipeline are complete. The real-data runs (pre-holdout results and the
one-time holdout check) have not been run yet, so the results section below is empty on purpose.
No number in this README comes from a backtest.

## Hypothesis (fixed before any results)

On the equal-capital portfolio of XLE, XLF and XLK, selling a straddle only when the band z-score
is above 1 has a higher Sharpe ratio than always selling, after bid/ask fills and costs, from the
first date with a defined signal to 2024-07-01. The difference must survive a stationary block
bootstrap and the deflated Sharpe correction, and is then checked once on the holdout (dates from
2024-07-01). SPY and each single ticker are secondary results.

- Band z-score: (30-day ATM implied vol minus HAR forecast) divided by the standard deviation of the
  trailing 252 out-of-sample forecast errors (at least 126 required). Defined in `vrp/signal.py`.
- Sharpe and all comparisons use daily excess return over a T-bill account holding the same capital.

## Data

| Source | Used for |
|---|---|
| ThetaData (`option_at_time_quote`, `option_history_eod`) | option quotes at the 15:45 ET snapshot (15 minutes before the close on early-close days), prior-day volume |
| yfinance | daily OHLC, dividends, splits (as-traded prices restored for settlement) |
| FRED DTB3 | 3-month T-bill rate, converted to a continuous rate |

Option history runs from 2016-01-01; underlying history from 1998-12 (HAR training). The vendor
data is licensed and not redistributable, so `data/` is git-ignored: readers must download it with
their own ThetaData key. Only derived figures are committed.

Quotes are flagged, not dropped: zero or crossed bid/ask, wide spreads, stale quotes, parity
outliers and non-standard contracts. An open leg with a flagged quote is marked with
Black-Scholes at its last implied vol afterwards. A day where either leg of the straddle fails the
flags is skipped and logged.

## Method

1. **Implied vol and spot** (`vrp/vol/implied.py`): Black-Scholes with the implied forward from
   put-call parity; the 15:45 spot is backed out of the forward, so options and hedge are valued at
   the same instant. 30-day constant-maturity ATM IV by total-variance interpolation.
2. **Forecast** (`vrp/vol/har.py`, `walkforward.py`): HAR-RV on log close-to-close realized vol,
   21-day horizon, expanding window, monthly refits, a 21-row gap so no training target is
   unfinished, at least three years of training. The forecast for day t uses OHLC through t-1.
3. **Backtest** (`vrp/backtest/`): each day, if the strategy says sell, open a straddle on the
   expiry closest to 30 days (within 21 to 45) at the strike nearest the forward. Fixed notional per
   entry (capital / 21), fractional contracts. Delta-hedge daily at the 15:45 spot. Fills at
   bid/ask (main), midpoint (optimistic bound) or half-spread; commission per contract and hedge
   cost in basis points. CBOE-style margin is tracked. Cash earns the T-bill rate. Settlement is at
   intrinsic value against the as-traded close.
4. **Strategies**: filtered (signal above threshold), always-sell (every day with a defined signal),
   random-sell (same number of entries per ticker as the filter, on random eligible days, many
   seeded draws).
5. **Metrics** (`vrp/analysis/metrics.py`): return on a fixed capital base, annualized return and
   volatility, Sharpe, maximum drawdown and its duration, worst day/week/month, 5% CVaR, skew,
   turnover, share of days with an open position, peak margin as a share of capital.
6. **Inference** (`vrp/analysis/inference.py`): paired stationary block bootstrap of the Sharpe
   difference (automatic mean block length); deflated Sharpe of the filtered-minus-always return
   series given the number and dispersion of variants in the registry; the holdout evaluated once on
   the frozen choice.
7. **Robustness** (`vrp/analysis/robustness.py`): grids over signal variant and threshold, fill
   model, cost level, hedge frequency (daily vs weekly) and ticker; crisis windows (2018-02,
   2020-03, 2022 before the holdout; 2024-08 and 2025-04 only after the holdout run). Every variant
   run is written to a registry; freezing locks the chosen spec and the registry, and the holdout
   refuses to run if the registry changes afterwards.

## Results

Pending real-data runs. This section will be filled from the generated tables
(`data/results/tables/`) and figures (`figures/`) once the pre-holdout run and the single holdout
evaluation have been done. Planned contents:

- Headline: filtered vs always-sell vs random-sell on XLE+XLF+XLK, with the Sharpe difference, its
  bootstrap interval and the deflated Sharpe.
- Secondary: SPY and each single ticker.
- Holdout: the frozen spec on dates from 2024-07-01.
- Figures: vol surface (calm and stressed date), forecast vs realized vol, equity curves with the
  random-sell band, drawdowns, threshold sensitivity heatmap.

## Robustness

Pending real-data runs (grid table `robustness_grid.csv`, crisis table `crisis_windows.csv`).

## Limitations

- **Snapshot and hedging**: decisions and hedges happen at one 15:45 ET snapshot, not continuously;
  there is no intraday hedging or intraday realized vol. The day's close (16:00) and end-of-day
  volume are never used for that day's decision.
- **European approximation**: Black-Scholes with the implied forward prices American options. A
  rule assumes a deep in-the-money short call is assigned before an ex-dividend date when its time
  value is below the dividend; early exercise of in-the-money puts at high rates is not modelled.
- **Settlement**: options settle at intrinsic value against the as-traded expiry close, an
  approximation of physical settlement and the resulting share delivery.
- **Hindsight inputs**: the dividend schedule is read past the holdout when backing out the spot
  near the cutoff (distribution calendars are published in advance); the spot falls back to the
  forward plus dividends when no clean expiry exists.
- **Costs**: fills at the bid/ask snapshot quote assume the whole size trades at the quote;
  fractional contracts are used for sizing. Real slippage on larger size would be worse.
- **Margin**: the CBOE-style requirement can exceed the capital base; peak margin is reported and
  flagged above 100%.
- **Data**: quality flags and the coverage report show what was flagged or missing; coverage gaps
  are not filled. Data is licensed and not redistributable.
- **Number of variants**: the registry counts every variant tried (signal x threshold, fill, cost,
  hedge frequency); the deflated Sharpe uses that count, but the count is only as honest as the
  registry. The holdout is a single sample of one regime.
- Research code, not investment advice.

## Reproduce

```sh
uv sync
echo "THETADATA_API_KEY=..." > .env       # your own key; never commit it
uv run python -m vrp.data.build          # phase 1: download and clean (resumable, cached)
uv run python -m vrp.vol.build           # phase 2: IV, HAR forecasts, forecast evaluation
uv run python -m vrp.backtest.build      # phase 3: one backtest (see --help for options)
uv run python -m vrp.run_all             # phases 1-4: tables in data/results/tables, figures in figures/
uv run python -m vrp.run_all --from-stage analysis --freeze          # lock the choices
uv run python -m vrp.run_all --from-stage analysis --run-holdout     # the one holdout evaluation
uv run pytest                            # offline tests (live ThetaData tests: -m live)
```

Everything except the holdout step reads dates before 2024-07-01 only. The holdout evaluation
refuses to run without a freeze record, after any change to the variant registry, or a second time.
