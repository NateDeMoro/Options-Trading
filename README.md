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
a fixed start date to 2024-07-01 (`PRIMARY_SAMPLE_START` in `vrp/config.py`: the first option day
plus the longest signal warm-up in the registered grid, set before results; every variant in the
sweep and the primary are scored from it, so adding a variant cannot move the sample). Two tests, each answering one
question, and then one holdout check (dates from 2024-07-01):

1. **Is the filter better than always-selling?** A one-sided paired stationary block bootstrap of
   Sharpe(filtered) minus Sharpe(always-sell), p-value with a +1 correction and a one-sided lower
   confidence bound.
2. **Does the filter's own Sharpe survive the number of variants tried?** The deflated Sharpe applied
   to the filtered strategy's daily excess-return Sharpe, with the trial count and the cross-trial
   Sharpe variance taken from the registry's filtered Sharpe ratios. Read it as "does a short-vol
   strategy's Sharpe survive multiple testing": every variant sells volatility, so their Sharpe
   ratios are centred above zero and a value near 1 largely reflects the variance premium, not
   filter skill. The paired bootstrap (test 1) is the test of the filter against always-sell.
   The deflated Sharpe errors out rather than defaulting if fewer than two variants have a
   filtered Sharpe in the registry.

SPY and each single ticker are secondary results.

- Band z-score: (30-day ATM implied vol minus HAR forecast) divided by the standard deviation of the
  trailing 252 out-of-sample forecast errors (at least 126 required). Defined in `vrp/signal.py`.
- Sharpe and all comparisons use daily excess return over a T-bill account holding the same capital.

## Data

| Source | Used for |
|---|---|
| ThetaData (`option_at_time_quote`, `option_history_eod`) | option quotes at the 15:45 ET snapshot (15 minutes before the close on early-close days), prior-day volume |
| yfinance | daily OHLC, dividends, splits (as-traded close and dividends restored; split dates drive the corporate-action handling) |
| FRED DTB3 | 3-month T-bill rate, converted to a continuous rate |

Option history runs from 2016-01-01; underlying history from 1998-12 (HAR training). The vendor
data is licensed and not redistributable, so `data/` is git-ignored: readers must download it with
their own ThetaData key. Only derived figures are committed.

Quotes are flagged, not dropped: zero or crossed bid/ask, wide spreads, stale quotes, parity
outliers and non-standard contracts. An open leg with a flagged quote is marked with
Black-Scholes at that day's at-the-money implied vol for its expiry (its last implied vol only if
the expiry has none), and these model marks are counted per day. A day where either leg of the
straddle fails the flags is skipped and logged.

## Method

1. **Implied vol and spot** (`vrp/vol/implied.py`): Black-Scholes with the implied forward from
   put-call parity; the 15:45 spot is backed out of the forward, so options and hedge are valued at
   the same instant. 30-day constant-maturity ATM IV by total-variance interpolation in
   trading-day time (holiday-aware calendar), so a weekend does not count as variance-bearing time.
2. **Forecast** (`vrp/vol/har.py`, `walkforward.py`): HAR-RV on log close-to-close realized vol,
   21-day horizon, expanding window, monthly refits, a 21-row gap so no training target runs past
   the refit date, at least three years of training. The forecast is made as of the 15:45 decision
   on day t: features run through day t with day t's close replaced by the 15:45 snapshot spot (so
   the forecast sees the day's move so far, as implied vol does), training uses official closes,
   and the target is the realized vol of the 21 returns after day t. A day without a 15:45 spot
   gets no forecast and no trade. Returns are dividend-adjusted, so ex-dividend drops are not
   counted as volatility; forecasts are scored with QLIKE on the model's expected variance.
3. **Backtest** (`vrp/backtest/`): each day, if the strategy says sell, open a straddle on the
   expiry closest to 30 days (within 21 to 45) at the strike nearest the forward. Fixed notional per
   entry (capital / 21), fractional contracts. Delta-hedge daily at the 15:45 spot. Fills at
   bid/ask (main), midpoint (optimistic bound) or half-spread; commission per contract and hedge
   cost in basis points. CBOE-style margin is tracked. Cash earns the T-bill rate. Settlement is at
   intrinsic value against the as-traded close. Corporate actions (splits and distributions, from
   yfinance's splits column) are not crossed: no straddle is opened whose expiry is on or after the
   next action date, and any straddle still open on the last trading day before an action is closed
   at that day's 15:45 quotes (buy-back per the fill model, hedge unwound at the 15:45 spot) and
   counted in `n_corp_closed` and the `corporate_action` status. Dividends are as traded.
4. **Strategies**: filtered (signal above threshold), always-sell (every day with a defined signal),
   random-sell (per ticker, as many entries as the filter actually opened after skipped days, on
   random eligible days, many seeded draws). The combined portfolio divides each day's P&L by the
   capital of the tickers present that day.
5. **Metrics** (`vrp/analysis/metrics.py`): return on a fixed capital base, annualized return and
   volatility, Sharpe, maximum drawdown and its duration, worst day/week/month, 5% CVaR, skew,
   turnover, share of days with an open position, peak margin as a share of capital.
6. **Inference** (`vrp/analysis/inference.py`): the two tests above. Paired stationary block
   bootstrap of the Sharpe difference, with the Politis-White (2004, Patton-Politis-White 2009
   corrected) data-driven mean block length; deflated Sharpe of the filtered strategy's own Sharpe
   given the number and dispersion of the registry's filtered Sharpe ratios; random-sell rank with
   a +1 corrected share; the holdout evaluated once on the frozen choice.
7. **Robustness** (`vrp/analysis/robustness.py`): grids over signal variant and threshold, fill
   model, cost level, hedge frequency (daily vs weekly) and ticker, all on one common sample; crisis windows (2018-02,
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
- **Corporate actions**: entries are blocked ahead of each split or distribution (XLE and XLK
  2:1 on 2025-12-05, XLF's 2016-09-19 XLRE distribution): no straddle is opened that would expire on
  or after the next action date, so the roughly month before each action is traded less (or not at
  all) in every strategy alike. Anything still open the day before is closed at the 15:45 quotes.
- **Financing and margin**: the hedge is financed at the plain T-bill rate with no borrow spread
  for short shares, and the CBOE-style margin requirement is reported but never enforced (no
  forced liquidation, no margin interest).
- **Settlement**: options settle at intrinsic value against the as-traded expiry close, an
  approximation of physical settlement and the resulting share delivery.
- **Hindsight inputs**: the dividend schedule is read past the holdout when backing out the spot
  near the cutoff (distribution calendars are published in advance); the spot falls back to the
  forward plus dividends when no clean expiry exists.
- **Model marks**: a leg with no usable quote is marked at the expiry's ATM IV, which ignores
  skew, and a pre-corporate-action close on an unusable quote fills at the model mark with no
  spread (3 action days), so exit costs there are slightly optimistic and marks carry small noise.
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
