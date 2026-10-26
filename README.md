# Volatility selling on sector ETF options

Does a volatility forecast make selling at-the-money straddles worth doing? This repo tests that
on XLE, XLF, XLK and SPY options with a daily ladder of delta-hedged short straddles, filtered by
the gap between implied volatility and a walk-forward HAR-RV forecast, against always-selling and
a random-entry baseline. The result is reported whether it is positive or negative.

## Status

Code, tests and the analysis pipeline are complete. The real-data runs (pre-holdout results and the
one-time holdout check) have not been run yet, so the results section below is empty on purpose.
No number in the results section comes from a backtest. Figures quoted in the hypothesis and
limitations text come from review diagnostics: synthetic simulations (positions held, baseline
ranks, bootstrap calibration) and always-sell sanity runs used to verify the engine (for example
the March 2020 model-mark share). No filtered-vs-always comparison or test statistic was computed
before the design was finalized.

## Hypothesis (fixed before any results)

**The test design was finalized before any backtest results were computed.**

Everything uses the equal-capital XLE+XLF+XLK portfolio on pre-holdout data from
`PRIMARY_SAMPLE_START` (`vrp/config.py`: the first option day plus the longest signal warm-up in the
registered grid, set before results; every variant in the sweep and the primary are scored from it,
so adding a variant cannot move the sample), with bid/ask fills and base costs. All tests are
one-sided at 5%. The filtered strategy is band z-score above 1 (`band_z`, k=1).

**Headline: is the filtered strategy good on its own?** Reported for the filtered strategy alone
(`filtered_headline.csv`): total P&L, annualized excess return over T-bills, annualized Sharpe of
daily excess returns with a one-sided test against zero (studentized block bootstrap, Ledoit-Wolf
2008), maximum drawdown, 5% CVaR and mean open positions. Level metrics are at actual exposure.

**Primary: does the filter add value beyond being short volatility?** In simulations calibrated to these ETFs the filter holds
about 2.6 positions on average against about 21 for always-sell, so its raw performance mostly reflects how
much volatility it sells, not whether its timing is good. The test therefore regresses the filtered
portfolio's daily excess returns on always-sell's over the same dates,
r_f = alpha + beta * r_a + e (`vrp/analysis/alpha.py`). Beta absorbs the filter's time in the market;
alpha is what remains. Inference is a circular block bootstrap that resamples (r_f, r_a) day pairs
jointly in fixed blocks, recentred on zero, one-sided for alpha > 0 with the +1 correction.
**The hypothesis passes if the one-sided p-value is below 0.05 at BOTH the 63- and the 126-trading-day
block**; the 21-day block is a reported sensitivity only and never decides. A block as long as the
sample is undefined (NaN, flagged `block_too_long`) rather than reported as p = 1. Also reported:
annualized alpha (x252), beta, the bootstrap SE and a Newey-West HAC SE as a cross-check (both
approximate: the bootstrap SE runs about 6-16% small in heavy tails, so SEs, the minimum detectable
effect and effective n are optimistic; p-values at the zero boundary are not affected), the residual
information ratio, and the filter's alpha rank among the common-shift baseline draws (each draw
regressed on always-sell the same way; a no-skill filter ranks about 50%). Secondary: the same
regression for each ticker and for SPY alone.

**Supporting evidence**
- The trade-level skill test: among always-sell's positions entered on or after
  `PRIMARY_SAMPLE_START` and settled or closed before `HOLDOUT_START`, regress each position's return
  on premium (P&L excluding interest over its entry straddle mid premium) on the entry-day band
  z-score, pooled across XLE, XLF and XLK with ticker fixed effects and inverse-variance ticker
  weights (variance of that ticker's return on premium, recomputed inside every resample;
  `vrp/analysis/skill.py`). Date-block bootstrap (blocks of 63 entry dates, `SKILL_BLOCK`; every
  position entered on a drawn date moves with it); the pre-holdout test refuses any position that
  settled or closed on or after `HOLDOUT_START`. Same pass rule (p < 0.05 at both the 63- and
  126-date blocks, 21 as sensitivity). Quintile sorts ranked within ticker, the minimum detectable
  slope at 80% power (approximate) and SPY alone are descriptive.
- Does always-selling beat T-bills? Annualized Sharpe of daily excess returns above zero, same test as
  the headline.
- The filtered-minus-always Sharpe difference (paired studentized bootstrap): descriptive, a joint
  test of skill and exposure, uninformative when always-sell's Sharpe is near zero.
- The deflated Sharpe on the filtered strategy; its trials are the signal x threshold variants only
  (fill, cost, hedge-frequency and sizing variants change how a signal is traded, not which signal is
  chosen) and it uses the bootstrap's effective sample size instead of the day count. Every variant
  sells volatility, so a value near 1 largely reflects the variance premium.
- The filter's rank among the shifted-pattern baselines (Sharpe and final return), with the
  common-shift baseline as the reference (one shift across tickers keeps the filter's cross-ticker
  clustering). The full run uses systematic shifts, one every 21 trading days (about 90 baselines,
  skipping shifts within a month of zero, which are near-copies of the filter); the per-ticker shift
  is not run because it breaks that clustering and ranks a no-skill filter near 40% in simulation.

**Holdout** (dates from 2024-07-01): the headline metrics and the alpha regression computed once on
the holdout, reported descriptively (sign and size, with stated low power: the holdout is a single
short regime), not pass/fail, alongside the skill test. The holdout summary and JSON lead with the
standalone metrics and the alpha result, with the skill test under `supporting`.

Power is low by design of the data (about 8 years, heavily overlapping positions): the report
states the minimum detectable effect, so an honest null reads as "no detectable skill at this
sample size", not as proof of none.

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
   put-call parity; the 15:45 spot is the median of the spots backed out of the forwards of the
   three nearest expiries with at least 7 calendar days to expiry (nearer expiries carry noisy
   early-exercise premium). A forward that crosses an ex-dividend date gets the present value of
   the dividend added back, estimated as the median of the last four regular dividends already
   paid as of that day (OCC-adjusted specials excluded; never the amount realized later). The
   early-assignment check reads the same dividend series. Options and hedge are valued at the same instant. 30-day constant-maturity ATM IV by total-variance interpolation in
   trading-day time (holiday-aware calendar), so a weekend does not count as variance-bearing time.
   An unscheduled closure (2018-12-05, 2025-01-09) counts as a holiday only on snapshot dates on or
   after its announcement (`UNSCHEDULED_CLOSURES` in `vrp/config.py`).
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
   entry (capital / 21), fractional contracts (a robustness run sizes notional proportional to
   1 / entry IV). Delta-hedge daily at the 15:45 spot. Fills at bid/ask (main), midpoint
   (optimistic bound) or half-spread; $0.65 commission per contract per leg on entry plus a $0.10
   exchange/OCC/ORF fee per contract per leg on entry and on any buy-back; the hedge pays half of
   a 1-cent spread plus $0.0035 per share traded, converted each day to basis points of traded
   notional from the price (a $25 ETF pays four times the basis points of a $100 one). CBOE-style
   margin is tracked: 20% of the underlying for sector ETFs, 15% for SPY (broad-based). Cash earns
   the T-bill rate. Settlement is at intrinsic value against the as-traded close of the last
   trading day on or before the listed expiry. Corporate actions (splits and distributions, from
   yfinance's splits column, plus OCC-adjusted special distributions listed in
   `OCC_ADJUSTED_ACTIONS`, currently XLE 2019-12-30, whose strikes were cut by $1.79) are not crossed: no straddle is opened whose expiry is on or after the
   next action date, and any straddle still open on the last trading day before an action is closed
   at that day's 15:45 quotes (buy-back per the fill model, hedge unwound at the 15:45 spot) and
   counted in `n_corp_closed` and the `corporate_action` status. Dividends are as traded.
4. **Strategies**: filtered (signal above threshold), always-sell (every day with a defined signal),
   and a no-skill baseline: circular shifts of the filter's own entry pattern (so it keeps the
   filter's clustering in time and its entry count), per ticker ("random") and with one common
   shift across tickers ("random_common", which keeps cross-ticker timing), restricted to days
   always-sell actually entered. The full run uses the common shift only, slid by every 21 trading
   days (systematic, no seeds); the per-ticker shift remains available but is not run. The combined portfolio divides each day's P&L
   by the capital of the tickers present that day.
5. **Metrics** (`vrp/analysis/metrics.py`): return on a fixed capital base, annualized return and
   volatility, Sharpe, maximum drawdown and its duration, worst day/week/month, 5% CVaR, skew,
   turnover, share of days with an open position, mean open positions, peak margin as a share of
   capital. Level and tail metrics are labelled "at actual exposure"; volatility-matched versions
   (`vm_*`: the filtered series scaled to always-sell's realized volatility) sit beside them,
   because a part-time strategy looks safer only by holding fewer positions.
6. **Inference** (`vrp/analysis/inference.py`, `alpha.py`, `skill.py`): the tests above. Studentized
   stationary block bootstrap (Ledoit-Wolf 2008) with the Politis-White (2004,
   Patton-Politis-White 2009 corrected) data-driven mean block length, reporting the bootstrap SE
   and the effective sample size (the plain percentile bootstrap was 13-29% over-confident on
   fat-tailed P&L); the alpha regression with a joint day-pair block bootstrap; the skill regression with a date-block bootstrap; the deflated Sharpe over
   signal x threshold trials; the filter's rank among the shifted-pattern baselines (+1
   corrected); the holdout evaluated once on the frozen choice.
7. **Robustness** (`vrp/analysis/robustness.py`): grids over signal variant and threshold, fill
   model, cost level, hedge frequency (daily vs weekly), notional sizing (fixed vs 1 / IV) and
   ticker, all on one common sample; crisis windows (2018-02, 2020-03, 2022 before the holdout;
   2024-08 and 2025-04 only after the holdout run), each with mean open positions and the share
   of open legs priced by the model rather than a quote (in the March 2020 crash most legs on
   some tickers are model-marked, because strikes moved outside the downloaded +/-15% window, so
   crisis drawdown and CVaR rest largely on model prices). Every variant run is written to a
   registry with the hash of the sources that produced it; freezing locks the chosen spec, the
   registry, the git commit, a hash of `vrp/config.py`, a fingerprint of all Python sources under
   `vrp/` plus `pyproject.toml` and `uv.lock`, a hash of the processed inputs (chain, underlying,
   rates and trading-calendar files) and the grid. Both the freeze and the holdout refuse on a dirty tree or without git
   (untracked generated files under `figures/` and `data/` do not count; tracked changes and
   untracked files elsewhere, such as `vrp/`, do), and the holdout refuses if the registry, the
   config hash, the source fingerprint or the inputs hash changed; docs, notes and tests may change
   after the freeze without voiding it. The freeze refuses if any signal x threshold trial in the
   registry came from different sources than the current ones, and refuses to overwrite an
   existing freeze record, or to run once a holdout result exists, unless `--force-refreeze` is
   passed (a deliberate override, recorded as `refrozen_at` and `holdout_result_existed`, with each
   replaced record kept in `previous_freezes`). All data the holdout will read must
   be in place before freezing, since any change to it voids the freeze.
8. **Reporting conventions**: bootstrap resamples default to `n_boot` 2000 (`--n-boot`) with seed 0,
   so tables reproduce exactly. The skill sample drops, before any test: positions still open,
   positions without an entry band z-score (signal undefined), positions with a non-positive entry
   premium or a non-finite return, and (pre-holdout) nothing silently past the cut: a position that
   settles or closes on or after `HOLDOUT_START` raises instead of being dropped. A bootstrap block as
   long as the sample gives NaN and `block_too_long`, never a pass. A bootstrap
   slope that is undefined (zero variance in a resample) is discarded and `n_boot` in the output
   counts the draws kept. Raw level metrics (return, volatility, drawdown, worst periods, CVaR)
   are labelled "at actual exposure" in the column names (`_at_actual_exposure`) and in the
   drawdown figure; `random_final_rank.csv` gives the filter's final cumulative return and its
   rank among the baseline draws.

## Results

Pending real-data runs. This section will be filled from the generated tables
(`data/results/tables/`) and figures (`figures/`) once the pre-holdout run and the single holdout
evaluation have been done. Planned contents:

- Headline: the filtered strategy on its own (`filtered_headline.csv`), then the primary alpha
  regression against always-sell (alpha, beta, bootstrap and HAC SEs, residual IR, rank among the
  common-shift draws).
- Supporting: the skill regression (SE, effective sample size, minimum detectable slope, quintile
  sort), always-sell against T-bills, the filtered-minus-always Sharpe comparison and the deflated
  Sharpe.
- Secondary: SPY and each single ticker.
- Holdout: the frozen spec on dates from 2024-07-01.
- Figures: vol surface (calm and stressed date), forecast vs realized vol, equity curves with the
  path-calibrated shifted-pattern band (90% of whole paths inside) and a volatility-matched
  filtered curve, drawdowns, threshold sensitivity heatmap.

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
  for short shares, short option proceeds earn the full T-bill rate (a broker would pay less),
  and the CBOE-style margin requirement is reported but never enforced (no forced liquidation,
  no margin interest).
- **Settlement**: options settle at intrinsic value against the as-traded expiry close, an
  approximation of physical settlement; the hedge unwind is charged on the physically delivered
  shares at the close price, and an assigned call is bought back at intrinsic value with no fee.
- **Hindsight inputs**: the dividend ex-dates are read past the holdout when backing out the spot
  near the cutoff (distribution calendars are published in advance), but the amounts are
  estimated from the median of the last four dividends already paid. The spot falls back to the nearest expiry when
  none is a week out.
- **Model marks**: a leg with no usable quote is marked at the expiry's ATM IV, which ignores
  skew, and a pre-corporate-action close on an unusable quote fills at the model mark with no
  spread (3 action days), so exit costs there are slightly optimistic and marks carry small noise.
- **Costs**: fills at the bid/ask snapshot quote assume the whole size trades at the quote;
  fractional contracts are used for sizing. Real slippage on larger size would be worse.
- **Margin**: the CBOE-style requirement can exceed the capital base; peak margin is reported and
  flagged above 100%.
- **Data**: quality flags and the coverage report show what was flagged or missing; coverage gaps
  are not filled. Data is licensed and not redistributable.
- **Number of variants**: the registry records every variant tried, and the deflated Sharpe counts
  the signal x threshold ones; the count is only as honest as the registry (a deletable file,
  anchored by the pre-registration commit). The holdout is a single sample of one regime.
- **Statistical power**: the minimum detectable slope is reported with the result; positions
  overlap heavily, so the effective sample is far smaller than the position count.
- Research code, not investment advice.

## Reproduce

```sh
uv sync
echo "THETADATA_API_KEY=..." > .env       # your own key; never commit it
uv run python -m vrp.data.build          # phase 1: download and clean (resumable, cached)
uv run python -m vrp.vol.build           # phase 2: IV, HAR forecasts, forecast evaluation
uv run python -m vrp.backtest.build      # phase 3: one backtest (see --help for options)
uv run python -m vrp.run_all             # phases 1-4: tables in data/results/tables, figures in figures/
uv run python -m vrp.run_all --from-stage analysis --freeze          # lock the choices (add --force-refreeze only to deliberately replace a freeze)
uv run python -m vrp.run_all --from-stage analysis --run-holdout     # the one holdout evaluation
uv run pytest                            # offline tests (live ThetaData tests: -m live)
```

Everything except the holdout step reads dates before 2024-07-01 only. The holdout evaluation
refuses to run without a freeze record, after any change to the variant registry, or a second time.
