# Results

Status: pre-holdout results from the full run of 2026-10-26 (`uv run python -m vrp.run_all --from-stage analysis --workers 5`, commit `71f2596`), plus the one-time holdout evaluation after the freeze (section 8).

Sample: 2016-10-24 to 2024-06-28 (1,932 trading days). Primary portfolio: equal capital in XLE, XLF and XLK ($1M each). Bid/ask fills, base costs, daily delta hedge, fixed notional per entry, a new ~30-day straddle every eligible day. Returns are excess over T-bills on the fixed capital base.

Source tables: `data/results/tables/` (not committed; vendor-derived). Figures: `figures/`.

## Summary in plain English

- **Selling volatility on these sector ETFs made nothing over T-bills after costs.** There is a volatility premium before costs (always-sell Sharpe 0.36 at mid fills), but bid/ask spreads on sector-ETF options consume all of it.
- **The filter made it worse.** Its alpha against always-sell is negative and it does worse than 99% of baselines that trade the same pattern at shifted times. It tends to sell right after volatility jumps, which is often the start of a crisis.
- **The signal does not rank trades.** Trade returns do not rise with the signal's strength; the strongest "IV is rich" fifth did worst.
- **The conclusion holds across all 26 variants.** No signal, threshold, fill, cost or hedging choice makes the filter beat always-sell meaningfully.

This is a clean negative result.

## 1. Volatility forecasts (phase 2)

Out-of-sample forecasts of 21-day realized volatility, all models scored on the same dates.

| Ticker | Model | RMSE | QLIKE | MZ slope |
|---|---|---|---|---|
| SPY | HAR | 0.085 | 0.475 | 0.93 |
| SPY | Trailing 21-day RV | 0.100 | 0.697 | 0.54 |
| SPY | 30-day IV | 0.080 | 0.441 | 0.93 |
| XLE | HAR | 0.129 | 0.328 | 1.02 |
| XLE | Trailing 21-day RV | 0.147 | 0.398 | 0.61 |
| XLE | 30-day IV | 0.121 | 0.325 | 0.97 |
| XLF | HAR | 0.111 | 0.463 | 0.73 |
| XLF | Trailing 21-day RV | 0.127 | 0.626 | 0.49 |
| XLF | 30-day IV | 0.100 | 0.397 | 0.91 |
| XLK | HAR | 0.099 | 0.352 | 0.81 |
| XLK | Trailing 21-day RV | 0.114 | 0.486 | 0.56 |
| XLK | 30-day IV | 0.090 | 0.300 | 1.02 |

HAR beats trailing realized volatility everywhere, but implied volatility on its own is the best forecaster for every ticker. A filter built on "IV versus our forecast" is betting that the forecast knows something the option market does not, and the forecast is the weaker of the two.

Implied volatility sat above realized volatility on 60-70% of days (median gap about +2 vol points), and peaked on 2018-02-08/09 and 2020-03-16/18 (SPY 77%, XLE 133%, XLF 103%, XLK 86%).

## 2. Headline: the filtered strategy on its own (band_z > 1)

| Metric | Value |
|---|---|
| Sharpe of daily excess returns | -0.42 (one-sided p = 0.94 for Sharpe > 0) |
| Annualized excess return | -0.39% |
| Total excess return over the sample | -3.0% |
| Max drawdown (at actual exposure) | -3.7% |
| Mean open straddles | 1.8 (always-sell: about 63 across three tickers) |
| Days with any position open | 26% |
| Deflated Sharpe (20 signal x threshold trials) | 0.01 |

The headline table's `total_pnl` ($408,657) includes T-bill interest on the $3M capital; the excess over T-bills is the -3.0% above.

## 3. Primary test: does the filter add value beyond being short volatility?

Regression of the filtered portfolio's daily excess returns on always-sell's: r_filtered = alpha + beta x r_always. Pass rule: alpha > 0 with one-sided p < 0.05 at both 63- and 126-day blocks.

| Portfolio | Annualized alpha | Beta | p (63-day) | p (126-day) | Passes |
|---|---|---|---|---|---|
| XLE+XLF+XLK (primary) | -0.39% | 0.10 | 0.97 | 0.97 | No |
| XLE | -0.72% | 0.13 | 0.94 | 0.96 | No |
| XLF | -0.37% | 0.08 | 0.95 | 0.96 | No |
| XLK | -0.13% | 0.06 | 0.94 | 0.94 | No |
| SPY (secondary) | -0.22% | 0.13 | 0.84 | 0.82 | No |

Against 93 baselines that trade the filter's own entry pattern shifted by every 21 trading days (one shift common to all tickers): 99% had alpha at or above the filter's, and 91% had a Sharpe at or above it. Final-return rank was worse than 98-100% of baselines for XLE, XLF and XLK, and 71% for SPY.

## 4. Supporting evidence

### Does always-sell beat T-bills?

| Portfolio | Sharpe | Annualized excess return | Max drawdown |
|---|---|---|---|
| XLE+XLF+XLK | -0.00 (p = 0.51) | -0.01% | -13.7% |
| SPY | 0.53 | 1.81% | -8.9% |
| XLE | 0.06 | 0.40% | -16.3% |
| XLF | 0.14 | 0.69% | -14.0% |
| XLK | -0.25 | -1.11% | -14.4% |

Always-sell turns over about 65x capital a year in hedging and carries roughly 20 straddles per ticker.

### Does the signal pick better trades? (trade-level skill test)

Among always-sell's 5,707 positions: regression of return on premium on entry-day band_z, ticker fixed effects, inverse-variance ticker weights, date-block bootstrap.

| Sample | Slope | p (63-day) | p (126-day) | Passes |
|---|---|---|---|---|
| XLE+XLF+XLK | -0.001 | 0.53 | 0.53 | No |
| SPY (secondary) | +0.030 | 0.16 | 0.16 | No |

Return on premium by within-ticker band_z quintile (pooled XLE+XLF+XLK):

| Quintile | Mean band_z | Mean return on premium |
|---|---|---|
| 1 (signal says "cheap") | -0.70 | -2.1% |
| 2 | -0.20 | +0.6% |
| 3 | 0.03 | +2.2% |
| 4 | 0.24 | -0.2% |
| 5 (signal says "rich") | 0.71 | -3.4% |

The middle does best and both extremes do worst: no monotone relationship. SPY's quintiles are mostly positive (+4% to +6% except the lowest), consistent with SPY being the only ticker where always-sell earned the premium after costs.

### Filtered minus always-sell (joint test of skill and exposure)

Sharpe difference -0.42 (p = 0.87). Labelled a joint test because the filter holds far fewer positions; reported for completeness.

## 5. Robustness: all 26 variants (XLE+XLF+XLK)

Signal x threshold (bid/ask fills, base costs), Sharpe of the filtered strategy (always-sell is about 0.00 in every row):

| Signal | Thresholds -> Sharpe |
|---|---|
| band_z (primary) | 0: 0.01, 0.5: -0.35, **1.0: -0.42**, 1.5: -0.21, 2.0: -0.09 |
| premium_z | 0: -0.06, 0.5: -0.51, 1.0: -0.37, 1.5: -0.19, 2.0: -0.10 |
| spread (vol points) | 0: 0.01, 1: 0.00, 2: 0.03, 4: -0.05, 6: -0.21 |
| ratio | 1.00: 0.01, 1.05: -0.03, 1.10: -0.09, 1.20: -0.24, 1.30: -0.29 |

Execution variants of the primary (filtered vs always-sell Sharpe):

| Variant | Filtered | Always-sell |
|---|---|---|
| Primary (bid/ask, base costs, daily hedge, fixed size) | -0.42 | -0.00 |
| Mid fills | -0.31 | 0.36 |
| Half-spread fills | -0.36 | 0.18 |
| Zero costs | -0.38 | 0.28 |
| Double costs | -0.45 | -0.28 |
| Weekly hedging | -0.40 | 0.25 |
| 1/IV sizing | -0.60 | -0.12 |

Costs decide whether always-sell earns anything; nothing makes the filter positive.

## 6. Crisis windows (XLE+XLF+XLK, at actual exposure)

| Window | Strategy | Return | Max drawdown | Mean open | Model-priced legs |
|---|---|---|---|---|---|
| 2018-02 | Always-sell | -1.6% | -2.7% | 63 | 17% |
| 2018-02 | Filtered | -0.0% | -0.2% | 4 | 18% |
| 2020-03 | Always-sell | -2.5% | -6.9% | 63 | 58% |
| 2020-03 | Filtered | -1.4% | -3.5% | 20 | 50% |
| 2022 | Always-sell | -5.6% | -6.9% | 64 | 7% |
| 2022 | Filtered | -1.0% | -1.4% | 8 | 7% |

In March 2020 the filter went from a handful of positions to about 20 as implied volatility jumped above the forecast, and lost 1.4% while volatility kept rising. More than half of open legs in March 2020 were priced by model (strikes moved outside the downloaded window), so crisis drawdowns rest partly on model prices. Level metrics here are at actual exposure; the filter holds far fewer positions, so its smaller losses mostly reflect its smaller size (volatility-matched figures are in `headline_metrics.csv`).

## 7. Caveats

- Bid/ask fills at the 15:45 snapshot, daily hedging at the 15:45 spot; no intraday hedging.
- Black-Scholes with an implied forward is an approximation for American-style ETF options; early call exercise before ex-dividend is modelled, early put exercise is not.
- Financing at the plain T-bill rate; margin reported, not enforced.
- 19 of about 10,900 ticker-days are missing because of corrupt vendor data (none in stress periods).
- Many design choices were made with this period's data in view (never its strategy results); the holdout is the check on that.

## 8. Holdout (run once, 2026-10-26)

The design was frozen at commit `3831384` (git tag `pre-registration`; `data/results/freeze.json`, frozen 2026-10-26 22:43 UTC: primary spec, registry of 20 signal trials, config, source and input fingerprints). The frozen primary specification was then evaluated once on 2024-07-01 to 2026-10-23 (582 trading days). Holdout results are descriptive: about two years is too short to decide anything on its own.

| Question | Holdout | Pre-holdout |
|---|---|---|
| Always-sell vs T-bills (XLE+XLF+XLK): Sharpe | -0.53 (p = 0.81) | -0.00 |
| Always-sell annualized excess return | -2.3% | -0.0% |
| Filtered vs T-bills: Sharpe | -0.49 (p = 0.88) | -0.42 |
| Filtered annualized excess return | -0.2% | -0.4% |
| Primary: alpha of filtered on always-sell | -0.10% a year, beta 0.05, p = 0.78 (63-day), 0.81 (126-day): does not pass | -0.39% a year: does not pass |
| Skill test: slope of return on premium on band_z | -0.011, p = 0.59 (63-day), 0.65 (126-day) | -0.001, p = 0.53 |

By ticker on the holdout (Sharpe of daily excess returns):

| Ticker | Always-sell | Filtered | Filter alpha (annualized, p at 63-day) |
|---|---|---|---|
| SPY | 0.49 | -0.20 | -0.12% (p = 0.74) |
| XLE | -0.33 | -0.30 | -0.08% (p = 0.69) |
| XLF | -0.29 | -0.68 | -0.41% (p = 0.88) |
| XLK | -0.69 | 0.15 | +0.21% (p = 0.19) |

Holdout stress windows (XLE+XLF+XLK, excess return over the month): August 2024, always-sell -0.2%, filtered +0.1%; April 2025, always-sell -5.6%, filtered -0.4%. No positions were open across the XLE/XLK split on 2025-12-05 (entries crossing it were blocked).

**The holdout agrees with the main period.** Selling volatility on the sector ETFs lost money after costs (worse than in-sample, driven by April 2025), SPY was again the one ticker where always-sell earned the premium, and the filter again showed no value: negative alpha, no ranking skill. Nothing in the holdout changes the conclusion.

Not yet included: the crisis-window table rows for 2024-08 and 2025-04 from the pipeline (requires rerunning the analysis stage) and the holdout skill quintiles (in `data/results/holdout.json`).

## Figures

- `figures/equity_curves.png`: filtered vs always-sell vs the common-shift baseline band
- `figures/drawdowns.png`
- `figures/forecast_vs_realized.png`
- `figures/threshold_heatmap.png`
- `figures/vol_surface.png`
