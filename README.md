# Options-Trading

A backtest of selling volatility on sector ETF options (XLE, XLF, XLK, with SPY as a liquid reference). Every trading day it sells a 30-day at-the-money straddle, delta-hedges it daily with the ETF, and holds it to expiry, using real 15:45 ET option quotes from 2016 to 2026. The question is whether a filter that sells only when implied volatility looks rich against a HAR-RV forecast of realized volatility does better than selling every day, after realistic costs.

The test was pre-registered: the design, pass/fail rules and primary specification were fixed before any backtest results were computed, and a 2024-2026 holdout was opened exactly once after a frozen, fingerprinted commit (git tag `pre-registration`).

## Results

A clean negative result: the volatility premium exists before costs, but bid/ask spreads on sector-ETF options consume it, and the forecast-based filter makes things worse, not better.

Equal-capital XLE+XLF+XLK portfolio, $1M per ticker, bid/ask fills with commissions, exchange fees and price-based hedge costs, returns in excess of T-bills. Main period 2016-10-24 to 2024-06-28 (1,932 days); holdout 2024-07-01 to 2026-10-23 (582 days).

| Metric | Main period | Holdout |
|---|---|---|
| Always-sell: Sharpe of excess returns | **-0.00** (p = 0.51) | -0.53 |
| Always-sell: Sharpe at mid fills / zero costs | 0.36 / 0.28 | |
| Filtered (sell when band_z > 1): Sharpe | -0.42 | -0.49 |
| **Primary: filter alpha over always-sell** | **-0.39% a year**, p = 0.97, fails | -0.10% a year, p = 0.78 |
| Filter alpha vs 93 shifted-timing baselines | worse than 99% | |
| Skill test: return on premium vs signal, 5,707 trades | slope -0.001, p = 0.53 | slope -0.011, p = 0.59 |
| Deflated Sharpe of the filter (20 signal trials) | 0.01 | |

<img alt="Cumulative excess return 2016-2024 for always-sell, the filtered strategy and the common-shift baseline band: always-sell ends near zero after a 12% drawdown in March 2020; the filter ends at -3% at actual exposure and -14% when scaled to always-sell's volatility" src="figures/equity_curves.png">

<img alt="Heatmap of the Sharpe difference, filtered minus always-sell, for 4 signals by 5 thresholds: no cell is meaningfully positive; the primary band_z at threshold 1 is -0.42" src="figures/threshold_heatmap.png">

### Why alpha is the primary test

Comparing the filter's Sharpe ratio with always-sell's mostly measures time in the market, not skill. The filter is invested on about a quarter of days, and a strategy that participates part of the time at random has a Sharpe ratio that shrinks toward zero: it looks worse than always-sell whenever selling volatility pays and better whenever it loses, with no skill at all. Regressing the filter's daily returns on always-sell's separates the two: beta absorbs the smaller exposure, and alpha is whatever return the filter adds beyond it. In simulation, a no-skill part-time filter gets alpha near zero and passes no more than about 5% of the time, as it should. The trade-level skill test asks the same question without a threshold: among always-sell's own trades, did the ones entered when the signal said "rich" earn more per dollar of premium?

### By ticker

The premium survives costs only where options are cheap to trade.

| Ticker | Always-sell Sharpe (main) | Always-sell Sharpe (holdout) | Filter alpha, a year (main) |
|---|---|---|---|
| SPY | 0.53 | 0.49 | -0.22% |
| XLE | 0.06 | -0.33 | -0.72% |
| XLF | 0.14 | -0.29 | -0.37% |
| XLK | -0.25 | -0.69 | -0.13% |

### Why the filter loses

The filter fires when 30-day implied volatility jumps above the forecast, which mostly happens at the start of a crisis. In March 2020 it went from a handful of open straddles to about 20 just as volatility kept rising, and lost 1.4% of capital in the month. Implied volatility is also simply the better forecaster: it beats the HAR model on RMSE and QLIKE for every ticker (SPY QLIKE 0.44 vs 0.47), so a filter built on "IV versus our forecast" bets against the stronger of the two. Across all 26 variants (4 signals x 5 thresholds, plus fill, cost, hedging and sizing changes) none beats always-sell by a meaningful margin.

Full tables, crisis windows and caveats are in [`notes/results.md`](notes/results.md).

## Verifying these results

- **The design was locked before the holdout.** `data/results/freeze.json` records the primary specification, a digest of the registry of every variant run, and hashes of the config, all source files and all processed inputs, at the clean commit tagged `pre-registration`. The holdout evaluation refuses to run if any of them changed, if the tree is dirty, or if a holdout result already exists.
- **Every table regenerates from code.** `uv run python -m vrp.run_all` rebuilds the data, forecasts, backtests, tables and figures. The option data is ThetaData's and is not redistributable, so it is not in the repo; with your own key (Options Standard tier) the download is reproducible day for day.
- **The engine reconciles independently.** A separate re-implementation recomputed all 271 positions of a real-data trace to within 1e-7 dollars, and perturbation tests confirm that changing any data after a decision day leaves that day's signal, selection, fill and mark bit-identical. 395 offline tests cover the pipeline, including a known-answer test that the engine earns the premium when implied volatility is set above true volatility and about zero when they are equal.
- **Every bias found along the way is logged.** [`notes/findings.md`](notes/findings.md) lists 84 issues caught in planning and four rounds of review, each with how it was caught, which way it would have pushed the results, and the fix.

## How it works

1. **Data.** ThetaData option quotes at 15:45 ET (15 minutes before early closes) for every expiry up to 60 days, 2016 onward; yfinance daily prices with as-traded dividends and splits; FRED 3-month T-bill rates. Quality flags mark zero, crossed, wide and stale quotes and put-call parity outliers.
2. **Implied volatility and spot.** Black-Scholes implied volatility on the forward implied by put-call parity, so dividends and rates are handled by the options themselves; the 15:45 spot is the median across up to three expiries; 30-day at-the-money IV interpolates total variance in trading-day time.
3. **Forecast.** HAR-RV on log realized volatility (daily, weekly and monthly lags), as of 15:45 on the decision day, refit monthly on an expanding window with a gap so no training target overlaps the refit date. The forecast-error band uses only errors whose outcomes are already known.
4. **Signal.** band_z = (IV - forecast) / error band; sell when above 1. Three alternative signals (premium-adjusted z-score, spread, ratio) at five thresholds each form the robustness grid.
5. **Simulation.** A daily ladder of 30-day straddles, sold at the bid, marked at mid, delta-hedged daily at the 15:45 spot, settled at intrinsic against the close. Commissions, exchange fees and a price-based hedge cost apply; cash earns or pays the T-bill rate. Early call assignment before ex-dividend dates is modelled, and no position is held across a split or OCC strike adjustment.
6. **Baselines.** Always-sell, and the filter's own entry pattern slid by every 21 trading days (93 baselines with one shift common to all tickers), so random timing keeps the filter's clustering.
7. **Inference.** Alpha by joint day-pair block bootstrap, the skill test by date-block bootstrap with inverse-variance ticker weights; both must pass at one-sided p < 0.05 with 63- and 126-day blocks. Sharpe ratios use a studentized block bootstrap; the deflated Sharpe counts the 20 signal x threshold trials.
8. **Freeze and holdout.** One command freezes the specification and fingerprints; the holdout is then evaluated once and reported descriptively.

## What the reviews caught

Four rounds of review, including runs against the real data, found problems that would have changed the conclusion:

- **Fake losses from corporate actions.** XLE and XLK split 2-for-1 on 2025-12-05, and XLE's December 2019 special distribution made the exchange cut every strike by $1.79. Open positions kept the old strikes, booking one-day losses of up to half the portfolio that never happened.
- **A significance test asking the wrong question.** The deflated Sharpe was first applied to filtered-minus-always returns, which are mostly the trades the filter skips; it would have rejected a filter that genuinely improved the Sharpe ratio.
- **Look-ahead.** The first design used the 16:00 close and 17:15 volume for a 15:45 decision, counted a market closure before it was announced, and used dividend amounts not yet declared.
- **A fix that introduced a bias.** Interpolating IV in trading days but annualizing in calendar days made IV read about 1 vol point lower on Fridays than midweek; the next review caught it.
- **Hidden crisis losses.** Options whose quotes vanished in a crash were priced at their last, calm-period volatility.

## Limitations

- **End-of-day hedging.** One snapshot a day at 15:45; no intraday hedging, so gap risk is understated relative to a desk hedging continuously.
- **European pricing.** Black-Scholes on the implied forward approximates American-style ETF options; early call exercise is modelled, early put exercise is not.
- **Model marks in crises.** Only strikes within 15% of the forward were downloaded, so in March 2020 more than half of open legs were priced by model rather than a quote.
- **Financing and margin.** Cash earns the plain T-bill rate with no borrow spread; margin is reported but not enforced.
- **Short holdout.** About two years, dominated by August 2024 and April 2025, so it is supporting evidence rather than a test on its own.
- **Choices made with the data in view.** Many design decisions were made while looking at the 2016-2024 data (never its strategy results); the holdout is the check on that.

## Repository layout

| Path | Contents |
|---|---|
| `vrp/data/` | ThetaData, yfinance and FRED downloads with caching and per-call deadlines, quality flags, trading calendar, suspect-day finder |
| `vrp/vol/` | Realized-volatility estimators, implied volatility and 15:45 spot, HAR-RV, walk-forward forecasts, forecast evaluation |
| `vrp/signal.py` | The four signal variants |
| `vrp/backtest/` | Straddle selection, costs, margin, positions, cash account, the daily engine with look-ahead and holdout guards, strategies and parallel replays |
| `vrp/analysis/` | Metrics, alpha test, skill test, bootstraps and deflated Sharpe, variant registry and freeze, figures |
| `vrp/run_all.py` | End-to-end pipeline, freeze and the one-time holdout |
| `vrp/config.py` | Every parameter: tickers, dates, holdout start, costs, signal grid, pass rules |
| `notes/` | Results, the findings log, and each plan written before its code |
| `figures/` | Figures from the main-period run |
| `tests/` | 395 offline tests (pytest); `-m live` runs the ThetaData checks |

## Running it

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/), plus a ThetaData account (Options Standard) for the option history.

```bash
uv sync
echo 'THETADATA_API_KEY="..."' > .env
uv run python -m vrp.data.build                      # download and clean 2016 onward (resumable)
uv run python -m vrp.vol.build                       # implied volatility, forecasts, forecast evaluation
uv run python -m vrp.run_all --from-stage analysis   # backtests, sweep, baselines, tables and figures
uv run pytest
```

`--workers` sets the number of parallel backtest replays (default 5; each needs about 1.5 GB of memory) and progress is written to `data/results/progress.log`. `--freeze` and `--run-holdout` lock the specification and run the one-time holdout; both refuse on a dirty tree.
