# Options-Trading

A backtest of selling volatility on sector ETF options. I wanted to know whether a simple forecast could tell me when options are overpriced, and whether selling only on those days beats selling every day once trading costs are included.

## Hypothesis

Options usually price in more volatility than actually happens, so selling them tends to earn a premium. I forecast realized volatility with a HAR-RV model and sell only when implied volatility is well above the forecast. The test is whether this filter adds return beyond what always selling earns.

I fixed the test, the pass/fail rules and the main specification before running any backtests. I then opened a 2024-2026 holdout exactly once, from a frozen commit (git tag `pre-registration`).

## Data

- Option quotes at 15:45 ET from ThetaData, 2016 to 2026, for XLE, XLF and XLK, with SPY as a liquid reference.
- Daily prices, dividends and splits from yfinance.
- 3-month T-bill rates from FRED.

Each day the backtest sells a 30-day at-the-money straddle, hedges it daily with the ETF, and holds it to expiry. Fills are at the bid and ask, with commissions, exchange fees and hedging costs.

## Results

The premium exists before costs, but bid/ask spreads on sector ETF options eat it. The filter made things worse, not better.

Equal-capital XLE+XLF+XLK portfolio, returns in excess of T-bills. Main period 2016-10-24 to 2024-06-28 (1,932 days); holdout 2024-07-01 to 2026-10-23 (582 days).

| Metric | Main period | Holdout |
|---|---|---|
| Always-sell Sharpe | -0.00 (p = 0.51) | -0.53 |
| Always-sell Sharpe at mid fills / zero costs | 0.36 / 0.28 | |
| Filtered Sharpe | -0.42 | -0.49 |
| **Primary test: filter alpha over always-sell** | **-0.39% a year, p = 0.97, fails** | -0.10% a year, p = 0.78 |
| Filter alpha vs 93 shifted-timing baselines | worse than 99% | |

The premium only survives costs where options are cheap to trade. SPY's always-sell Sharpe was 0.53 in the main period and 0.49 in the holdout. XLE, XLF and XLK were between -0.25 and 0.14 in the main period and negative in the holdout.

The filter loses for two reasons. It fires when implied volatility jumps above the forecast, which mostly happens at the start of a crisis; in March 2020 it lost 1.4% of capital in the month. And implied volatility is the better forecaster: it beat the HAR model for every ticker, so the filter bets against the stronger of the two. None of the 26 variants I tried beat always-sell by a meaningful margin.

<img alt="Cumulative excess return 2016-2024 for always-sell, the filtered strategy and the common-shift baseline band" src="figures/equity_curves.png">

<img alt="Heatmap of the Sharpe difference, filtered minus always-sell, for 4 signals by 5 thresholds: no cell is meaningfully positive; the primary band_z at threshold 1 is -0.42" src="figures/threshold_heatmap.png">

I used alpha as the main test because comparing Sharpe ratios mostly measures time in the market. The filter is invested about a quarter of the time, and that alone moves its Sharpe toward zero without any skill.

Full tables, crisis windows and caveats are in [`notes/results.md`](notes/results.md). Every issue caught in review, and its fix, is in [`notes/findings.md`](notes/findings.md).

## Checks

- The holdout run refuses to start if the config, code or inputs changed after the freeze.
- A separate re-implementation matched all 271 positions of a real-data trace to within 1e-7 dollars.
- 399 offline tests cover the pipeline.

## Limitations

- One snapshot a day, so no intraday hedging.
- Black-Scholes pricing for American-style options; early call exercise is modelled, early put exercise is not.
- In March 2020 more than half of open legs were priced by model because quotes were missing.
- The holdout is only about two years, so it is supporting evidence rather than a test on its own.
- I made many design choices while looking at the 2016-2024 data (never its strategy results). The holdout is the check on that.

## Running it

Requires Python 3.12, [uv](https://docs.astral.sh/uv/) and a ThetaData account (Options Standard). The option data is not redistributable, so it is not in the repo.

```bash
uv sync
echo 'THETADATA_API_KEY="..."' > .env
uv run python -m vrp.data.build                      # download and clean option data
uv run python -m vrp.vol.build                       # implied volatility and forecasts
uv run python -m vrp.run_all --from-stage analysis   # backtests, tables and figures
uv run pytest
```

Code is in `vrp/` (data, vol, backtest, analysis), settings in `vrp/config.py`, and the full write-up in `notes/`.
