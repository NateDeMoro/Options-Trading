---
issue: n/a
kind: feature
opener: user (verbal)
related_issues: []
related_prs: []
status: introduced
last_updated: 2026-10-24
---

# Understanding

## Source request (user, verbal, 2026-10-23)

"I'm building a quant project: backtesting a volatility-selling options strategy on sector ETFs. It's a signal of quant skill for MS quant finance applications and for trading interviews, so rigor and honesty matter more than a flashy result. A clean negative result is acceptable if it's done properly."

Core trade: sell an ATM straddle, delta-hedge with the underlying, hold to expiry. Question: does a filter (sell only when IV is high relative to a HAR-RV forecast of realized vol) beat a naive always-sell baseline after costs? Two layers evaluated separately: the volatility model (IV, HAR-RV forecast, walk-forward evaluation) and the strategy (signal, day-by-day simulation, costs, capital, baselines, sensitivity). Deliverables: public-ready repo, README, reproducible scripts, figures (vol surface, forecast vs realized, equity curves vs baselines).

Later narrowing in conversation:
- Data: ThetaData Options Standard (bought), history from 2016-01-01. Stock data is not included (stock history returns PERMISSION_DENIED).
- Schedule: daily ladder (new ~30-day straddle every day, overlapping positions).
- Universe: XLE, XLF, XLK, plus SPY as a liquid reference.
- Threshold idea from the user: band around the HAR forecast built from out-of-sample errors; sell when IV exceeds the forecast by k bands.
- Many variants allowed, but with one pre-registered primary hypothesis, all variants reported, a locked holdout, and a multiple-testing correction.
- Build as one plan, four PRs (one per phase), private GitHub repo made public at the end.

## Goal and kind (Q1)

Feature (greenfield). Once shipped, the repo reproduces, from a single command per phase, an honest answer to: does the HAR-RV-based IV filter improve a delta-hedged short-straddle ladder on sector ETFs after realistic costs, 2016 to present?

## Surface (Q2)

New Python package in `/Users/natedemoro/Code/Options-Trading` (currently only `pyproject.toml`, `CLAUDE.md`, `notes/`). Four layers: data ingestion and quality checks; volatility model and signal; backtest engine; analysis and deliverables.

## Current vs desired behaviour (Q3)

Today: an empty uv project with `thetadata` and `python-dotenv` installed and a verified API key. Desired: cached raw data, cleaned option chains with quality flags, daily out-of-sample vol forecasts with accuracy metrics, a backtest producing daily P&L for filtered, always-sell, and random strategies, and a README with figures and limitations.

## Who and why now (Q4)

The user (senior, Stats and Data Science) for MS quant finance applications and trading interviews. Constraint: the ThetaData subscription is month-to-month, so the full download should finish in the first month; vendor data must not be committed to the public repo.

## Done criterion (Q5)

Running the documented commands regenerates: the data quality report, the forecast evaluation table (RMSE, MAE, QLIKE, Mincer-Zarnowitz) for HAR vs baselines, the strategy metric table (return on capital, Sharpe, max drawdown, tail losses, turnover) for filtered vs always-sell vs random, robustness and holdout results with a deflated Sharpe, and the three required figures. A synthetic end-to-end test shows the engine earns roughly the variance premium when IV is set above true vol and roughly zero when they are equal.

## Open questions

- Holdout start date (recommendation: 2024-07-01 onward, locked until all choices are final).
- Whether the minimum-strike filter in ThetaData works on older data (on 2016-01-04 `strike_range=2` returned 578 rows instead of ~48); the downloader must not rely on it.
