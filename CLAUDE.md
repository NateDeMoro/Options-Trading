# Options-Trading

Volatility-selling backtest on sector ETF options (HAR-RV forecast vs implied vol). Python 3.12 via uv (`uv sync`, `uv run ...`).

| Path | Open when... |
|---|---|
| `notes/prelimary-notes.md` | checking data-source research, known data biases, or open decisions |
| `notes/vol-selling-backtest/plan.md` | implementing any phase; the four-phase plan and its tests |
| `notes/findings.md`, `notes/review-fixes/plan.md`, `notes/third-review/plan.md`, `notes/alpha-headline/plan.md` | checking review findings (#1-82) and their fix status, the review-fix plan, the third-review plan (redefined pre-registered test), or the alpha-headline plan (standalone headline, alpha vs always-sell as primary test) |
| `notes/z-sizing/hypothesis.md` | considering the proposed secondary hypothesis (z-proportional sizing vs always-sell); not implemented or pre-registered yet |
| `notes/vol-selling-backtest/{understanding,existing-structure,similar-patterns}.md` | needing the goal, data facts, or layout templates behind the plan |
| `pyproject.toml`, `uv.lock` | adding or changing dependencies (`uv add <pkg>`) |
| `vrp/config.py` | changing tickers, dates, `HOLDOUT_START`, `SKILL_BLOCK`, `ALPHA_BLOCK`/`ALPHA_PASS_BLOCKS`/`ALPHA_SENSITIVITY_BLOCKS`, `PRIMARY_SAMPLE_START` (fixed sample start from the grid's longest warm-up), snapshot time, quote filters, data paths, `OCC_ADJUSTED_ACTIONS`, `UNSCHEDULED_CLOSURES` (closure -> announcement), per-ticker margin, option fees/hedge cost or spot-expiry settings |
| `vrp/data/schema.py` | changing the canonical chain table (contract for phases 2-4; update `tests/test_schema.py`) |
| `vrp/data/fetch_options.py`, `calendar.py` | changing ThetaData downloads, caching/retries/per-call deadline, empty prior-day volume handling, trading days, `known_closes` (closures count only from announcement) or early-close snapshot time |
| `vrp/data/fetch_underlying.py`, `fetch_rates.py` | changing yfinance OHLC, as-traded dividends (`dividends`/`dividends_adj`), corporate-action dates (`splits` + OCC-adjusted list), `spot_dividends` or the FRED T-bill rate |
| `vrp/data/quality.py` | changing quote flags, coverage check or the quality summary |
| `vrp/data/build.py`, `suspect.py` | running phase 1: `uv run python -m vrp.data.build [--tickers ..] [--start ..] [--end ..]`; `--find-suspect-days` / `--refetch-suspect-days` for cached days whose ~30-day expiry lost its ATM strikes (re-fetch replaces a day only on success); `suspect.strike_adjustment_dates` flags unknown OCC strike adjustments |
| `vrp/vol/realized.py`, `har.py` | changing realized-vol estimators (dividend-adjusted), the forward target, the HAR spec/fit or the 15:45 live features |
| `vrp/vol/walkforward.py` | changing monthly refits, the 21-row gap, the 15:45 forecast timing (needs the snapshot `spot`) or the forecast-error band |
| `vrp/vol/implied.py`, `surface.py` | changing BS/IV inversion, implied forward, 15:45 spot (median of 3 expiries >= 7 days, dividends estimated as the median of the last four paid), 30-day ATM IV (trading-day-time interpolation, annualized in trading days like HAR) or the IV grid |
| `vrp/vol/evaluate.py`, `vrp/signal.py` | changing forecast scoring (QLIKE on expected variance) or the signal variants (band_z k=1 is the primary) |
| `vrp/vol/build.py` | running phase 2: `uv run python -m vrp.vol.build [--tickers ..]` (pre-holdout only) |
| `vrp/backtest/selection.py`, `costs.py`, `margin.py` | changing which straddle is sold, fill modes/commissions/exchange fees/price-based hedge cost, or the CBOE margin rule (15% SPY, 20% others) |
| `vrp/backtest/position.py`, `cash.py` | changing a straddle's life (marks, hedge, settlement, assignment, early `close`) or T-bill interest on cash |
| `vrp/backtest/engine.py`, `strategies.py` | changing the daily ladder loop, corporate-action close/entry block, closed-day settlement, notional sizing (`fixed`/`inv_iv`), model marks, the look-ahead/holdout guard, or filtered/always/shifted-pattern baselines (`ShiftedSell`: random_common is the reference, run as systematic monthly shifts via `systematic_shifts` and `config.BASELINE_SHIFT_STEP`; per-ticker random not run); early assignment reads `spot_dividends` |
| `vrp/backtest/build.py` | running phase 3: `uv run python -m vrp.backtest.build [--strategies ..] [--fill ..] [--sizing ..] [--zero-costs] [--workers N] ...` (pre-holdout only; `start` for the holdout run; positions carry `entry_band_z`; replays run in a spawn process pool, `config.BACKTEST_WORKERS`, 0/1 = serial, same output; progress to stderr and `data/results/progress.log` via `vrp/progress.py`) |
| `vrp/analysis/metrics.py`, `inference.py` | changing Sharpe/drawdown/CVaR/turnover/vol-matched metrics, the studentized block bootstrap (Politis-White length), the deflated Sharpe (signal x threshold trials, effective n) or the once-only holdout evaluation (config/source/inputs guard; headlines standalone metrics and alpha, skill under supporting) |
| `vrp/analysis/alpha.py` | changing the primary filter test: alpha of filtered on always-sell daily excess returns, joint day-pair block bootstrap (pass needs 63 and 126; 21 sensitivity), HAC SE, residual IR, rank among common-shift draws |
| `vrp/analysis/skill.py` | changing the supporting trade-level skill test: return-on-premium regression on entry band_z (inverse-variance ticker weights, re-estimated per resample), date-block bootstrap (63-date block; pass needs 63 and 126, 21 sensitivity), pre-holdout exit guard, within-ticker quintiles, minimum detectable slope |
| `vrp/analysis/robustness.py`, `figures.py` | changing the variant grid, the fixed sample start, registry (trials = signal x threshold; needs >=2 scored; entries carry source_hash)/freeze provenance (clean tree ignoring untracked figures/ and data/, config, source and inputs hashes, `--force-refreeze`), crisis windows (model-mark share) or the figures (path-calibrated common-shift band) |
| `vrp/run_all.py` | running phase 4 (writes `filtered_headline.csv` first, alpha rows in `inference.csv`): `uv run python -m vrp.run_all [--from-stage analysis] [--freeze [--force-refreeze]] [--run-holdout] [--workers N]`; writes `random_final_rank.csv`, level metrics labelled `_at_actual_exposure` |
| `README.md`, `figures/` | updating the public write-up (results, how it works, findings highlights) and the committed main-period figures |
| `tests/synthetic.py` | needing seeded GBM paths or a Black-Scholes chain in tests |
| `tests/`, `pytest.ini` | adding tests; `-m live` runs ThetaData tests (skipped by default and in CI) |
| `.github/workflows/tests.yml` | changing CI (uv sync + pytest, no live tests); GitHub CI is disabled, so run `uv run pytest` locally before merging |
| `.env` | never commit; holds `THETADATA_API_KEY` (read by `thetadata.ThetaClient`) |
| `.gitignore` | adding generated files; `data/` stays ignored (vendor data is not redistributable) |

Notes:
- Notes root for /write-plan and /review-plan: `notes/` in this repo.
- `thetadata` imports `dotenv` without declaring it, so `python-dotenv` is an explicit dependency.
- ThetaData EOD bid/ask is the 17:15 ET NBBO (often wide or stale); use intraday quotes for fills.
