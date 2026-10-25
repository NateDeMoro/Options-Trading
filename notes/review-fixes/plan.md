---
slug: review-fixes
kind: bug
status: approved
last_updated: 2026-10-25
---

# Plan: fix full-code-review findings that would skew results

Source: full code review of all four phases (2026-10-25). Each item maps to a row in `notes/findings.md`; mark each row "fixed" in the same PR.

## Change spec

### 0. Target branch

Implement on branch `fix/review-findings` in the worktree `/Users/natedemoro/Code/Options-Trading` of repo `options-trading`, cut from `feat/phase-4-analysis` (PR #5, not yet merged). Open the PR against `feat/phase-4-analysis`; GitHub retargets it to `main` when #5 merges. Do not touch `/Users/natedemoro/Code/Options-Trading-download` or anything under `data/` (a live download shares it); run no real builds.

### 1. Abstract

A full review found two issues that would change the headline (corporate actions booking fake losses, and a deflated Sharpe that tests the wrong quantity), several medium biases, and a handful of small ones. This PR fixes all of them with tests, so the first real-data run is trustworthy.

### 2. Changes, by finding number

High:
- (11, 13) Corporate actions. Detect action dates from the underlying cache's `splits` column (yfinance records XLE/XLK 2:1 on 2025-12-05 and XLF's 2016-09-19 XLRE distribution as a 1.231 split). In the engine: on the last trading day before an action date, close every open straddle at that day's 15:45 quotes using the configured fill model (buy back at the ask under bid/ask fills; model mark if a quote is unusable) and unwind its hedge at the 15:45 spot; do not open any position whose expiry is on or after the next action date. Record these as a distinct close reason and count them in outputs. Restore yfinance dividends to as-traded amounts (they are split-adjusted, like `close`) in `vrp/data/fetch_underlying.py`, and use as-traded dividends wherever dividends meet as-traded prices (spot back-out, hedge dividends, early-assignment rule). Document both in README limitations (entries blocked ahead of each action).
- (26) Deflated Sharpe. Apply it to the filtered strategy's own daily excess-return Sharpe, with the number of trials and the cross-trial Sharpe variance taken from the registry's filtered Sharpes (not active-series Sharpes). Keep the paired bootstrap as the test of the difference versus always-sell. Update README hypothesis/method text so it states exactly these two tests.

Medium:
- (16) Forecast as of 15:45. Redefine the HAR timing so the forecast on day t uses features through day t, with day t's close replaced at prediction time by the 15:45 snapshot spot from phase 2 (`snapshot_spot`, already in `iv30.parquet`); training still uses official closes. The target becomes realized vol over returns t+1..t+21 (what the straddle earns against). Adjust the refit gap so no training target extends past the refit date, the error band so it uses only outcomes closed by day t, and evaluation alignment accordingly. Days without a 15:45 spot get no forecast (no trade). Tests: changing day t's 15:45 spot changes the forecast; changing day t's official close does not; gap and band boundaries hold.
- (12) Moneyness filter. Exclude zero-bid, zero-ask and crossed quotes when choosing the forward proxy. Add a read-only diagnostic (CLI flag on the data build, e.g. `--find-suspect-days`) that lists cached ticker-days whose ~30-day expiry has no strike within 2% of the implied forward, plus an option to re-fetch exactly those days (deleting only their cache files). Do not run it here.
- (21) Model marks. When a leg has no usable quote, price it at that day's at-the-money IV for its expiry (from the same snapshot), falling back to the last IV only if none exists; keep counting model marks.
- (27) Block length. Replace the estimator with a correct Politis-White (2004, with the Patton-Politis-White 2009 correction) data-driven lag window and cap; a hand-rolled version or `arch.bootstrap.optimal_block_length` are both acceptable (if adding `arch`, add it via uv). Test on AR(1) series that the estimate rises with persistence and is near 1 for white noise.
- (28) Common sample. Trim every sweep spec and the primary to one common start date (the latest first-entry date across specs) before computing registry Sharpes, the heatmap and the deflated-Sharpe trial variance.

Low:
- (22) Random baseline matches the filter's realized entries per ticker (after skips), not its signal count.
- (23) Combined portfolio divides by the capital of the tickers present on each date.
- (18) QLIKE for HAR uses the model's expected variance (exp(2 mu + 2 sigma^2)), not the square of expected vol.
- (17) Realized vol (features and target) uses dividend-adjusted returns, so ex-dividend drops are not counted as volatility.
- (30) 30-day IV interpolates total variance in trading-day time (holiday-aware calendar), not calendar time.
- (29) Report a one-sided confidence bound consistent with the one-sided p-value (or two-sided both), and apply a +1 correction to bootstrap and random-share p-values.
- (31) README limitations state plain T-bill financing and unenforced margin.

### 3. Out of scope

Forbidding `--freeze` together with `--run-holdout` (not requested). Re-downloading suspect days (needs the finished download).

### 4. Resume checklist

1. `cd /Users/natedemoro/Code/Options-Trading`, `git checkout fix/review-findings` (already created from `feat/phase-4-analysis`).
2. `uv sync`; tests with `uv run pytest tests/<file>`.
3. TDD: start with the corporate-action tests (engine closes before the action date; no entry crossing it; as-traded dividends).
4. Commit with `--no-verify`; update `CLAUDE.md` rows and mark each `notes/findings.md` row fixed.

## Testing

- Integration: synthetic path with a 2:1 split mid-sample shows no fake loss (P&L across the split within noise of an unsplit twin path), positions closed the day before, no entry crossing it.
- Integration: simulated filtered-vs-always returns where the filter has the higher Sharpe but skipped trades are profitable; the deflated Sharpe no longer contradicts the bootstrap.
- Unit tests for each item above, each failing before its fix.
