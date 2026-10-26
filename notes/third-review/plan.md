---
slug: third-review
kind: bug
status: approved
last_updated: 2026-10-25
---

# Plan: third-review fixes and the pre-registered test redesign

Source: third review (five angles, real data). Each item maps to a row in `notes/findings.md` (#47-63); mark each fixed in the same PR. No real results exist yet, so changing the pre-registered test now is legitimate; the README must say the test was redefined before any results, and why.

## Decisions (user, 2026-10-25, after the gate review)

- Skill-test bootstrap block: 63 entry dates (`config.SKILL_BLOCK`) decides pass/fail; the slope p-value is also reported at 21 and 126 (`SKILL_SENSITIVITY_BLOCKS`) as sensitivity. Reason: positions live up to ~45 days and volatility regimes persist, so 21 understates the SE.
- Freeze lock: refuse to freeze and refuse the holdout on a dirty tree or without git/commit; replace "any commit voids" with fingerprints (config hash, source hash of `vrp/**/*.py` + `pyproject.toml` + `uv.lock`); docs, notes and tests may change after the freeze.
- Fourth review (user, 2026-10-25): the primary skill slope is an inverse-variance weighted fixed-effects slope (weight per ticker = 1 / variance of that ticker's return on premium in the test sample; dispersion only; weights recomputed inside each bootstrap resample). Pass rule: one-sided p < 0.05 at BOTH the 63- and the 126-date block; 21 is a reported sensitivity only. Common-shift baseline is the reference for the rank and figure band. Freeze also hashes the processed inputs, registry entries carry source_hash, and a re-freeze needs `--force-refreeze`.
- `position_table` with an `end` raises on any position entered before `end` that settled or closed on or after it (`exit_date` is recorded by the engine).

## Change spec

### 0. Target branch

Implement on branch `fix/third-review` (already created from `main`, one docs commit) in the worktree `/Users/natedemoro/Code/Options-Trading` of repo `options-trading`. PR against `main`. Do not touch `/Users/natedemoro/Code/Options-Trading-download` or write/delete anything under `data/`; no real builds; never run on or after `HOLDOUT_START`.

### 1. Abstract

The review found that the headline test confused filter skill with time in the market, one unhandled corporate action, a crash, an understated hedge cost, and several reporting and statistical weaknesses. This PR redefines the pre-registered test around a skill test at equal exposure, writes the decision rule down, and fixes the rest.

### 2. The redefined pre-registered test (user decision, 2026-10-25)

Three answers, all on pre-holdout data from `PRIMARY_SAMPLE_START`, written into README "Hypothesis" before any results:
1. Does always-sell beat T-bills after costs? Annualized Sharpe of daily excess returns for the equal-capital XLE+XLF+XLK portfolio, one-sided test that it is above zero.
2. Does the filtered strategy (band_z, k=1) beat T-bills after costs? Same statistic and test.
3. Primary, "does the signal pick better trades?": among always-sell's positions (bid/ask fills, base costs) entered on or after `PRIMARY_SAMPLE_START` and settled or closed before `HOLDOUT_START`, regress each position's return on premium (position P&L excluding interest, divided by its entry straddle mid premium) on the entry-day band_z as a continuous variable, pooled across XLE, XLF, XLK with ticker fixed effects. Inference: block bootstrap over entry dates (blocks of 63 entry dates per the Decisions section; all positions entered on a resampled date move together so cross-ticker same-day trades stay paired). The hypothesis passes if the one-sided p-value for a positive slope is below 0.05. Also report the slope's bootstrap SE, the effective number of independent observations, quintile sorts of return-on-premium by band_z (descriptive), the minimum detectable slope at 80% power, and the same regression for SPY alone (secondary).
- Retained but relabelled: the filtered-minus-always Sharpe comparison, described as a joint test of skill and exposure that is uninformative when always-sell's Sharpe is near zero.
- Holdout: the same three answers computed once on positions entered on or after `HOLDOUT_START`, reported descriptively (sign and size, with stated low power), not pass/fail.
- New module `vrp/analysis/skill.py` for the regression, the date-block bootstrap and the quintile table; wire into `run_all.py`, the headline tables, and `evaluate_holdout`. Tests: a synthetic world where the signal truly predicts return-on-premium gives a significant positive slope; a no-skill world gives a slope near zero and rejects at about the nominal rate across seeds; resampling keeps same-date positions together.

### 3. Statistics and reporting fixes

- (#51) Random baseline: replace with circular shifts of the filter's own entry pattern, per ticker, plus a variant with one common shift across tickers (preserves cross-ticker timing); use it for the random rank and the figure band. Keep entries restricted to days always-sell actually entered.
- (#53) Sharpe tests (answers 1-2 and the relabelled comparison): studentized block bootstrap (Ledoit-Wolf 2008 style). Report bootstrap SE and effective sample size.
- (#54) Deflated Sharpe (applied to answer 2): trials are the signal x threshold variants only (execution variants excluded); use the effective sample size instead of the raw day count.
- (#55) Add volatility-matched versions of the tail metrics (filtered scaled to always-sell's realized volatility) and show mean open positions next to every level metric; label raw numbers "at actual exposure".
- (#56) Replace the pointwise random band with a path-calibrated band (90% of whole shifted paths inside) or show final-value rank only.
- (#57) Add a robustness spec sizing notional proportional to 1/IV at entry (applies to all strategies; excluded from deflated-Sharpe trials).
- (#58) Freeze record stores the git commit, a hash of `vrp/config.py`, a fingerprint of all sources under `vrp/` plus `pyproject.toml`/`uv.lock`, and the grid; freeze and `evaluate_holdout` refuse on a dirty tree or without git, and the holdout refuses if either hash differs (see Decisions).
- (#61) Crisis table reports the model-mark share of open legs per window; README notes it.

### 4. Market and data fixes

- (#47) Option-adjusted distributions: add an explicit, documented list of OCC-adjusted corporate actions in `vrp/config.py` (XLE 2019-12-30, $1.791 special distribution; strikes reduced by 1.79), merged with split dates as corporate actions (no entry crossing, pre-action close backstop). That distribution must not be added back to forwards in the spot back-out (OCC adjusted the strikes, so option prices do not embed it); the hedge still receives it as cash. Add a detector test helper (or diagnostic) that flags any ex-date where all existing strikes of an expiry change, so unknown adjustments surface.
- (#48) Settle expiries at the close of the last trading day on or before the listed expiry date (SPY 2018-12-05).
- (#49) Hedge cost per ticker per day from price: half of a 1-cent spread per share plus a per-share commission (config, default $0.0035), converted to basis points of traded notional; replaces the flat 1 bp.
- (#59) Unscheduled market closures count in the trading-day calendar (IV30 interpolation) only from their announcement date: config list with announcement dates (2018-12-05 announced 2018-12-01; 2025-01-09: verify the announcement date from a reliable source and cite it in a comment).
- (#60) 15:45 spot: compute the spot from each of up to the three nearest expiries with at least 7 calendar days to expiry and take the median; for expiries crossing an ex-date, add the present value of the dividend estimated as the last declared (already paid) regular dividend as of day t, not the future realized amount.
- (#63) SPY margin 15% (broad-based ETF), others 20%; exchange/OCC/ORF fees per contract per leg (config, default $0.10) on entry and on any buy-back; README documents the remaining conventions (short proceeds at the full T-bill rate, hedge unwind charged on physically delivered shares).

### 5. Out of scope

Retrying failed download days and rebuilding phases 2-4 on real data (next step, after merge). Tagging the pre-registration commit (done by the coordinator after merge, with the user's go-ahead).

### 6. Resume checklist

1. `cd /Users/natedemoro/Code/Options-Trading`, `git checkout fix/third-review`.
2. `uv sync`; targeted tests with `uv run pytest tests/<file>`; full offline suite at the end.
3. TDD order: #48 (crash), #47, then the skill test, then the rest.
4. Commit with `--no-verify`; update `CLAUDE.md` rows and mark `notes/findings.md` rows fixed.
