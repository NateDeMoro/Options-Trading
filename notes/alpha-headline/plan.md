---
slug: alpha-headline
kind: feature
status: approved
last_updated: 2026-10-25
---

# Plan: standalone headline and alpha vs always-sell as the primary test

User decision (2026-10-25, option 2). No backtest results exist yet.

## Change spec

### 0. Target branch

Branch `feat/alpha-headline` from `main` (PR #7 merged) in `/Users/natedemoro/Code/Options-Trading`; PR against `main`. CI is disabled on GitHub: run the full offline suite locally instead. Do not touch `/Users/natedemoro/Code/Options-Trading-download` or write under `data/`; no real builds; nothing on or after `HOLDOUT_START`; never compute real results.

### 1. The pre-registered design (README "Hypothesis")

- Headline, "is the filtered strategy good on its own?": the filtered strategy (band_z, k=1) for the equal-capital XLE+XLF+XLK portfolio, pre-holdout from `PRIMARY_SAMPLE_START`: total P&L, annualized excess return over T-bills, annualized Sharpe of daily excess returns with the existing studentized one-sided test against zero, max drawdown, CVaR, mean open positions.
- Primary, "does the filter add value beyond being short volatility?": regress the filtered portfolio's daily excess returns on always-sell's daily excess returns over the same dates: r_f = alpha + beta * r_a + e. One-sided test of alpha > 0 by a block bootstrap that resamples (r_f, r_a) day pairs jointly in fixed blocks; passes if p < 0.05 with BOTH 63- and 126-trading-day blocks (same rule as before; 21 reported as sensitivity). Report annualized alpha (x252), beta, bootstrap SE (approximate), a Newey-West HAC SE as a cross-check, the residual information ratio, and the rank of the filter's alpha among the common-shift baseline draws' alphas (each baseline regressed on always-sell the same way). Secondary: the same regression per ticker and for SPY alone.
- Supporting evidence: the trade-level skill test (weighted, 63+126 rule, unchanged), always-sell vs T-bills, the filtered-minus-always Sharpe difference (descriptive, labelled a joint test of skill and exposure), deflated Sharpe on the filtered strategy, shifted-baseline ranks.
- Holdout: the headline metrics and the alpha regression computed once on the holdout, reported descriptively (sign and size, low power stated), alongside the skill test.
- README wording: describe this final design and state "The test design was finalized before any backtest results were computed." Do not add a revision narrative and do not claim it was the original plan; the history stays in `notes/findings.md`.

### 2. Code

- New `vrp/analysis/alpha.py`: OLS alpha/beta, joint day-pair block bootstrap (circular, fixed block, seeded, n_boot from config), one-sided p for alpha > 0 with the +1 correction, HAC SE, residual IR. `config.ALPHA_PASS_BLOCKS = (63, 126)` (reuse `SKILL_PASS_BLOCKS` if identical semantics), `ALPHA_SENSITIVITY_BLOCKS = (21,)`.
- Wire into `vrp/run_all.py`: `inference.csv` gains `alpha_vs_always` (primary, with `passes`), per-ticker and SPY rows, and `alpha_rank_common_shift`; a headline table for the standalone filtered metrics is written first; `evaluate_holdout` JSON headlines the standalone metrics and the alpha result, with the skill test under supporting.
- Tests: OLS matches numpy lstsq; a synthetic world where the filter is a no-skill part-time subset of always-sell gives alpha ~ 0, beta ~ the time-in-market share, and rejection near 5% across seeds at the 63/126 rule; a world with real skill gives positive alpha with sensible power; the bootstrap keeps day pairs together; pass requires both blocks.
- Also fold in two review nits: label SE/MDE/n_eff "(approximate)" in table notes (finding #70 text) and make the SE-shortfall wording consistent ("about 6-16%"); add a docstring to `skill._within`.
- `CLAUDE.md`: add `vrp/analysis/alpha.py` and note that CI is disabled (run the suite locally). `notes/findings.md`: add a row recording the alpha regression as the primary filter test and why (time-in-market confound, #50), status fixed.

### 3. Resume checklist

1. `git checkout feat/alpha-headline`; `uv sync`.
2. TDD: `tests/test_alpha.py` first.
3. Commit with `--no-verify`; full offline suite at the end.
