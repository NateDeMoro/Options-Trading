---
issue: n/a
kind: feature
opener: user (verbal)
status: proposed (not implemented, not yet in README)
last_updated: 2026-10-25
---

# Secondary hypothesis: z-proportional sizing

## Question

Does sizing each trade by the strength of the signal beat always-sell? If the gap between implied
vol and the HAR forecast is wider relative to the forecast's usual error, the edge should be larger,
so the position should be larger.

## Strategy

- Enters on the same days always-sell would (every day with a defined signal).
- Notional per entry = base notional (capital / 21) x min(max(band_z, 0), cap).
- Fixed scale set before results: z = 1 gives 1x base notional. Cap about 3x. z <= 0 opens nothing.
- No rescaling to match always-sell's average size (that would need the full sample's z-scores, a
  mild look-ahead). Exposure differences are absorbed by beta and checked with vol-matched metrics.

## Test

- Same alpha regression as the primary: daily excess returns of the z-sized portfolio on
  always-sell's (`vrp/analysis/alpha.py`), joint day-pair block bootstrap, one-sided alpha > 0,
  passes only at both the 63- and 126-day blocks; 21-day block as sensitivity.
- Labelled secondary: it never changes the primary pass rule.
- Also reported: vol-matched metrics (`vm_*`), crisis-window drawdowns and model-mark share, peak
  margin as a share of capital.

## Why this form

- A cutoff version (always-sell plus bigger trades when z > 1) is always-sell plus a scaled copy of
  the filtered strategy, so its alpha is the filter's alpha scaled. It would add nothing.
- Continuous sizing uses the signal's strength, not just whether it clears 1. It is the trading
  counterpart of the trade-level skill test (`vrp/analysis/skill.py`): a real positive skill slope
  should show up as alpha here.

## Risks

- High z tends to come with high IV and stressed markets, so the strategy is most exposed when
  crashes are likeliest. Judge on vol-matched and crisis-window numbers, not raw Sharpe.
- Crowded high-z days can push peak margin toward capital; the cap matters.
- The opposite of the existing `inv_iv` robustness sizing, which shrinks trades when IV is high.

## Open decisions (before implementation)

- Exact cap (3x proposed).
- Whether it counts as a deflated-Sharpe trial. Proposed: yes, as one added trial, since it is a
  different use of the signal rather than an execution variant like fill or cost level.
- Pre-registration: must be written into the README hypothesis and `vrp/config.py` before any
  real-data run, or it is post hoc.
- Likely hook: `EngineParams.sizing` in `vrp/backtest/engine.py` (currently `fixed` | `inv_iv`).
- Work on a new branch from main, separate from feat/monthly-baselines.
