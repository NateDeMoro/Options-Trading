---
slug: parallel-backtests
kind: refactor
status: approved
last_updated: 2026-10-26
---

# Plan: parallel backtest replays with progress output

The full pre-holdout run spent 11 hours on one core in the primary stage (about 370 single-ticker
replays of 25-60 s each, SPY slowest) with no progress output. User approved stopping it and adding
progress output plus parallel replays.

## Change spec

### 0. Target branch
`perf/parallel-backtests` from `main` in `/Users/natedemoro/Code/Options-Trading`; PR against `main`.
CI is disabled: run the full offline suite locally. Do not touch `/Users/natedemoro/Code/Options-Trading-download`;
do not write under `data/`; no real full runs; nothing on or after `HOLDOUT_START`.

### 1. Behaviour preserved (hard requirement)
Results must be bit-identical to the serial path: same daily rows, positions and skips, same order
after sorting, same params labels. A test runs a synthetic build serially and in parallel and asserts
frame equality.

### 2. Changes
- `vrp/backtest/build.py`: run the independent (strategy run, ticker) engine replays in a process pool.
  Order of dependence: always-sell and filtered first (the shifted baselines need the filter's entry
  days and always-sell's enterable days), then all baseline replays in parallel. Workers load the
  inputs once per worker (initializer) rather than pickling chains per job; reuse one pool across
  calls with the same inputs (the sweep calls build.run 25 times). `config.BACKTEST_WORKERS`
  (default 5, sized for 16 GB RAM at ~1.5 GB per worker; `0` or `1` = serial in-process, used by
  tests by default). CLI flag `--workers` on `vrp.backtest.build` and `vrp.run_all`.
- Progress: one line per finished replay to stderr and appended to `data/results/progress.log`
  (strategy, params label, ticker, seconds, done/total for the current build.run, elapsed, rough ETA),
  plus a line when each sweep spec starts and finishes ("spec i/25"). Keep it quiet in tests (log
  only when a flag/config is set or when running the CLI).
- Docs: CLAUDE.md row for build/run_all mentions `--workers` and `progress.log`; notes/findings.md
  row #84 (serial single-core run took 11+ hours with no progress output; fixed by parallel replays
  and progress logging), status fixed.

### 3. Tests
- Serial vs parallel (2 workers) equality on the synthetic build, including shifted baselines.
- Progress lines are emitted with done/total counts.
- Full offline suite passes.
