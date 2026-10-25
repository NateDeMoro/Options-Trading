---
issue: n/a
kind: feature
opener: user (verbal)
related_issues: []
related_prs: []
status: introduced
last_updated: 2026-10-24
---

# Similar patterns

## 1. Pattern catalogue

- **Sibling project layout** — `/Users/natedemoro/Code/prediction-market-ev-engine`: one top-level package (`pmev/` with subpackages `core`, `matching`, `execution`, `adapters`), flat `tests/test_<topic>.py` files with a `conftest.py`, `pytest.ini` setting `testpaths = tests`, integration tests named `test_<topic>_integration.py`, and a CLAUDE.md "open when" table. Good template for package and test layout; mimic it.
- **Separate adapters from core logic** — the same project isolates vendor clients in `pmev/adapters/` from pure math in `pmev/core/`. Mirror this: ThetaData and yfinance calls live only in fetch modules; everything else consumes normalized DataFrames, so tests never need the network.
- **Literature templates (no code precedent)**: HAR-RV (Corsi 2009) on log realized vol with 1/5/22-day lags; Yang-Zhang (2000) range estimator; QLIKE loss for vol forecasts (Patton 2011); Mincer-Zarnowitz regression with Newey-West errors for overlapping targets; deflated Sharpe ratio (Bailey and Lopez de Prado 2014); stationary bootstrap (Politis and Romano 1994); CBOE naked short option margin rule.

## 2. No-precedent notes

No existing backtest engine, options pricing code, or walk-forward framework in the user's repos. Design risk sits in the engine (overlapping positions, hedging, settlement, margin), so it gets a synthetic-data end-to-end test with a known answer.

## 3. Reusable helpers and fixtures

- `thetadata.ThetaClient` (installed) — authenticated client, pandas output.
- Synthetic fixtures to build: a GBM price path with known vol and a matching Black-Scholes option chain with chosen IV; used across phases 2-4 tests.
