---
issue: n/a
kind: feature
opener: user (verbal)
related_issues: []
related_prs: []
status: introduced
last_updated: 2026-10-24
last_explored: 2026-10-24
---

# Existing structure

## 1. Surface stack

Greenfield. The repo `/Users/natedemoro/Code/Options-Trading` (private remote `NateDeMoro/Options-Trading`, branch `main`, one commit) contains:
- `pyproject.toml` — uv project `options-trading`, Python >= 3.12, dependencies `thetadata` 1.0.15 and `python-dotenv` (the library imports `dotenv` without declaring it).
- `.python-version` — 3.12. `uv.lock` committed.
- `.gitignore` — `.env`, `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.DS_Store`, `data/`.
- `.env` (ignored) — `THETADATA_API_KEY`, discovered automatically by `ThetaClient()`.
- `CLAUDE.md` — file index. `notes/prelimary-notes.md` — data research and biases.

No package, tests, CI, or scripts yet.

## 2. Data model (external sources, verified 2026-10-24)

- ThetaData Python client `thetadata.ThetaClient(dataframe_type="pandas")`, no terminal needed.
  - `option_history_eod(symbol, expiration="*", start_date, end_date, max_dte, strike_range)` returns per contract: symbol, expiration, strike, right (CALL/PUT), created, last_trade, open, high, low, close, volume, count, bid_size, bid_exchange, bid, bid_condition, ask_size, ask_exchange, ask, ask_condition. Bid/ask is the NBBO at 17:15 ET report time; observed very wide (XLE 87.5 call 0.45/3.25 on 2024-03-22 expiry). Use for volume only.
  - `option_history_quote(symbol, expiration, interval="1s", date, strike="*", right="both", start_time, end_time, max_dte, strike_range, start_date, end_date)` — intraday NBBO; supports a 15:45 snapshot via interval and time window. Primary source of fills.
  - Coverage confirmed for XLE on 2016-01-04, 2018-02-05, 2020-03-16. `strike_range` appears not to filter on 2016 data.
  - Stock endpoints denied (stock side is FREE tier).
- Underlying daily OHLC and dividends: free source (yfinance or Stooq), 1998-12 onward for sector SPDRs. Needed for range-based RV and for expiry settlement and early-exercise checks.
- Risk-free rate: FRED 3-month T-bill (DTB3), free CSV.

## 3. Async neighbours

None. Downloads are batch scripts with an on-disk cache under `data/` (ignored).

## 4. Cross-cutting concerns

- Secrets: API key only in `.env`.
- Licensing: vendor data not redistributable; repo publishes code, derived metrics, and figures only.
- Look-ahead: every computation on day t may use only data dated <= t (and HAR targets whose window has closed).

## 5. Existing tests

None.

## 6. Conventions

- uv for everything (`uv add`, `uv run`). Python 3.12.
- Keep `CLAUDE.md` a short "open when" table; update it after changes.
- Plans in prose; functions get "use when..." docstrings; no emojis.
