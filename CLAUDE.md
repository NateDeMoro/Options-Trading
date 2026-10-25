# Options-Trading

Volatility-selling backtest on sector ETF options (HAR-RV forecast vs implied vol). Python 3.12 via uv (`uv sync`, `uv run ...`).

| Path | Open when... |
|---|---|
| `notes/prelimary-notes.md` | checking data-source research, known data biases, or open decisions |
| `notes/vol-selling-backtest/plan.md` | implementing any phase; the four-phase plan and its tests |
| `notes/vol-selling-backtest/{understanding,existing-structure,similar-patterns}.md` | needing the goal, data facts, or layout templates behind the plan |
| `pyproject.toml`, `uv.lock` | adding or changing dependencies (`uv add <pkg>`) |
| `.env` | never commit; holds `THETADATA_API_KEY` (read by `thetadata.ThetaClient`) |
| `.gitignore` | adding generated files; `data/` stays ignored (vendor data is not redistributable) |

Notes:
- Notes root for /write-plan and /review-plan: `notes/` in this repo.
- `thetadata` imports `dotenv` without declaring it, so `python-dotenv` is an explicit dependency.
- ThetaData EOD bid/ask is the 17:15 ET NBBO (often wide or stale); use intraday quotes for fills.
