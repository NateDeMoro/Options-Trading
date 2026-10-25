# Options-Trading

Volatility-selling backtest on sector ETF options (HAR-RV forecast vs implied vol). Python 3.12 via uv (`uv sync`, `uv run ...`).

| Path | Open when... |
|---|---|
| `notes/prelimary-notes.md` | checking data-source research, known data biases, or open decisions |
| `pyproject.toml`, `uv.lock` | adding or changing dependencies (`uv add <pkg>`) |
| `.env` | never commit; holds `THETADATA_API_KEY` (read by `thetadata.ThetaClient`) |
| `.gitignore` | adding generated files; `data/` stays ignored (vendor data is not redistributable) |

Notes:
- `thetadata` imports `dotenv` without declaring it, so `python-dotenv` is an explicit dependency.
- ThetaData EOD bid/ask is the 17:15 ET NBBO (often wide or stale); use intraday quotes for fills.
