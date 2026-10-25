"""Phase 2 entry point: IV30, walk-forward HAR forecasts and the forecast evaluation table.

Run: uv run python -m vrp.vol.build [--tickers XLE SPY]
Open when changing the on-disk outputs (data/processed/forecasts.parquet, iv30.parquet,
data/results/forecast_eval.csv) or the CLI. Only dates before HOLDOUT_START are read or written.
"""
import argparse
import warnings
from pathlib import Path

import pandas as pd

from vrp import config
from vrp.data.calendar import TradingCalendar
from vrp.data.fetch_underlying import read_cached, spot_dividends
from vrp.vol import evaluate, implied, walkforward


def rate_series(rates: pd.DataFrame) -> pd.Series:
    """Use when you need the continuous rate as a date-sorted series."""
    r = rates["rate"].copy()
    r.index = pd.to_datetime(r.index)
    return r.sort_index()


def load_rates(path) -> pd.Series:
    """Use when reading the phase 1 rate file; raises if it is missing."""
    if not Path(path).exists():
        raise FileNotFoundError(f"rates file {path} not found; run phase 1 to fetch the T-bill rate")
    return rate_series(pd.read_parquet(path))


def load_calendar(cache_dir=config.RAW_CALENDAR) -> TradingCalendar:
    """Use for the holiday-aware calendar of the IV30 interpolation; weekdays only (with a
    warning) when phase 1 has not cached one, as in offline tests."""
    try:
        return TradingCalendar.from_cache(cache_dir)
    except FileNotFoundError:
        warnings.warn(f"no cached calendar in {cache_dir}; IV30 time uses weekdays without holidays")
        return TradingCalendar(set(), {})


def build_iv30(chain: pd.DataFrame, rates: pd.Series, dividends: pd.Series | None = None,
               calendar: TradingCalendar | None = None) -> pd.DataFrame:
    """Use when turning one ticker's flagged chain into daily 30-day ATM IV and the 15:45 spot."""
    rows = []
    for date, day in chain.groupby("date"):
        r = rates.reindex([date], method="ffill").iloc[0] if len(rates) else float("nan")
        if pd.isna(r):
            raise ValueError(f"no risk-free rate on or before {pd.Timestamp(date).date()}; "
                             "run phase 1 (fetch_rates) so the rates file covers the chain dates")
        r = float(r)
        rows.append({"date": date, **implied.iv30_for_day(day, date, r, dividends, calendar)})
    return pd.DataFrame(rows, columns=["date", "iv30", "spot", "n_expiries"])


def build_forecasts(ohlc: pd.DataFrame, spot: pd.Series, holdout=config.HOLDOUT_START
                    ) -> pd.DataFrame:
    """Use when you need walk-forward forecasts from OHLC and 15:45 spots truncated before the holdout."""
    ohlc = ohlc[ohlc.index < pd.Timestamp(holdout)]
    return walkforward.walk_forward(ohlc, spot[spot.index < pd.Timestamp(holdout)]).forecasts


def run(tickers=config.TICKERS, holdout=config.HOLDOUT_START, chains_dir=config.CHAINS,
        underlying_dir=config.RAW_UNDERLYING, rates_path=config.RAW_RATES,
        forecasts_path=config.FORECASTS, iv30_path=config.IV30,
        eval_path=config.FORECAST_EVAL, calendar: TradingCalendar | None = None) -> pd.DataFrame:
    """Use when running phase 2 end to end from the on-disk phase 1 outputs; returns the eval table."""
    rates = None  # loaded on the first chain; a missing file is an error only when IV needs it
    fc_frames, iv_frames = [], []
    for t in tickers:
        ohlc = read_cached(Path(underlying_dir) / f"{t}.parquet")  # as-traded dividends
        spot = pd.Series(dtype=float)  # no chain, no 15:45 spot, no forecast
        chain_path = Path(chains_dir) / f"{t}.parquet"
        if chain_path.exists():
            if rates is None:
                rates = load_rates(rates_path)
            calendar = calendar or load_calendar()
            chain = pd.read_parquet(chain_path, filters=[("date", "<", pd.Timestamp(holdout))])
            # Only the dividend schedule may extend past the holdout (distribution calendars are
            # published in advance); no post-holdout price row feeds any output.
            divs = (spot_dividends(ohlc["dividends"][ohlc["dividends"] > 0], t)  # OCC-adjusted ones out
                    if "dividends" in ohlc else None)
            iv = build_iv30(chain, rates, divs, calendar).assign(ticker=t)
            iv_frames.append(iv)
            spot = iv.set_index(pd.DatetimeIndex(iv["date"]))["spot"]
        fc = build_forecasts(ohlc, spot, holdout)  # prices are cut at the holdout inside
        fc.index.name = "date"
        fc_frames.append(fc.reset_index().assign(ticker=t))
    forecasts = pd.concat(fc_frames, ignore_index=True)
    iv30 = (pd.concat(iv_frames, ignore_index=True) if iv_frames
            else pd.DataFrame(columns=["date", "iv30", "spot", "n_expiries", "ticker"]))
    for df, path in ((forecasts, forecasts_path), (iv30, iv30_path)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
    merged = forecasts.merge(iv30[["date", "ticker", "iv30"]], on=["date", "ticker"], how="left")
    merged = merged.rename(columns={"realized_fwd": "realized", "har_forecast": "har",
                                    "rv_trailing": "rv21"})
    table = evaluate.evaluate_forecasts(merged, holdout)
    Path(eval_path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(eval_path, index=False)
    return table


def main(argv=None) -> None:
    """Use when running phase 2 from the command line."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tickers", nargs="+", default=config.TICKERS)
    args = ap.parse_args(argv)
    print(run(args.tickers).to_string(index=False))


if __name__ == "__main__":
    main()
