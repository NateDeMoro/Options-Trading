"""Daily OHLC, dividends and splits from yfinance, cached per ticker.

Open when you need underlying prices for realized vol, settlement or dividend checks.
Stooq (https://stooq.com/q/d/l/?s=<ticker>.us&i=d) is the documented fallback if yfinance fails.
"""
from pathlib import Path

import pandas as pd

from vrp import config


def restore_as_traded(df: pd.DataFrame) -> pd.DataFrame:
    """Use when you need the actual as-traded close for settlement.

    yfinance OHLC is split-adjusted retroactively; multiplying each day's close by the product of
    split ratios from later dates gives the price that actually printed. No-op without splits.
    """
    out = df.copy()
    splits = out["splits"].replace(0, 1.0).fillna(1.0)
    later = splits[::-1].cumprod()[::-1].shift(-1).fillna(1.0)  # product of splits strictly after
    out["close_traded"] = out["close"] * later
    return out


def _download(ticker: str) -> pd.DataFrame:
    import yfinance as yf
    h = yf.Ticker(ticker).history(period="max", auto_adjust=False, actions=True)
    h.index = pd.to_datetime(h.index).tz_localize(None).normalize()
    return pd.DataFrame({
        "open": h["Open"], "high": h["High"], "low": h["Low"], "close": h["Close"],
        "dividends": h["Dividends"], "splits": h["Stock Splits"],
    })


def fetch_underlying(ticker: str, cache_dir: Path = config.RAW_UNDERLYING, downloader=_download
                     ) -> pd.DataFrame:
    """Use when you need a ticker's daily history; downloads once then reads the cache."""
    path = Path(cache_dir) / f"{ticker}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df = restore_as_traded(downloader(ticker))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df
