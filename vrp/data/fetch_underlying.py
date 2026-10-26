"""Daily OHLC, dividends and splits from yfinance, cached per ticker.

Open when you need underlying prices for realized vol, settlement or dividend checks, or the
corporate-action dates (splits column). `dividends` is as traded (like `close_traded`);
`dividends_adj` is yfinance's split-adjusted amount (like `close`, for total-return vol).
Stooq (https://stooq.com/q/d/l/?s=<ticker>.us&i=d) is the documented fallback if yfinance fails.
"""
from pathlib import Path

import pandas as pd

from vrp import config


def restore_as_traded(df: pd.DataFrame) -> pd.DataFrame:
    """Use when you need the actual as-traded close for settlement.

    yfinance OHLC and dividends are split-adjusted retroactively; multiplying each day's close and
    dividend by the product of split ratios from later dates gives what actually printed. The
    original dividends are kept as `dividends_adj`. No-op without splits.
    """
    out = df.copy()
    splits = out["splits"].replace(0, 1.0).fillna(1.0)
    later = splits[::-1].cumprod()[::-1].shift(-1).fillna(1.0)  # product of splits strictly after
    out["close_traded"] = out["close"] * later
    out["dividends_adj"] = out["dividends"]
    out["dividends"] = out["dividends_adj"] * later
    return out


def normalize_cached(df: pd.DataFrame) -> pd.DataFrame:
    """Use when reading a cached frame: caches written before dividends were restored are migrated.

    A frame without `dividends_adj` holds split-adjusted dividends; they are restored to as-traded
    (idempotent: a migrated frame is returned unchanged). Never rewrites the cache file.
    """
    return df if "dividends_adj" in df.columns else restore_as_traded(df)


def read_cached(path) -> pd.DataFrame:
    """Use when reading one ticker's underlying parquet outside fetch_underlying (phases 2-3)."""
    df = normalize_cached(pd.read_parquet(path))
    df.index = pd.to_datetime(df.index)
    return df


def occ_adjusted_dates(ticker: str | None) -> pd.DatetimeIndex:
    """Use for the ex-dates of the ticker's OCC-adjusted distributions (config.OCC_ADJUSTED_ACTIONS)."""
    acts = config.OCC_ADJUSTED_ACTIONS.get(ticker, []) if ticker else []
    return pd.DatetimeIndex([pd.Timestamp(a["ex_date"]) for a in acts])


def corporate_action_dates(df: pd.DataFrame, ticker: str | None = None) -> pd.DatetimeIndex:
    """Use for the dates of splits and distributions after which old option contracts do not continue.

    Options on the old contract stop trading across these (XLE/XLK 2:1 on 2025-12-05, XLF's
    2016-09-19 XLRE distribution recorded as 1.231), plus the ticker's OCC-adjusted distributions
    from config (XLE 2019-12-30, where yfinance shows only a dividend).
    """
    s = df["splits"].fillna(0.0) if "splits" in df else pd.Series(0.0, index=df.index)
    found = pd.DatetimeIndex(df.index[(s != 0) & (s != 1.0)])
    return found.union(occ_adjusted_dates(ticker))


def spot_dividends(dividends: pd.Series, ticker: str | None) -> pd.Series:
    """Use for the dividends to add back when backing the spot out of a forward.

    Drops the ticker's OCC-adjusted distributions: the strikes were cut instead, so option prices
    do not embed them. (The hedge still receives them as cash; use the full series for that.)
    """
    skip = occ_adjusted_dates(ticker)
    return dividends[~dividends.index.isin(skip)] if len(skip) else dividends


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
        return normalize_cached(pd.read_parquet(path))
    df = restore_as_traded(downloader(ticker))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df
