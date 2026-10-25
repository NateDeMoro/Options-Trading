"""Trading-signal variants from IV, the HAR forecast and the forecast-error band.

Open when changing the signal definitions or the sell rule. Missing inputs give no trade.
Pre-registered primary signal: band_z at threshold k = 1.
"""
import math

import pandas as pd

from vrp import config
from vrp.data.calendar import TradingCalendar

VARIANTS = ["spread", "ratio", "band_z", "premium_z"]


def compute_signals(df: pd.DataFrame, window: int = config.PREMIUM_WINDOW,
                    min_frac: float = config.PREMIUM_MIN_FRAC,
                    calendar: TradingCalendar | None = None) -> pd.DataFrame:
    """Use when you need every signal variant per ticker per day.

    df columns: date, ticker, iv (30-day ATM IV), forecast (HAR vol), band (forecast-error band).
    Adds spread (iv - forecast), ratio (iv / forecast), band_z (spread / band) and premium_z
    ((spread - trailing `window`-day median of spread) / band). The median runs over the trading
    calendar (a missing day is a NaN slot, not a skipped row) and needs at least `min_frac` of the
    window filled, so one gap does not blank the next year but sparse history gives NaN.
    `calendar` defaults to weekdays only; pass the holiday-aware TradingCalendar in production.
    """
    out = df.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    out["date"] = pd.DatetimeIndex(out["date"]).tz_localize(None).normalize()
    if out.duplicated(["ticker", "date"]).any():
        raise ValueError("compute_signals needs one row per (ticker, date)")
    out["spread"] = out["iv"] - out["forecast"]
    out["ratio"] = out["iv"] / out["forecast"]
    band = out["band"].where(out["band"] > 0)
    out["band_z"] = out["spread"] / band
    cal = calendar or TradingCalendar(set(), {})
    min_periods = max(1, math.ceil(min_frac * window))
    med = pd.Series(index=out.index, dtype=float)
    for _, g in out.groupby("ticker"):
        days = pd.DatetimeIndex(cal.trading_days(g["date"].min().date(), g["date"].max().date()))
        s = pd.Series(g["spread"].to_numpy(), index=pd.DatetimeIndex(g["date"])).reindex(days)
        m = s.rolling(window, min_periods=min_periods).median()
        med[g.index] = m.reindex(pd.DatetimeIndex(g["date"])).to_numpy()
    out["premium_z"] = (out["spread"] - med) / band
    return out


def sell_flag(values: pd.Series, threshold: float) -> pd.Series:
    """Use when turning a signal into a sell decision: strictly above the threshold; NaN is False."""
    return (values > threshold).fillna(False).astype(bool) & values.notna()
