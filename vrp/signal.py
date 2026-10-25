"""Trading-signal variants from IV, the HAR forecast and the forecast-error band.

Open when changing the signal definitions or the sell rule. Missing inputs give no trade.
Pre-registered primary signal: band_z at threshold k = 1.
"""
import numpy as np
import pandas as pd

from vrp import config

VARIANTS = ["spread", "ratio", "band_z", "premium_z"]


def compute_signals(df: pd.DataFrame, window: int = config.PREMIUM_WINDOW) -> pd.DataFrame:
    """Use when you need every signal variant per ticker per day.

    df columns: date, ticker, iv (30-day ATM IV), forecast (HAR vol), band (forecast-error band).
    Adds spread (iv - forecast), ratio (iv / forecast), band_z (spread / band) and premium_z
    ((spread - trailing `window`-day median of spread) / band). The trailing median needs a full
    window, so premium_z is NaN until it fills.
    """
    out = df.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    out["spread"] = out["iv"] - out["forecast"]
    out["ratio"] = out["iv"] / out["forecast"]
    band = out["band"].where(out["band"] > 0)
    out["band_z"] = out["spread"] / band
    med = out.groupby("ticker")["spread"].transform(
        lambda s: s.rolling(window, min_periods=window).median())
    out["premium_z"] = (out["spread"] - med) / band
    return out


def sell_flag(values: pd.Series, threshold: float) -> pd.Series:
    """Use when turning a signal into a sell decision: strictly above the threshold; NaN is False."""
    return (values > threshold).fillna(False).astype(bool) & values.notna()
