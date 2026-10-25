"""FRED 3-month T-bill (DTB3) as a continuously compounded risk-free rate, cached.

Open when you need the rate for discounting in parity checks or Black-Scholes.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from vrp import config

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
BILL_DAYS = 91


def discount_to_continuous(discount_pct: pd.Series) -> pd.Series:
    """Use when converting a discount-basis bill quote (percent) to a continuous rate."""
    price = 1 - discount_pct / 100 * BILL_DAYS / 360
    return -np.log(price) / (BILL_DAYS / 365)


def clean_fred(raw: pd.DataFrame) -> pd.DataFrame:
    """Use when turning a raw FRED CSV frame into a dated frame with dtb3 (pct) and rate."""
    date_col = "observation_date" if "observation_date" in raw.columns else "DATE"
    df = pd.DataFrame({
        "date": pd.to_datetime(raw[date_col]),
        "dtb3": pd.to_numeric(raw["DTB3"], errors="coerce"),  # "." becomes NaN
    }).set_index("date").sort_index()
    df["dtb3"] = df["dtb3"].ffill()
    df = df.dropna()
    df["rate"] = discount_to_continuous(df["dtb3"])
    return df


def _download() -> pd.DataFrame:
    return pd.read_csv(FRED_URL)


def fetch_rates(path: Path = config.RAW_RATES, downloader=_download) -> pd.DataFrame:
    """Use when you need the cleaned rate series; downloads once then reads the cache."""
    path = Path(path)
    if path.exists():
        return pd.read_parquet(path)
    df = clean_fred(downloader())
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df
