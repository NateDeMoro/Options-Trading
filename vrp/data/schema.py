"""Canonical option-chain table and the converter from raw ThetaData frames.

Open when changing the chain contract used by phases 2-4, or mapping a new vendor column.
Changing CANONICAL_COLUMNS requires updating tests/test_schema.py.
"""
import pandas as pd

CANONICAL_COLUMNS = [
    "date", "ticker", "expiration", "strike", "right", "bid", "ask", "mid",
    "bid_size", "ask_size", "prev_day_volume", "quote_time", "dte",
]
# Extra trailing column used by the non-standard-contract check in quality.py.
EXTRA_COLUMNS = ["symbol"]
REQUIRED_RAW = ["expiration", "strike", "right", "timestamp", "bid", "ask", "bid_size", "ask_size"]
_CONTRACT = ["expiration", "strike", "right"]


def _norm_right(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.upper().str[0]


def attach_prev_volume(quotes: pd.DataFrame, prev_eod: pd.DataFrame) -> pd.DataFrame:
    """Use when merging the previous trading day's end-of-day volume onto day t quotes.

    Day t's own end-of-day report is generated at 17:15, after the 15:45 decision, so only the
    prior day's volume is usable. Contracts absent from a non-empty prior report get NaN (not zero), so a vendor gap is not
    read as zero volume; the stale flag treats NaN as not stale.
    """
    eod = prev_eod[_CONTRACT + ["volume"]].copy()
    eod["right"] = _norm_right(eod["right"])
    eod["expiration"] = pd.to_datetime(eod["expiration"])
    eod = eod.groupby(_CONTRACT, as_index=False)["volume"].sum()
    q = quotes.drop(columns=["prev_day_volume"], errors="ignore").copy()
    q["_right"] = _norm_right(q["right"])
    q["_exp"] = pd.to_datetime(q["expiration"])
    merged = q.merge(
        eod.rename(columns={"right": "_right", "expiration": "_exp", "volume": "prev_day_volume"}),
        on=["_exp", "strike", "_right"], how="left",
    )
    return merged.drop(columns=["_right", "_exp"])


def normalize_thetadata(raw: pd.DataFrame, ticker: str, date, prev_eod: pd.DataFrame | None = None
                        ) -> pd.DataFrame:
    """Use when turning a raw option_at_time_quote frame for one day into the canonical chain.

    prev_eod (optional) is the previous trading day's option_history_eod frame; if omitted the
    raw frame may already carry a prev_day_volume column, else volume is left missing.
    """
    missing = [c for c in REQUIRED_RAW if c not in raw.columns]
    if missing:
        raise ValueError(f"raw frame missing required columns: {missing}")
    df = raw.copy()
    if prev_eod is not None:
        df = attach_prev_volume(df, prev_eod)
    if "prev_day_volume" not in df.columns:
        df["prev_day_volume"] = float("nan")
    if "symbol" not in df.columns:
        df["symbol"] = ticker
    date = pd.Timestamp(date).normalize()
    out = pd.DataFrame({
        "date": date,
        "ticker": ticker,
        "expiration": pd.to_datetime(df["expiration"]).astype("datetime64[ns]"),
        "strike": df["strike"].astype(float),
        "right": _norm_right(df["right"]),
        "bid": df["bid"].astype(float),
        "ask": df["ask"].astype(float),
        "bid_size": df["bid_size"],
        "ask_size": df["ask_size"],
        "prev_day_volume": df["prev_day_volume"],
        "quote_time": pd.to_datetime(df["timestamp"]),
        "symbol": df["symbol"].astype(str),
    })
    out["date"] = out["date"].astype("datetime64[ns]")
    out["mid"] = (out["bid"] + out["ask"]) / 2
    out["dte"] = (out["expiration"] - out["date"]).dt.days.astype("int64")
    return out[CANONICAL_COLUMNS + EXTRA_COLUMNS].reset_index(drop=True)
