"""Hand-built raw ThetaData-shaped frames for offline tests."""
import datetime as dt

import numpy as np
import pandas as pd

RAW_QUOTE_COLUMNS = [
    "symbol", "expiration", "strike", "right", "timestamp", "bid_size", "bid_exchange",
    "bid", "bid_condition", "ask_size", "ask_exchange", "ask", "ask_condition",
]


def raw_quote_row(symbol="XLE", expiration="2020-01-17", strike=50.0, right="CALL",
                  timestamp="2020-01-02 15:44:30-05:00", bid=1.0, ask=1.1,
                  bid_size=10, ask_size=12):
    return {
        "symbol": symbol, "expiration": expiration, "strike": strike, "right": right,
        "timestamp": pd.Timestamp(timestamp), "bid_size": bid_size, "bid_exchange": 1,
        "bid": bid, "bid_condition": 50, "ask_size": ask_size, "ask_exchange": 1,
        "ask": ask, "ask_condition": 50,
    }


def raw_quotes(rows):
    return pd.DataFrame(rows, columns=RAW_QUOTE_COLUMNS)


def raw_eod(rows):
    """rows: (expiration, strike, right, volume)."""
    return pd.DataFrame(rows, columns=["expiration", "strike", "right", "volume"])


def parity_chain(date="2020-01-02", ticker="XLE", expiration="2020-01-17", forward=50.0,
                 strikes=(46.0, 48.0, 50.0, 52.0, 54.0), half_spread=0.05, offsets=None):
    """Canonical-shaped chain with zero rates where C - P = F - K at every strike.

    offsets: {strike: shift} added to the call mid and ask/bid to break parity at one strike.
    """
    offsets = offsets or {}
    d = pd.Timestamp(date)
    dte = (pd.Timestamp(expiration) - d).days
    rows = []
    for k in strikes:
        put_mid = 1.0 + max(k - forward, 0.0)
        call_mid = put_mid + forward - k + offsets.get(k, 0.0)
        for right, mid in (("C", call_mid), ("P", put_mid)):
            rows.append({
                "date": d, "ticker": ticker, "symbol": ticker,
                "expiration": pd.Timestamp(expiration), "strike": k, "right": right,
                "bid": mid - half_spread, "ask": mid + half_spread, "mid": mid,
                "bid_size": 10, "ask_size": 10, "prev_day_volume": 100.0,
                "quote_time": d + pd.Timedelta(hours=15, minutes=44), "dte": dte,
            })
    return pd.DataFrame(rows)


def underlying_series(n=10, start="2020-01-02"):
    idx = pd.bdate_range(start, periods=n)
    base = 50 + np.arange(n) * 0.1
    return pd.DataFrame({
        "open": base, "high": base + 0.5, "low": base - 0.5, "close": base + 0.1,
        "dividends": 0.0, "splits": 0.0,
    }, index=idx)
