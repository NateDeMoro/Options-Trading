"""Seeded GBM paths and a Black-Scholes chain generator shared by phase 2-4 tests."""
import math

import numpy as np
import pandas as pd
from scipy.stats import norm

CHAIN_FLAGS = ["flag_zero", "flag_crossed", "flag_wide", "flag_stale", "flag_parity",
               "flag_nonstandard", "flag_any"]


def gbm_ohlc(n=1500, vol=0.2, seed=0, start="2010-01-04", s0=100.0, steps=20, mu=0.0):
    """Daily OHLC from a GBM with `steps` intraday substeps; open == previous close."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / (252 * steps)
    inc = rng.normal((mu - 0.5 * vol ** 2) * dt, vol * math.sqrt(dt), size=(n, steps))
    path = s0 * np.exp(np.cumsum(inc.ravel())).reshape(n, steps)
    close = path[:, -1]
    open_ = np.concatenate([[s0], close[:-1]])
    high = np.maximum(path.max(axis=1), open_)
    low = np.minimum(path.min(axis=1), open_)
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


def bs_price(F, K, T, sigma, r, right):
    d1 = (math.log(F / K) + 0.5 * sigma ** 2 * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    disc = math.exp(-r * T)
    if right == "C":
        return disc * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return disc * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def bs_chain(date, spot, iv, dtes, strikes, r=0.0, dividends=(), half_spread=0.0, ticker="XLE",
             iv_fn=None):
    """Canonical-schema chain priced by Black-Scholes at the implied forward.

    dividends: iterable of (days_from_date, amount); the forward is (S - PV(divs)) * exp(rT).
    iv_fn(K, F, T) overrides the flat `iv` for skew tests.
    """
    date = pd.Timestamp(date)
    rows = []
    for dte in dtes:
        T = dte / 365
        pv = sum(a * math.exp(-r * d / 365) for d, a in dividends if d <= dte)
        F = (spot - pv) * math.exp(r * T)
        for K in strikes:
            sig = iv_fn(K, F, T) if iv_fn else iv
            for right in ("C", "P"):
                mid = bs_price(F, K, T, sig, r, right)
                rows.append({
                    "date": date, "ticker": ticker,
                    "expiration": date + pd.Timedelta(days=int(dte)), "strike": float(K),
                    "right": right, "bid": max(mid - half_spread, 0.0), "ask": mid + half_spread,
                    "mid": mid, "bid_size": 10, "ask_size": 10, "prev_day_volume": 100.0,
                    "quote_time": date + pd.Timedelta(hours=15, minutes=45), "dte": int(dte),
                    "symbol": ticker, **{f: False for f in CHAIN_FLAGS},
                })
    out = pd.DataFrame(rows)
    out["date"] = out["date"].astype("datetime64[ns]")
    out["expiration"] = out["expiration"].astype("datetime64[ns]")
    return out


def friday_dtes(date, lo=1, hi=47):
    """Calendar days from `date` to each Friday expiry in [lo, hi] (Fridays are trading days)."""
    d = pd.Timestamp(date)
    return [k for k in range(lo, hi + 1) if (d + pd.Timedelta(days=k)).weekday() == 4]


def chains_for_path(ohlc, iv, r=0.0, half_spread=0.0, ticker="XLE", dividends=None, iv_fn_factory=None,
                    lo=1, hi=47, width=0.08, step=2.0):
    """One canonical chain per day of an OHLC path, priced at that day's close (the 15:45 spot).

    Friday expiries only; strikes on a `step` grid within +/- `width` of spot so a strike persists
    across days. dividends: list of (ex_date, amount) known to the chain on days before the ex-date.
    iv_fn_factory(date) -> iv_fn(K, F, T) for per-expiry IV (None means flat `iv`).
    """
    frames = []
    for date, row in ohlc.iterrows():
        s = float(row["close"])
        strikes = np.arange(math.ceil(s * (1 - width) / step) * step, s * (1 + width) + 1e-9, step)
        divs = [((pd.Timestamp(ex) - date).days, a) for ex, a in (dividends or [])
                if pd.Timestamp(ex) > date]
        frames.append(bs_chain(date, s, iv, friday_dtes(date, lo, hi), strikes, r=r, dividends=divs,
                               half_spread=half_spread, ticker=ticker,
                               iv_fn=iv_fn_factory(date) if iv_fn_factory else None))
    return pd.concat(frames, ignore_index=True)


def flat_ohlc(n=60, price=100.0, start="2020-01-06"):
    """A constant-price OHLC frame (zero realized vol) with the columns the engine reads."""
    idx = pd.bdate_range(start, periods=n)
    df = pd.DataFrame({"open": price, "high": price, "low": price, "close": price}, index=idx)
    return df.assign(dividends=0.0, splits=0.0, close_traded=df["close"])
