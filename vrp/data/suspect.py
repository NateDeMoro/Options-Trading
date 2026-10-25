"""Find (and optionally re-fetch) cached option days whose ~30-day expiry lost its at-the-money strikes.

Open when a cached ticker-day may have been trimmed around a wrong forward by the old moneyness
filter (a zero or crossed quote hijacked the forward proxy) or when re-fetching exactly those days.
`find_suspect_days` only reads the cache. `refetch_suspect_days` replaces the listed days'
cache files only after a successful re-download (needs a ThetaData client).
"""
import datetime as dt
import tempfile
from pathlib import Path

import pandas as pd

from vrp import config
from vrp.data import fetch_options, schema
from vrp.data.calendar import TradingCalendar
from vrp.vol import implied

SUSPECT_COLUMNS = ["ticker", "day", "expiration", "forward", "nearest_strike", "rel_gap", "reason"]


def find_suspect_days(cache_dir: Path, ticker: str, start: dt.date, end: dt.date,
                      cal: TradingCalendar, rates: pd.Series | None = None,
                      tol: float = 0.02) -> pd.DataFrame:
    """Use to list cached days whose entry expiry (closest to TARGET_DTE within the entry window)
    has no strike within `tol` of its implied forward, or no parity forward at all.

    Read-only. `rates` (continuous, indexed by date) discounts the parity forward; without it r = 0,
    which moves the forward by well under the 2% tolerance at these horizons.
    """
    rows = []
    for day, raw in fetch_options.load_cached(cache_dir, ticker, start, end, cal):
        if raw.empty:
            continue
        chain = schema.normalize_thetadata(raw, ticker, day)
        cand = chain[(chain["dte"] >= config.MIN_ENTRY_DTE) & (chain["dte"] <= config.MAX_ENTRY_DTE)]
        if cand.empty:
            continue
        dtes = sorted(cand["dte"].unique(), key=lambda x: (abs(x - config.TARGET_DTE), x))
        g = cand[cand["dte"] == dtes[0]]
        r = (float(rates.reindex([pd.Timestamp(day)], method="ffill").iloc[0])
             if rates is not None and len(rates) else 0.0)
        r = 0.0 if pd.isna(r) else r
        T = dtes[0] / config.DAYS_PER_YEAR
        F = implied.implied_forward(implied.usable_quotes(g), r, T)
        exp = g["expiration"].iloc[0]
        if not pd.notna(F):
            rows.append([ticker, day, exp, float("nan"), float("nan"), float("nan"), "no_forward"])
            continue
        gaps = (g["strike"] - F).abs()
        nearest = float(g.loc[gaps.idxmin(), "strike"])
        rel = float(gaps.min() / F)
        if rel > tol:
            rows.append([ticker, day, exp, float(F), nearest, rel, "no_strike_near_forward"])
    return pd.DataFrame(rows, columns=SUSPECT_COLUMNS)


def refetch_suspect_days(client, ticker: str, days, cal: TradingCalendar,
                         cache_dir: Path = config.RAW_OPTIONS, retries: int = config.FETCH_RETRIES,
                         backoff: float = config.FETCH_BACKOFF_SECONDS) -> list:
    """Use to re-download exactly the given days without ever losing a usable cached day.

    Each day is downloaded into a temporary directory next to the cache and the cached file is
    replaced only when the download succeeded ("fetched" or "empty"); on "failed" the old file is
    left in place (and the failures log untouched). Returns the FetchResult per day. Other cached
    days are untouched.
    """
    results = []
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for d in days:
        with tempfile.TemporaryDirectory(prefix=".refetch-", dir=cache_dir) as tmp:
            res = fetch_options.fetch_day(client, ticker, d, cal, Path(tmp), retries, backoff,
                                          prior_cache_dir=cache_dir)
            new = fetch_options.cache_path(tmp, ticker, d)
            if res.status in ("fetched", "empty") and new.exists():
                path = fetch_options.cache_path(cache_dir, ticker, d)
                path.parent.mkdir(parents=True, exist_ok=True)
                new.replace(path)
        results.append(res)
    return results
