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


def strike_adjustment_dates(chain: pd.DataFrame, min_strikes: int = 3) -> pd.DataFrame:
    """Use to surface unknown OCC strike adjustments in a canonical chain (diagnostic, read-only).

    Flags (date, expiration) where an expiry quoted on two consecutive snapshot days has no strike
    in common between them (every existing strike moved, as when the OCC cuts strikes for a
    special distribution). Compare the flagged dates with config.OCC_ADJUSTED_ACTIONS and splits;
    anything unexplained is a corporate action the pipeline does not know about.
    """
    rows = []
    days = sorted(chain["date"].unique())
    by = {d: g.groupby("expiration")["strike"].agg(lambda x: set(x.unique())) for d, g in chain.groupby("date")}
    for prev, cur in zip(days[:-1], days[1:]):
        for exp in by[prev].index.intersection(by[cur].index):
            a, b = by[prev][exp], by[cur][exp]
            if len(a) >= min_strikes and len(b) >= min_strikes and not (a & b):
                rows.append({"date": pd.Timestamp(cur), "expiration": pd.Timestamp(exp),
                             "n_before": len(a), "n_after": len(b)})
    return pd.DataFrame(rows, columns=["date", "expiration", "n_before", "n_after"])


def unexplained_strike_adjustments(chain: pd.DataFrame, ticker: str, ohlc: pd.DataFrame) -> pd.DataFrame:
    """Use to list strike-adjustment flags on dates that are neither a split/distribution in the
    underlying's splits column nor in config.OCC_ADJUSTED_ACTIONS."""
    from vrp.data.fetch_underlying import corporate_action_dates
    flagged = strike_adjustment_dates(chain)
    known = corporate_action_dates(ohlc, ticker)
    return flagged[~flagged["date"].isin(known)].reset_index(drop=True)
