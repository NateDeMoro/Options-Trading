"""ThetaData option downloads: one 15:45 snapshot per ticker per day, cached on disk.

Open when changing what is downloaded, retry/cache behaviour, or the local filters. All vendor
calls for options live here.
"""
import datetime as dt
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from thetadata.errors import NoDataFoundError

from vrp import config
from vrp.data.calendar import TradingCalendar
from vrp.data.schema import attach_prev_volume


_FAILURES_LOCK = threading.Lock()


@dataclass
class FetchResult:
    day: dt.date
    status: str  # cached | fetched | empty | failed
    error: str = ""


def cache_path(cache_dir: Path, ticker: str, day: dt.date) -> Path:
    """Use when locating the cached raw parquet for one ticker-day."""
    return Path(cache_dir) / ticker / f"{day.year}" / f"{day.isoformat()}.parquet"


def failures_path(cache_dir: Path, ticker: str) -> Path:
    """Use when locating the per-ticker failures.csv written by fetch_day."""
    return Path(cache_dir) / ticker / "failures.csv"


def read_failures(cache_dir: Path, ticker: str) -> pd.DataFrame:
    """Use when listing days that failed to download so they can be retried."""
    p = failures_path(cache_dir, ticker)
    if not p.exists():
        return pd.DataFrame(columns=["day", "error"])
    return pd.read_csv(p)


def _record_failure(cache_dir: Path, ticker: str, day: dt.date, error: str) -> None:
    p = failures_path(cache_dir, ticker)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([{"day": day.isoformat(), "error": error}])
    with _FAILURES_LOCK:  # fetch_range runs worker threads; read-modify-write must not interleave
        old = read_failures(cache_dir, ticker)
        pd.concat([old[old["day"] != day.isoformat()], new]).to_csv(p, index=False)


class _DeadlineStub:
    """Proxy for a gRPC stub that adds a per-call deadline unless the caller set one."""

    def __init__(self, stub, seconds: float):
        self._stub = stub
        self._seconds = seconds

    def __getattr__(self, name):
        method = getattr(self._stub, name)
        if not callable(method):
            return method

        def call(*args, **kwargs):
            kwargs.setdefault("timeout", self._seconds)
            return method(*args, **kwargs)
        return call


def with_deadline(client, seconds: float = config.FETCH_TIMEOUT_SECONDS):
    """Use when a ThetaClient must not hang: every vendor call gets a gRPC deadline.

    thetadata's client passes no timeout, so a stalled stream blocks a worker forever. With the
    deadline, gRPC cancels the call and raises DEADLINE_EXCEEDED, which _with_retries retries.
    """
    if not isinstance(client.stub, _DeadlineStub):
        client.stub = _DeadlineStub(client.stub, seconds)
    return client


def moneyness_filter(df: pd.DataFrame, window: float = config.MONEYNESS_WINDOW) -> pd.DataFrame:
    """Use when trimming a raw chain to strikes near the money without an underlying price.

    Per expiry, the forward proxy is the strike where call and put mids are closest, using only
    quotes with a positive bid, a positive ask and ask >= bid (a zero or crossed quote would pull
    the proxy to a far strike and drop the at-the-money strikes); keep strikes within +/- window
    of it. Expiries with no valid call-put pair are dropped. (The vendor strike_range filter is
    unreliable on old data, so this runs locally.)
    """
    if df.empty:
        return df
    d = df.assign(_mid=(df["bid"] + df["ask"]) / 2, _r=df["right"].astype(str).str.upper().str[0])
    valid = (d["bid"] > 0) & (d["ask"] > 0) & (d["ask"] >= d["bid"])
    piv = d[valid].pivot_table(index=["expiration", "strike"], columns="_r", values="_mid",
                               aggfunc="first")
    if not {"C", "P"} <= set(piv.columns):
        return df.iloc[0:0]
    piv = piv.dropna(subset=["C", "P"])
    if piv.empty:
        return df.iloc[0:0]
    piv["gap"] = (piv["C"] - piv["P"]).abs()
    fwd = piv.reset_index().sort_values("gap").groupby("expiration")["strike"].first()
    f = d["expiration"].map(fwd)
    keep = ((d["strike"] >= f * (1 - window)) & (d["strike"] <= f * (1 + window))).fillna(False)
    return df[keep.to_numpy()]


def _with_retries(fn, retries: int, backoff: float, sleep):
    last = None
    for attempt in range(max(retries, 1)):
        try:
            return fn()
        except NoDataFoundError:
            raise
        except Exception as e:  # noqa: BLE001 - vendor/network errors are retried then recorded
            last = e
            if attempt < retries - 1:
                sleep(backoff * (2 ** attempt))
    raise last


def _write_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{id(df)}.tmp")
    df.to_parquet(tmp)
    tmp.replace(path)


def _prior_day_had_no_data(cache_dir: Path, ticker: str, prev: dt.date) -> bool:
    """Use to tell a prior day the vendor has no data for (its cached snapshot is an empty file)
    from one that is merely not fetched yet or failed."""
    p = cache_path(cache_dir, ticker, prev)
    return p.exists() and pd.read_parquet(p).empty


def fetch_day(client, ticker: str, day: dt.date, cal: TradingCalendar, cache_dir: Path = config.RAW_OPTIONS,
              retries: int = config.FETCH_RETRIES, backoff: float = config.FETCH_BACKOFF_SECONDS,
              sleep=time.sleep, prior_cache_dir: Path | None = None) -> FetchResult:
    """Use when you need one ticker-day of raw quotes on disk; skips if cached.

    prior_cache_dir is where the prior day's snapshot is looked up (default cache_dir); pass the real
    cache when cache_dir is a scratch directory, as the suspect-day re-fetch does.

    One option_at_time_quote call (expiration="*", one-day range, minute-boundary time) plus one
    option_history_eod call for the previous trading day's volume only. The cached frame is the
    locally filtered quotes with a prev_day_volume column. If the prior-day report is empty because
    the prior day had no data (its cached snapshot is empty), the day is cached with NaN prior-day
    volume; any other missing report is a retryable failure.
    """
    path = cache_path(cache_dir, ticker, day)
    if path.exists():
        return FetchResult(day, "cached")
    snap = cal.snapshot_time(day).strftime("%H:%M:%S")
    prev = cal.previous_trading_day(day)
    try:
        quotes = _with_retries(lambda: client.option_at_time_quote(
            symbol=ticker, start_date=day, end_date=day, time_of_day=snap, expiration="*",
            max_dte=config.MAX_DTE), retries, backoff, sleep)
    except NoDataFoundError:
        _write_atomic(pd.DataFrame(), path)
        return FetchResult(day, "empty")
    except Exception as e:  # noqa: BLE001
        _record_failure(cache_dir, ticker, day, str(e))
        return FetchResult(day, "failed", str(e))
    # Widened by the calendar gap: contracts at MAX_DTE today are further out on the prior day.
    # The local 0..MAX_DTE filter below stays the guard on what is kept.
    try:
        eod = _with_retries(lambda: client.option_history_eod(
            start_date=prev, end_date=prev, symbol=ticker, expiration="*",
            max_dte=config.MAX_DTE + (day - prev).days), retries, backoff, sleep)
    except NoDataFoundError as e:
        eod = None
        err = f"eod: {e}"
    except Exception as e:  # noqa: BLE001 - transient vendor errors: retry later
        _record_failure(cache_dir, ticker, day, f"eod: {e}")
        return FetchResult(day, "failed", f"eod: {e}")
    else:
        err = "eod: empty prior-day report"
        if not eod.empty:
            err = ""
    if err:
        # No prior-day report is permanent when the prior day itself has no data (the vendor
        # dropped it, e.g. XLF 2016-09-19 after the distribution): cache with unknown volume.
        # Otherwise it may be transient, so fail and stay retryable.
        if not _prior_day_had_no_data(prior_cache_dir or cache_dir, ticker, prev):
            _record_failure(cache_dir, ticker, day, err)
            return FetchResult(day, "failed", err)
        eod = None
    quotes = quotes.copy()
    dte = (pd.to_datetime(quotes["expiration"]) - pd.Timestamp(day)).dt.days
    quotes = quotes[(dte >= 0) & (dte <= config.MAX_DTE)]
    quotes = moneyness_filter(quotes)
    if eod is None:
        quotes = quotes.assign(prev_day_volume=float("nan"))  # unknown, not zero: never read as stale
    else:
        quotes = attach_prev_volume(quotes, eod)
    _write_atomic(quotes.reset_index(drop=True), path)
    return FetchResult(day, "fetched" if len(quotes) else "empty")


def fetch_range(client, ticker: str, start: dt.date, end: dt.date, cal: TradingCalendar,
                cache_dir: Path = config.RAW_OPTIONS, workers: int = config.FETCH_WORKERS,
                retries: int = config.FETCH_RETRIES, backoff: float = config.FETCH_BACKOFF_SECONDS,
                ) -> list:
    """Use when downloading a date range; resumable (cached days are skipped), concurrent."""
    days = cal.trading_days(start, end)

    def one(d):
        return fetch_day(client, ticker, d, cal, cache_dir, retries, backoff)

    if workers <= 1:
        return [one(d) for d in days]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, days))


def load_cached(cache_dir: Path, ticker: str, start: dt.date, end: dt.date, cal: TradingCalendar):
    """Use when reading cached raw days back as (day, frame) pairs, skipping missing days."""
    for d in cal.trading_days(start, end):
        p = cache_path(cache_dir, ticker, d)
        if p.exists():
            yield d, pd.read_parquet(p)
