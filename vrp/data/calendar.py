"""Trading calendar (holidays, early closes) from ThetaData, cached per year.

Open when you need trading days, the previous trading day, or the snapshot time for a date.
"""
import datetime as dt
from pathlib import Path

import pandas as pd

from vrp import config


def load_year(client, year: int, cache_dir: Path = config.RAW_CALENDAR) -> pd.DataFrame:
    """Use when you need one year's holiday/early-close table; fetches once, then reads cache."""
    cache_dir = Path(cache_dir)
    path = cache_dir / f"{year}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df = client.calendar_year(str(year))
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


class TradingCalendar:
    """Weekdays minus full closes; early closes carry a scheduled close time.

    `unscheduled` maps an unscheduled closure's date to its announcement date (default
    config.UNSCHEDULED_CLOSURES). `full_closes` is the historical record (what the market did);
    `known_closes(as_of)` is what could be known on a date and is what forward-looking
    day counts (IV30 time) must use.
    """

    def __init__(self, full_closes: set, early_closes: dict, unscheduled: dict | None = None):
        self.full_closes = full_closes
        self.early_closes = early_closes
        self.unscheduled = dict(config.UNSCHEDULED_CLOSURES if unscheduled is None else unscheduled)

    def known_closes(self, as_of) -> set:
        """Use for the full closes known on `as_of`: scheduled holidays always, an unscheduled
        closure (one in `full_closes` and `unscheduled`) only from its announcement date."""
        d = pd.Timestamp(as_of).date()
        return {c for c in self.full_closes if c not in self.unscheduled or self.unscheduled[c] <= d}

    @classmethod
    def from_frames(cls, frames) -> "TradingCalendar":
        """Use when building a calendar from already-loaded market-holiday frames (tests, offline)."""
        full, early = set(), {}
        for f in frames:
            for _, r in f.iterrows():
                d = pd.Timestamp(r["date"]).date()
                if r["type"] == "full_close":
                    full.add(d)
                elif r["type"] == "early_close":
                    early[d] = dt.time.fromisoformat(str(r["close"]))
        return cls(full, early)

    @classmethod
    def load(cls, client, start_year: int, end_year: int, cache_dir: Path = config.RAW_CALENDAR):
        """Use when building the calendar for a range of years from ThetaData (cached)."""
        return cls.from_frames([load_year(client, y, cache_dir) for y in range(start_year, end_year + 1)])

    @classmethod
    def from_cache(cls, cache_dir: Path = config.RAW_CALENDAR):
        """Use for the holiday-aware calendar from the phase 1 cache; raises if nothing is cached."""
        files = sorted(Path(cache_dir).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"no cached calendar in {cache_dir}; run phase 1 (vrp.data.build)")
        return cls.from_frames([pd.read_parquet(f) for f in files])

    def is_trading_day(self, d: dt.date) -> bool:
        """Use when checking whether a date is a weekday that is not a full close."""
        return d.weekday() < 5 and d not in self.full_closes

    def trading_days(self, start: dt.date, end: dt.date) -> list:
        """Use when listing trading days in an inclusive date range."""
        out, d = [], start
        while d <= end:
            if self.is_trading_day(d):
                out.append(d)
            d += dt.timedelta(days=1)
        return out

    def previous_trading_day(self, d: dt.date) -> dt.date:
        """Use when you need the trading day strictly before d (e.g. prior-day volume)."""
        d -= dt.timedelta(days=1)
        while not self.is_trading_day(d):
            d -= dt.timedelta(days=1)
        return d

    def snapshot_time(self, d: dt.date) -> dt.time:
        """Use when choosing the quote time: 15:45, or 15 minutes before an early close."""
        close = self.early_closes.get(d)
        if close is None:
            return config.SNAPSHOT_TIME
        base = dt.datetime.combine(d, close) - dt.timedelta(minutes=config.EARLY_CLOSE_OFFSET_MIN)
        return base.time()
