"""Entry rules: filtered (signal plus threshold), always-sell, and random-sell.

Open when changing what triggers a new straddle or the random baseline. All three read one signal
frame (date, ticker, signal) so they share the same eligible days (signal defined); always-sell and
random-sell are compared with the filter over those days only. Random-sell draws, per ticker and
without replacement from a seeded generator, as many eligible days as the filter actually entered
(positions opened after skips, passed as `entries`); without that it falls back to the filter's
signal count. Draws come only from days the engine would really enter (`enterable`: ticker -> days
an always-sell run opened a position), so no draw is later skipped and realized random entries
equal the filter's.
"""
import zlib

import numpy as np
import pandas as pd

from vrp.signal import sell_flag


def signal_frame(df: pd.DataFrame, threshold: float, column: str = "signal") -> pd.DataFrame:
    """Use when turning a signal column into eligible and sell flags (strictly above threshold)."""
    out = df[["date", "ticker"]].copy()
    out["date"] = pd.DatetimeIndex(out["date"]).tz_localize(None).normalize()
    out["signal"] = df[column].to_numpy()
    out["eligible"] = out["signal"].notna()
    out["sell"] = sell_flag(out["signal"], threshold).to_numpy()
    return out.reset_index(drop=True)


class Strategy:
    """Use as the interface the engine calls: should_sell(ticker, date) -> bool."""

    def should_sell(self, ticker: str, date) -> bool:
        raise NotImplementedError


def _day_sets(frame: pd.DataFrame, column: str) -> dict:
    return {t: set(g.loc[g[column], "date"]) for t, g in frame.groupby("ticker")}


class AlwaysSell(Strategy):
    """Use for the unfiltered baseline: sell on every eligible day (every day if no frame)."""

    def __init__(self, frame: pd.DataFrame | None = None):
        self.days = None if frame is None else _day_sets(frame, "eligible")

    def should_sell(self, ticker, date) -> bool:
        if self.days is None:
            return True
        return pd.Timestamp(date) in self.days.get(ticker, ())


class Filtered(Strategy):
    """Use for the signal strategy: sell when the signal is strictly above its threshold."""

    def __init__(self, frame: pd.DataFrame):
        self.days = _day_sets(frame, "sell")

    def should_sell(self, ticker, date) -> bool:
        return pd.Timestamp(date) in self.days.get(ticker, ())


class RandomSell(Strategy):
    """Use for the random baseline: the filter's per-ticker entry count on random eligible days.

    entries: ticker -> positions the filter really opened (after skipped days); without it the
    count is the number of days the signal fired, which overstates the filter's exposure.
    enterable: ticker -> days a position really opens when asked (no snapshot, selection, IV or
    corporate-action skip); the draw pool is the eligible days in it. Without it, every eligible day.
    """

    def __init__(self, frame: pd.DataFrame, seed: int, entries: dict | None = None,
                 enterable: dict | None = None):
        self.days = {}
        for t, g in frame.groupby("ticker"):
            pool = g.loc[g["eligible"], "date"]
            if enterable is not None:
                pool = pool[pool.isin(list(enterable.get(t, ())))]
            elig = pool.sort_values().to_numpy()
            if len(elig) == 0:
                self.days[t] = set()
                continue
            k = int(g["sell"].sum()) if entries is None else int(entries.get(t, 0))
            k = min(k, len(elig))
            rng = np.random.default_rng([seed, zlib.crc32(str(t).encode())])  # per ticker: independent of the ticker set
            idx = rng.choice(len(elig), size=k, replace=False)
            self.days[t] = set(pd.DatetimeIndex(elig[idx]))

    def should_sell(self, ticker, date) -> bool:
        return pd.Timestamp(date) in self.days.get(ticker, ())
