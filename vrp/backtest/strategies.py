"""Entry rules: filtered (signal plus threshold), always-sell, and the shifted-pattern baseline.

Open when changing what triggers a new straddle or the no-skill baseline. All read one signal
frame (date, ticker, signal) so they share the same eligible days (signal defined). The baseline
(ShiftedSell, strategy names "random_common" (reference) and "random" (per-ticker, secondary)) replays the filter's own entry days
shifted circularly in time, restricted to days always-sell really entered (`enterable`), so it
has the filter's clustering and tilt in time but no alignment with the signal.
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


class ShiftedSell(Strategy):
    """Use for the no-skill baseline: the filter's own entry pattern, circularly shifted in time.

    pattern: ticker -> the days the filter really entered. The pattern keeps the filter's
    clustering in time and its entry count; only its alignment with the market is randomized.
    Each seed draws one shift. `common=True` (strategy "random_common") is the REFERENCE
    baseline: one shift across tickers, along the union of their eligible days, keeps cross-ticker
    timing (the tickers' filter days coincide in crises), so a filter with no skill beats these
    draws about half the time. `common=False` (strategy "random", secondary) shifts every ticker
    independently along its own eligible days, which breaks that clustering: a no-skill filter
    then ranks below 50% (about 40% in simulation), so it is biased against the filter. `enterable`: ticker ->
    days a position really opens when asked (no snapshot, selection, IV or corporate-action skip);
    shifted days outside it are dropped, so no draw is ever skipped and realized entries can fall
    below the filter's. Without it, shifted days are kept only where the signal is defined.
    `shift` (common only) fixes the shift in eligible days instead of drawing it from `seed`; the
    full run uses systematic monthly shifts (see `systematic_shifts`).
    """

    def __init__(self, frame: pd.DataFrame, seed: int, pattern: dict, enterable: dict | None = None,
                 common: bool = False, shift: int | None = None):
        elig = {t: np.sort(g.loc[g["eligible"], "date"].to_numpy()) for t, g in frame.groupby("ticker")}
        union = np.unique(np.concatenate(list(elig.values()))) if elig else np.array([], dtype="datetime64[ns]")
        common_shift = None
        if common and len(union) > 1:
            common_shift = (shift % len(union) if shift is not None
                            else int(np.random.default_rng([seed, 7919]).integers(1, len(union))))
        self.days = {}
        for t, days in elig.items():
            axis = union if common else days
            if len(axis) < 2:
                self.days[t] = set()
                continue
            shift = common_shift if common else int(np.random.default_rng(
                [seed, zlib.crc32(str(t).encode())]).integers(1, len(axis)))  # per ticker: independent of the ticker set
            held = np.sort(np.array([np.datetime64(pd.Timestamp(d)) for d in pattern.get(t, ())],
                                    dtype="datetime64[ns]"))
            pos = np.searchsorted(axis, held)
            pos = pos[(pos < len(axis)) & (axis[np.minimum(pos, len(axis) - 1)] == held)]
            moved = set(pd.DatetimeIndex(axis[(pos + shift) % len(axis)]))
            allowed = set(pd.DatetimeIndex(days)) if enterable is None else set(enterable.get(t, ()))
            self.days[t] = moved & allowed

    def should_sell(self, ticker, date) -> bool:
        return pd.Timestamp(date) in self.days.get(ticker, ())


def eligible_union_size(frame: pd.DataFrame) -> int:
    """Use for the length of the common-shift axis: the union of all tickers' eligible days."""
    return int(frame.loc[frame["eligible"], "date"].nunique())


def systematic_shifts(n_days: int, step: int) -> list[int]:
    """Use when choosing the common-shift baselines: every `step` eligible days, skipping shifts
    within one step of zero in either direction (circularly), which are near-copies of the filter."""
    return list(range(step, n_days - step + 1, step)) if step > 0 and n_days > 2 * step else []
