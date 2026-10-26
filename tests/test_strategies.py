import numpy as np
import pandas as pd
import pytest

from vrp.backtest import strategies

DAYS = pd.bdate_range("2020-01-02", periods=200)


def _signals():
    rng = np.random.default_rng(0)
    sig = rng.normal(size=len(DAYS))
    sig[:20] = np.nan  # signal not yet defined
    return pd.DataFrame({"date": DAYS, "ticker": "XLE", "signal": sig})


def test_frame_eligibility_and_flags():
    f = strategies.signal_frame(_signals(), threshold=1.0)
    assert f.loc[f["signal"].isna(), ["eligible", "sell"]].eq(False).all().all()
    assert (f["sell"] == (f["signal"] > 1.0).fillna(False)).all()
    assert f["eligible"].sum() == 180


def test_always_sell_enters_every_eligible_day():
    f = strategies.signal_frame(_signals(), 1.0)
    s = strategies.AlwaysSell(f)
    assert sum(s.should_sell("XLE", d) for d in DAYS) == 180
    assert not s.should_sell("XLE", DAYS[0])
    assert not s.should_sell("SPY", DAYS[50])


def test_always_sell_without_frame_enters_all_days():
    s = strategies.AlwaysSell()
    assert all(s.should_sell("XLE", d) for d in DAYS)


def test_filtered_follows_flag():
    f = strategies.signal_frame(_signals(), 1.0)
    s = strategies.Filtered(f)
    got = [s.should_sell("XLE", d) for d in DAYS]
    assert got == f["sell"].tolist()


def _pattern(f, thr_days=None):
    return {"XLE": set(f.loc[f["sell"], "date"])}


def test_shifted_pattern_keeps_the_filters_spacing_and_is_reproducible():
    f = strategies.signal_frame(_signals(), 0.5)
    pattern = _pattern(f)
    a = strategies.ShiftedSell(f, seed=3, pattern=pattern)
    picks = [d for d in DAYS if a.should_sell("XLE", d)]
    elig = sorted(f.loc[f["eligible"], "date"])
    pos = {d: i for i, d in enumerate(elig)}
    held = sorted(pos[d] for d in pattern["XLE"])
    # every pattern day moved by one common circular shift of the eligible days
    shifts = [k for k in range(1, len(elig))
              if sorted(elig[(i + k) % len(elig)] for i in held) == picks]
    assert len(shifts) == 1 and len(picks) == len(held)
    assert picks != sorted(pattern["XLE"])
    b = strategies.ShiftedSell(f, seed=3, pattern=pattern)
    assert picks == [d for d in DAYS if b.should_sell("XLE", d)]
    c = strategies.ShiftedSell(f, seed=4, pattern=pattern)
    assert picks != [d for d in DAYS if c.should_sell("XLE", d)]


def test_shifted_entries_are_restricted_to_enterable_days():
    f = strategies.signal_frame(_signals(), 0.5)
    enterable = {"XLE": set(DAYS[20:60])}
    a = strategies.ShiftedSell(f, seed=3, pattern=_pattern(f), enterable=enterable)
    picks = [d for d in DAYS if a.should_sell("XLE", d)]
    assert picks and set(picks) <= enterable["XLE"] and len(picks) < len(_pattern(f)["XLE"])
    b = strategies.ShiftedSell(f, seed=3, pattern=_pattern(f), enterable={})
    assert not any(b.should_sell("XLE", d) for d in DAYS)
    c = strategies.ShiftedSell(f, seed=3, pattern={}, enterable=enterable)
    assert not any(c.should_sell("XLE", d) for d in DAYS)


def _two_tickers():
    sig = _signals()
    other = sig.assign(ticker="XLF")
    return pd.concat([sig, other], ignore_index=True)


def test_common_shift_moves_every_ticker_by_the_same_amount_per_ticker_does_not():
    f = strategies.signal_frame(_two_tickers(), 0.5)
    pattern = {"XLE": set(f.loc[f["sell"] & (f["ticker"] == "XLE"), "date"])}
    pattern["XLF"] = pattern["XLE"]  # identical clustering on both tickers
    common = strategies.ShiftedSell(f, seed=5, pattern=pattern, common=True)
    assert common.days["XLE"] == common.days["XLF"] and common.days["XLE"]  # cross-ticker timing kept
    split = [strategies.ShiftedSell(f, seed=s, pattern=pattern) for s in range(8)]
    assert any(x.days["XLE"] != x.days["XLF"] for x in split)  # independent shifts per ticker


def test_systematic_shifts_are_evenly_spaced_and_skip_near_copies():
    assert strategies.systematic_shifts(100, 21) == [21, 42, 63]  # 84 is within 21 of a full circle
    assert strategies.systematic_shifts(1900, 21)[:2] == [21, 42]
    assert max(strategies.systematic_shifts(1900, 21)) <= 1900 - 21
    assert strategies.systematic_shifts(30, 21) == []  # too short for any distinct shift
    assert strategies.systematic_shifts(100, 0) == []


def test_explicit_common_shift_moves_the_pattern_by_exactly_that_many_eligible_days():
    f = strategies.signal_frame(_two_tickers(), 0.5)
    axis = np.sort(f.loc[f["eligible"], "date"].unique())
    held = {pd.Timestamp(axis[2]), pd.Timestamp(axis[5])}
    a = strategies.ShiftedSell(f, seed=0, pattern={"XLE": held, "XLF": held}, common=True, shift=3)
    want = {pd.Timestamp(axis[5]), pd.Timestamp(axis[8])}
    assert a.days["XLE"] == want and a.days["XLF"] == want
    b = strategies.ShiftedSell(f, seed=99, pattern={"XLE": held, "XLF": held}, common=True, shift=3)
    assert b.days == a.days  # the seed is ignored when the shift is given
    assert strategies.eligible_union_size(f) == len(axis)
