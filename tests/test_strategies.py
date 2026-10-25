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


def test_random_matches_entry_rate_and_is_reproducible():
    f = strategies.signal_frame(_signals(), 0.5)
    rate = f["sell"].sum() / f["eligible"].sum()
    a = strategies.RandomSell(f, seed=3)
    picks = [d for d in DAYS if a.should_sell("XLE", d)]
    assert len(picks) == round(rate * 180)
    assert all(f.set_index("date").loc[d, "eligible"] for d in picks)
    b = strategies.RandomSell(f, seed=3)
    assert picks == [d for d in DAYS if b.should_sell("XLE", d)]
    c = strategies.RandomSell(f, seed=4)
    assert picks != [d for d in DAYS if c.should_sell("XLE", d)]


def test_random_matches_given_realized_entries_not_the_signal_count():
    f = strategies.signal_frame(_signals(), 0.5)
    assert f["sell"].sum() > 20
    a = strategies.RandomSell(f, seed=3, entries={"XLE": 17})
    assert sum(a.should_sell("XLE", d) for d in DAYS) == 17
    b = strategies.RandomSell(f, seed=3, entries={})
    assert sum(b.should_sell("XLE", d) for d in DAYS) == 0


def test_random_draws_only_from_enterable_days():
    f = strategies.signal_frame(_signals(), 0.5)
    enterable = {"XLE": set(DAYS[20:60])}
    a = strategies.RandomSell(f, seed=3, entries={"XLE": 25}, enterable=enterable)
    picks = [d for d in DAYS if a.should_sell("XLE", d)]
    assert len(picks) == 25 and set(picks) <= enterable["XLE"]
    b = strategies.RandomSell(f, seed=3, entries={"XLE": 25}, enterable={})
    assert not any(b.should_sell("XLE", d) for d in DAYS)
