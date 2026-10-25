import numpy as np
import pandas as pd

from tests.synthetic import bs_chain
from vrp.backtest import selection
from vrp.vol import implied

STRIKES = np.arange(80, 121, 2.5)
DATE = "2020-03-02"


def _pick(day, r=0.0):
    term = implied.atm_iv_by_expiry(day, r)
    return selection.select_straddle(day, term)


def test_picks_expiry_closest_to_30_within_window():
    day = bs_chain(DATE, 100.0, 0.2, [14, 24, 33, 50], STRIKES)
    sel, reason = _pick(day)
    assert reason is None and sel.dte == 33


def test_tie_goes_to_shorter_expiry():
    day = bs_chain(DATE, 100.0, 0.2, [27, 33], STRIKES)
    sel, _ = _pick(day)
    assert sel.dte == 27


def test_strike_nearest_forward():
    day = bs_chain(DATE, 101.1, 0.2, [30], STRIKES)
    sel, _ = _pick(day)
    assert sel.strike == 100.0
    assert sel.call["mid"] > 0 and sel.put["mid"] > 0


def test_skips_when_no_expiry_in_window():
    day = bs_chain(DATE, 100.0, 0.2, [10, 60], STRIKES)
    sel, reason = _pick(day)
    assert sel is None and reason == "no_expiry"


def test_skips_when_a_leg_fails_quality():
    day = bs_chain(DATE, 100.0, 0.2, [30], STRIKES)
    bad = (day["strike"] == 100.0) & (day["right"] == "C")
    day.loc[bad, "flag_any"] = True
    sel, reason = _pick(day)
    assert sel is None and reason == "leg_flagged"


def test_skips_when_leg_has_zero_bid():
    day = bs_chain(DATE, 100.0, 0.2, [30], STRIKES)
    bad = (day["strike"] == 100.0) & (day["right"] == "P")
    day.loc[bad, "bid"] = 0.0
    sel, reason = _pick(day)
    assert sel is None and reason == "leg_flagged"


def test_empty_day_skips():
    sel, reason = selection.select_straddle(pd.DataFrame(), implied.atm_iv_by_expiry(
        bs_chain(DATE, 100.0, 0.2, [30], STRIKES).iloc[0:0], 0.0))
    assert sel is None and reason == "no_expiry"
