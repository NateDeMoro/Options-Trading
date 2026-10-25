import math

import numpy as np
import pandas as pd
import pytest

from tests.synthetic import chains_for_path, flat_ohlc
from vrp import config
from vrp.backtest import strategies
from vrp.backtest.costs import CostModel
from vrp.backtest.engine import DatedView, Engine, EngineParams, LookaheadError


def _view(ohlc, chain, holdout=config.HOLDOUT_START, allow_holdout=False, ticker="XLE"):
    return DatedView({ticker: chain}, {ticker: ohlc}, holdout=holdout, allow_holdout=allow_holdout)


def _rates(ohlc, r=0.0):
    return pd.Series(r, index=ohlc.index)


class Always(strategies.Strategy):
    def should_sell(self, ticker, date):
        return True


class Never(strategies.Strategy):
    def should_sell(self, ticker, date):
        return False


def _run(ohlc, chain, strat=None, costs=None, rates=None, **kw):
    params = EngineParams(capital=1_000_000.0, costs=costs or CostModel.free_mid(), **kw)
    eng = Engine(_view(ohlc, chain), rates if rates is not None else _rates(ohlc), strat or Always(),
                 params)
    return eng.run("XLE", list(ohlc.index))


# ---- dated view -------------------------------------------------------------------------------

def test_view_hides_day_t_close_and_future():
    ohlc = flat_ohlc(30)
    chain = chains_for_path(ohlc, 0.2)
    v = _view(ohlc, chain)
    t = ohlc.index[10]
    day = v.for_day(t)
    assert day.ohlc("XLE").index.max() == ohlc.index[9]  # through t-1 only
    with pytest.raises(LookaheadError):
        day.ohlc("XLE", through=t)  # day t's close
    with pytest.raises(LookaheadError):
        day.snapshot("XLE", ohlc.index[11])  # a future snapshot
    with pytest.raises(LookaheadError):
        day.close("XLE", t)
    with pytest.raises(LookaheadError):
        day.settlement_close("XLE", ohlc.index[11])  # expiry not yet reached
    assert day.settlement_close("XLE", t) == 100.0
    assert len(day.snapshot("XLE")) > 0


def test_view_has_no_end_of_day_volume_for_day_t():
    ohlc = flat_ohlc(30)
    chain = chains_for_path(ohlc, 0.2)
    snap = _view(ohlc, chain).for_day(ohlc.index[5]).snapshot("XLE")
    assert "volume" not in snap.columns and "prev_day_volume" in snap.columns


def test_view_refuses_holdout_unless_opened():
    ohlc = flat_ohlc(10)
    chain = chains_for_path(ohlc, 0.2)
    holdout = ohlc.index[5]
    v = _view(ohlc, chain, holdout=holdout)
    v.for_day(ohlc.index[4])
    with pytest.raises(LookaheadError):
        v.for_day(holdout)
    assert v.ohlc_all("XLE").index.max() < holdout  # prices are cut at the holdout
    opened = _view(ohlc, chain, holdout=holdout, allow_holdout=True)
    assert len(opened.for_day(ohlc.index[7]).snapshot("XLE")) > 0


# ---- ladder and zero-vol known answer ---------------------------------------------------------

def test_zero_vol_pnl_is_premium_minus_costs():
    ohlc = flat_ohlc(70)
    for half, cm in ((0.0, CostModel.free_mid()), (0.01, CostModel(commission_per_contract=0.65,
                                                                 hedge_bps=0.0))):
        chain = chains_for_path(ohlc, 0.01, half_spread=half)
        res = _run(ohlc, chain, costs=cm)
        pos = res.positions[res.positions["status"] == "settled"]
        assert len(pos) > 10
        premium_mid = (pos["entry_mid_call"] + pos["entry_mid_put"]) * pos["contracts"] * 100
        cost = (pos["entry_cost"]) if half else 0.0
        # spot never moves, intrinsic at settlement is zero: P&L = mid premium - entry costs
        assert np.allclose(pos["pnl_total"], premium_mid - cost, rtol=1e-9, atol=1e-6)
        if half:
            assert (pos["entry_cost"] > 0).all()
            assert np.allclose(pos["pnl_cost"], pos["entry_cost"])  # no hedge cost at zero bps
        assert np.allclose(pos["pnl_hedge"], 0.0, atol=1e-6)


def test_ladder_holds_expected_overlapping_positions():
    ohlc = flat_ohlc(120)
    res = _run(ohlc, chains_for_path(ohlc, 0.2))
    n = res.daily["n_open"]
    assert n.iloc[0] == 1
    steady = n.iloc[60:]
    assert 15 <= steady.mean() <= 28 and steady.max() <= 35


def test_skipped_days_are_logged_with_reason():
    ohlc = flat_ohlc(40)
    chain = chains_for_path(ohlc, 0.2)
    gone = ohlc.index[3]
    chain = chain[chain["date"] != gone]
    flagged = ohlc.index[5]
    atm_call = (chain["date"] == flagged) & (chain["right"] == "C") & (chain["strike"] == 100.0)
    chain.loc[atm_call, "flag_any"] = True
    res = _run(ohlc, chain)
    reasons = res.skips.set_index("date")["reason"]
    assert reasons[gone] == "no_snapshot"
    assert reasons[flagged] == "leg_flagged"
    assert flagged not in set(res.positions["entry_date"])


def test_unmarkable_day_carries_position_without_pnl():
    ohlc = flat_ohlc(40)
    chain = chains_for_path(ohlc, 0.2)
    gone = ohlc.index[10]
    chain = chain[chain["date"] != gone]
    res = _run(ohlc, chain, strat=_OnlyFirst())
    row = res.daily.set_index("date").loc[gone]
    assert row["pnl_option"] == 0 and row["pnl_hedge"] == 0 and row["n_open"] == 1


class _OnlyFirst(strategies.Strategy):
    def __init__(self):
        self.done = False

    def should_sell(self, ticker, date):
        if not self.done:
            self.done = True
            return True
        return False


# ---- cash account -----------------------------------------------------------------------------

def test_idle_cash_earns_tbill_and_excess_is_zero():
    ohlc = flat_ohlc(30)
    chain = chains_for_path(ohlc, 0.2)
    res = _run(ohlc, chain, strat=Never(), rates=_rates(ohlc, 0.05))
    d = res.daily
    days = np.diff(ohlc.index.values).astype("timedelta64[D]").astype(int)
    expected = 1_000_000 * math.exp(0.05 * days.sum() / 365)
    assert d["equity"].iloc[-1] == pytest.approx(expected, rel=1e-12)
    assert d["pnl_interest"].sum() == pytest.approx(expected - 1_000_000)
    assert np.allclose(d["pnl_excess"], 0.0, atol=1e-6)
    assert (d["pnl_total"] > 0).iloc[1:].all()


def test_components_sum_and_excess_with_nonzero_rates():
    ohlc = flat_ohlc(60)
    chain = chains_for_path(ohlc, 0.2, r=0.03)
    res = _run(ohlc, chain, costs=CostModel.bidask(), rates=_rates(ohlc, 0.03))
    d = res.daily
    comp = d["pnl_option"] + d["pnl_hedge"] - d["pnl_cost"] + d["pnl_interest"]
    assert np.allclose(d["pnl_total"], comp, atol=1e-6)
    assert np.allclose(d["pnl_total"].cumsum() + 1_000_000, d["equity"], atol=1e-6)
    gaps = np.r_[0, np.diff(ohlc.index.values).astype("timedelta64[D]").astype(int)]
    bench = 1_000_000 * np.exp(0.03 * gaps.cumsum() / 365)
    base = np.r_[0.0, np.diff(bench)]
    assert np.allclose(d["pnl_excess"], d["pnl_total"] - base, atol=1e-6)
    assert np.allclose(d["ret_excess"], d["pnl_excess"] / 1_000_000)


def test_missing_rate_raises():
    ohlc = flat_ohlc(10)
    chain = chains_for_path(ohlc, 0.2)
    with pytest.raises(ValueError):
        _run(ohlc, chain, rates=pd.Series(dtype=float))


# ---- dividends and assignment -----------------------------------------------------------------

def test_deep_itm_call_assigned_before_ex_dividend():
    ohlc = flat_ohlc(25)
    ohlc.loc[ohlc.index[6]:, ["open", "high", "low", "close", "close_traded"]] = 110.0
    ex = ohlc.index[8]
    ohlc.loc[ex, "dividends"] = 1.0
    chain = chains_for_path(ohlc, 0.2, dividends=[(ex, 1.0)])
    res = _run(ohlc, chain, strat=_OnlyFirst())
    pos = res.positions.iloc[0]
    assert bool(pos["call_assigned"]) and pos["assigned_date"] == ohlc.index[7]
    assert res.daily.set_index("date").loc[ex, "n_open"] == 1  # put leg still open


# ---- date-format guard ------------------------------------------------------------------------

def test_view_rejects_tz_aware_chain_dates():
    ohlc = flat_ohlc(10)
    chain = chains_for_path(ohlc, 0.2)
    chain["date"] = chain["date"].dt.tz_localize("America/New_York")
    with pytest.raises(ValueError, match="tz-naive"):
        _view(ohlc, chain)


def test_view_rejects_non_midnight_chain_dates():
    ohlc = flat_ohlc(10)
    chain = chains_for_path(ohlc, 0.2)
    chain["date"] = chain["date"] + pd.Timedelta(hours=15, minutes=45)
    with pytest.raises(ValueError, match="midnight"):
        _view(ohlc, chain)


def test_engine_raises_when_no_run_day_has_a_snapshot():
    ohlc = flat_ohlc(10)
    chain = chains_for_path(ohlc, 0.2)
    other = flat_ohlc(10, start="2021-03-01")
    eng = Engine(_view(ohlc, chain), _rates(ohlc), Always(), EngineParams(costs=CostModel.free_mid()))
    with pytest.raises(ValueError, match="none match"):
        eng.run("XLE", list(other.index))
