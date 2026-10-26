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


def test_settlement_close_uses_last_trading_day_on_or_before_expiry():
    ohlc = flat_ohlc(30)
    ohlc.loc[ohlc.index[8]:, ["open", "high", "low", "close", "close_traded"]] = 90.0
    gap = pd.Timestamp("2020-01-18")  # a Saturday: no row, the Friday before is the last close
    day = _view(ohlc, chains_for_path(ohlc, 0.2)).for_day(ohlc.index[12])
    assert day.settlement_close("XLE", gap) == 90.0
    assert day.settlement_close("XLE", ohlc.index[3]) == 100.0
    with pytest.raises(LookaheadError):
        day.settlement_close("XLE", ohlc.index[13])


def test_expiry_on_a_closed_day_settles_at_the_prior_close():
    ohlc = flat_ohlc(70)
    closed = [d for d in ohlc.index if d.weekday() == 4][4]  # an unscheduled closure on a Friday
    chain = chains_for_path(ohlc, 0.2)
    chain = chain[chain["date"] != closed]
    ohlc = ohlc.drop(closed)
    res = _run(ohlc, chain)  # used to raise KeyError on the missing close
    pos = res.positions
    hit = pos[pos["expiration"] == closed]
    assert len(hit) > 3 and (hit["status"] == "settled").all()
    thursday = closed - pd.Timedelta(days=1)
    d = res.daily.set_index("date")
    assert d.loc[thursday, "n_open"] < d.loc[closed - pd.Timedelta(days=2), "n_open"]


# ---- ladder and zero-vol known answer ---------------------------------------------------------

def test_zero_vol_pnl_is_premium_minus_costs():
    ohlc = flat_ohlc(70)
    for half, cm in ((0.0, CostModel.free_mid()), (0.01, CostModel(commission_per_contract=0.65,
                                                                 hedge_spread_per_share=0.0,
                                                                 hedge_commission_per_share=0.0))):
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


# ---- corporate actions ------------------------------------------------------------------------

def _split_path(n=70, split_at=40, factor=2.0, vol=0.2, seed=1):
    """GBM path (the split-adjusted twin) plus the same path as traded with a split on `split_at`."""
    from tests.synthetic import gbm_ohlc
    base = gbm_ohlc(n, vol=vol, seed=seed, start="2020-01-06")
    base = base.assign(dividends=0.0, splits=0.0, close_traded=base["close"])
    traded = base.copy()
    price_cols = [traded.columns.get_loc(c) for c in ("open", "high", "low", "close_traded")]
    traded.iloc[:split_at, price_cols] *= factor
    traded.iloc[split_at, traded.columns.get_loc("splits")] = factor
    return base, traded  # traded["close"] stays split-adjusted, like yfinance


def _traded_chain(traded, **kw):
    """Chain priced at the as-traded spot (what the vendor quoted on each day)."""
    return chains_for_path(traded.assign(close=traded["close_traded"]), 0.2, **kw)


def test_entries_whose_expiry_crosses_an_action_are_blocked():
    base, traded = _split_path()
    a = traded.index[40]
    res = _run(traded, _traded_chain(traded), costs=CostModel.bidask())
    pos = res.positions
    assert not ((pos["entry_date"] < a) & (pos["expiration"] >= a)).any()
    assert (pos["status"] != "corporate_action").all()  # nothing was left open to close
    assert "corporate_action" in set(res.skips["reason"])
    d = res.daily.set_index("date")
    assert (d.loc[a:, "n_entries"] > 0).any()  # entries resume on the action date
    assert d["pnl_total"].min() > -0.05 * 1_000_000  # no fake split loss


def test_open_straddles_close_the_day_before_an_action():
    base, traded = _split_path()
    a, day_before = traded.index[40], traded.index[39]
    res = _run(traded, _traded_chain(traded, half_spread=0.05), costs=CostModel.bidask(),
               block_action_crossing=False)
    pos = res.positions
    ca = pos[pos["status"] == "corporate_action"]
    assert len(ca) > 5
    assert (ca["expiration"] >= a).all() and (ca["entry_date"] < a).all()
    d = res.daily.set_index("date")
    assert d.loc[day_before, "n_corp_closed"] == len(ca) == d["n_corp_closed"].sum()
    assert d.loc[a, "n_open"] <= d.loc[a, "n_entries"]  # only today's new entry can be open
    # buy-back at the ask adds spread cost on top of the entry cost
    assert (ca["pnl_cost"] > ca["entry_cost"]).all()


def test_closing_before_the_split_leaves_no_fake_loss_versus_unsplit_twin():
    base, traded = _split_path()
    a = traded.index[40]
    unsplit = _run(base, chains_for_path(base, 0.2), costs=CostModel.free_mid())
    split = _run(traded, _traded_chain(traded), costs=CostModel.free_mid(),
                 block_action_crossing=False)
    day, twin = split.daily.set_index("date"), unsplit.daily.set_index("date")
    assert abs(day.loc[a, "pnl_total"] - twin.loc[a, "pnl_total"]) < 0.02 * 1_000_000
    assert day["pnl_total"].min() > -0.05 * 1_000_000
    # P&L through the action is within noise of the twin's (same path, no split)
    through = slice(traded.index[35], traded.index[45])
    assert abs(day.loc[through, "pnl_total"].sum() - twin.loc[through, "pnl_total"].sum()) \
        < 0.05 * 1_000_000


def test_no_splits_means_no_action_handling():
    ohlc = flat_ohlc(60)
    res = _run(ohlc, chains_for_path(ohlc, 0.2))
    assert (res.positions["status"] != "corporate_action").all()
    assert (res.daily["n_corp_closed"] == 0).all()
    assert "corporate_action" not in set(res.skips["reason"])


def test_unmarkable_day_before_an_action_closes_at_carried_marks():
    base, traded = _split_path(split_at=41)  # day before is a Monday: no expiry settles that day
    day_before = traded.index[40]
    chain = _traded_chain(traded)
    chain = chain[chain["date"] != day_before]
    res = _run(traded, chain, costs=CostModel.free_mid(), block_action_crossing=False)
    d = res.daily.set_index("date")
    assert d.loc[day_before, "n_corp_closed"] > 0 and d.loc[day_before, "n_open"] == 0
    assert d.loc[day_before, "pnl_hedge"] == 0  # no 15:45 spot: hedge unwound where it was marked


# ---- model marks ------------------------------------------------------------------------------

def _iv_jump_chain(ohlc, jump_at, lo=0.2, hi=0.4):
    a, b = chains_for_path(ohlc, lo), chains_for_path(ohlc, hi)
    return pd.concat([a[a["date"] < jump_at], b[b["date"] >= jump_at]], ignore_index=True)


def test_unquoted_leg_is_marked_at_the_days_atm_iv_not_the_last_iv():
    ohlc = flat_ohlc(40)
    jump_at = ohlc.index[10]
    clean = _iv_jump_chain(ohlc, jump_at)
    holed = clean.copy()
    atm = (holed["date"] == jump_at) & (holed["strike"] == 100.0)
    holed.loc[atm, "flag_any"] = True  # the at-the-money legs have no usable quote that day
    a = _run(ohlc, clean, strat=_OnlyFirst())
    b = _run(ohlc, holed, strat=_OnlyFirst())
    d_a, d_b = a.daily.set_index("date"), b.daily.set_index("date")
    assert d_b.loc[jump_at, "n_model_marks"] == 2 and d_a.loc[jump_at, "n_model_marks"] == 0
    # IV doubled: the liability jumps; the model mark at today's ATM IV reproduces the quoted mark
    assert d_a.loc[jump_at, "pnl_option"] < -1000
    assert d_b.loc[jump_at, "pnl_option"] == pytest.approx(d_a.loc[jump_at, "pnl_option"], rel=0.02)


def test_model_mark_falls_back_to_last_iv_when_the_expiry_has_no_atm_iv():
    ohlc = flat_ohlc(40)
    chain = chains_for_path(ohlc, 0.2)
    day = ohlc.index[10]
    # keep only strike 100 puts and calls at the position's expiry: no OTM bracket, so no ATM IV
    first = _run(ohlc, chain, strat=_OnlyFirst()).positions.iloc[0]
    holed = chain[~((chain["date"] == day) & (chain["expiration"] == first["expiration"])
                    & (chain["strike"] != 100.0))].copy()
    holed.loc[(holed["date"] == day) & (holed["expiration"] == first["expiration"]), "flag_any"] = True
    res = _run(ohlc, holed, strat=_OnlyFirst())
    assert res.daily.set_index("date").loc[day, "n_model_marks"] == 2
    assert np.isfinite(res.daily["pnl_total"]).all()


# ---- OCC-adjusted distributions ---------------------------------------------------------------

def _occ_setup(monkeypatch, ex):
    import datetime as dt
    monkeypatch.setattr(config, "OCC_ADJUSTED_ACTIONS", {"XLE": [
        {"ex_date": ex.date(), "strike_adjustment": 1.79, "distribution": 1.791}]})


def test_occ_distribution_is_a_corporate_action_but_not_added_back_to_the_spot(monkeypatch):
    ohlc = flat_ohlc(70)
    ex = ohlc.index[39]  # a Friday: the day before, every listed expiry is on or after the ex-date
    _occ_setup(monkeypatch, ex)
    with_div = ohlc.copy()
    with_div.loc[ex, "dividends"] = 1.791
    v = _view(with_div, chains_for_path(ohlc, 0.2))
    day = v.for_day(ohlc.index[37])
    assert list(day.dividends("XLE").index) == [ex] and len(day.spot_dividends("XLE")) == 0
    assert day.next_action("XLE") == ex
    kw = dict(costs=CostModel.bidask(), block_action_crossing=False)
    res_div = _run(with_div, chains_for_path(ohlc, 0.2), **kw)
    res_none = _run(ohlc, chains_for_path(ohlc, 0.2), **kw)
    assert (res_div.positions["status"] == "corporate_action").sum() > 5  # closed the day before
    # the chain embeds no distribution, so the recorded dividend must not move any day's P&L
    pd.testing.assert_frame_equal(res_div.daily, res_none.daily)
    blocked = _run(with_div, chains_for_path(ohlc, 0.2), costs=CostModel.bidask())
    pos = blocked.positions
    assert not ((pos["entry_date"] < ex) & (pos["expiration"] >= ex)).any()
    assert "corporate_action" in set(blocked.skips["reason"])


def test_occ_distribution_closes_open_straddles_the_day_before(monkeypatch):
    ohlc = flat_ohlc(70)
    ex = ohlc.index[40]
    _occ_setup(monkeypatch, ex)
    ohlc.loc[ex, "dividends"] = 1.791
    res = _run(ohlc, chains_for_path(ohlc, 0.2), costs=CostModel.bidask(), block_action_crossing=False)
    ca = res.positions[res.positions["status"] == "corporate_action"]
    assert len(ca) > 5 and (ca["expiration"] >= ex).all()


def test_early_assignment_ignores_an_occ_adjusted_special_dividend(monkeypatch):
    ohlc = flat_ohlc(25)
    ohlc.loc[ohlc.index[6]:, ["open", "high", "low", "close", "close_traded"]] = 110.0
    ex = ohlc.index[8]
    ohlc.loc[ex, "dividends"] = 1.0
    chain = chains_for_path(ohlc, 0.2)
    plain = _run(ohlc, chain, strat=_OnlyFirst(), block_action_crossing=False)
    assert bool(plain.positions.iloc[0]["call_assigned"])  # a regular dividend would trigger it
    _occ_setup(monkeypatch, ex)
    res = _run(ohlc, chain, strat=_OnlyFirst(), block_action_crossing=False)
    assert not bool(res.positions.iloc[0]["call_assigned"])  # strikes were cut instead: no assignment


# ---- sizing, fees, margin and bookkeeping columns ---------------------------------------------

def test_inverse_iv_sizing_scales_contracts_by_reference_over_entry_iv():
    ohlc = flat_ohlc(40)
    chain = chains_for_path(ohlc, 0.4)
    fixed = _run(ohlc, chain, strat=_OnlyFirst())
    scaled = _run(ohlc, chain, strat=_OnlyFirst(), sizing="inv_iv")
    ratio = scaled.positions["contracts"].iloc[0] / fixed.positions["contracts"].iloc[0]
    assert ratio == pytest.approx(config.IV_SIZING_REFERENCE / 0.4, rel=1e-3)
    low = _run(ohlc, chains_for_path(ohlc, 0.1), strat=_OnlyFirst(), sizing="inv_iv")
    assert low.positions["contracts"].iloc[0] / fixed.positions["contracts"].iloc[0] == pytest.approx(2.0, rel=1e-3)
    with pytest.raises(ValueError, match="sizing"):
        _run(ohlc, chain, strat=_OnlyFirst(), sizing="vega")


def test_spy_margin_uses_fifteen_percent_and_sector_etfs_twenty():
    ohlc = flat_ohlc(30)
    out = {}
    for t in ("SPY", "XLE"):
        chain = chains_for_path(ohlc, 0.2, ticker=t)
        eng = Engine(_view(ohlc, chain, ticker=t), _rates(ohlc), _OnlyFirst(),
                     EngineParams(capital=1e6, costs=CostModel.free_mid()))
        out[t] = eng.run(t, list(ohlc.index)).daily["margin"].iloc[0]
    assert out["SPY"] < out["XLE"]
    assert (out["SPY"] / out["XLE"]) == pytest.approx(0.8, abs=0.1)  # roughly 15% vs 20% of spot


def test_corporate_action_close_pays_the_buyback_fee_on_each_leg():
    base, traded = _split_path()
    with_fee = CostModel("bidask", 0.5, 0.65, 0.0, 0.0, 0.10)
    no_fee = CostModel("bidask", 0.5, 0.65, 0.0, 0.0, 0.0)
    chain = _traded_chain(traded, half_spread=0.05)
    a = _run(traded, chain, costs=with_fee, block_action_crossing=False).positions
    b = _run(traded, chain, costs=no_fee, block_action_crossing=False).positions
    ca, cb = a[a["status"] == "corporate_action"], b[b["status"] == "corporate_action"]
    extra = (ca["pnl_cost"].to_numpy() - cb["pnl_cost"].to_numpy())
    # entry fee on both legs plus the buy-back fee on both legs: 4 x $0.10 per contract
    assert np.allclose(extra, 4 * 0.10 * ca["contracts"].to_numpy(), rtol=1e-9)


def test_open_leg_count_and_entry_premium_columns():
    ohlc = flat_ohlc(40)
    res = _run(ohlc, chains_for_path(ohlc, 0.2))
    d = res.daily
    assert (d["n_open_legs"] == 2 * d["n_open"]).all()
    p = res.positions
    assert np.allclose(p["entry_premium_mid"],
                       (p["entry_mid_call"] + p["entry_mid_put"]) * p["contracts"] * 100)


def test_hedge_cost_is_charged_from_the_days_price():
    ohlc = flat_ohlc(40)
    cm = CostModel("mid", 0.5, 0.0, 0.01, 0.0035, 0.0)  # only the hedge costs
    res = _run(ohlc, chains_for_path(ohlc, 0.2), costs=cm)
    d = res.daily
    # traded hedge notional at spot 100 costs 0.0085 / 100 = 0.85 bp
    assert d["pnl_cost"].sum() == pytest.approx(d["hedge_notional"].sum() * 0.85e-4, rel=1e-9)
