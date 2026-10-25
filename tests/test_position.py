import math

import pytest

from vrp.backtest.position import Flow, Straddle, leg_delta

M = 100


def _pos(contracts=2.0):
    p = Straddle("XLE", "2020-03-02", "2020-04-03", 100.0, contracts)
    p.enter(fills={"C": 2.9, "P": 2.7}, mids={"C": 3.0, "P": 2.8}, ivs={"C": 0.2, "P": 0.2},
            spot=100.0, commission=1.3)
    return p


def test_entry_cash_and_cost():
    p = Straddle("XLE", "2020-03-02", "2020-04-03", 100.0, 2.0)
    f = p.enter({"C": 2.9, "P": 2.7}, {"C": 3.0, "P": 2.8}, {"C": 0.2, "P": 0.2}, 100.0, 1.3)
    assert f.cash == pytest.approx((2.9 + 2.7) * 200 - 1.3)
    assert f.cost == pytest.approx((0.1 + 0.1) * 200 + 1.3)
    assert f.pnl_option == 0 and f.pnl_hedge == 0
    assert p.liability() == pytest.approx((3.0 + 2.8) * 200)


def test_hedge_shares_equal_negative_position_delta():
    p = _pos()
    deltas = {"C": 0.52, "P": -0.48}
    # short 2 contracts of each leg: position delta = -200 * (0.52 - 0.48)
    assert p.position_delta(deltas) == pytest.approx(-200 * 0.04)
    p.rehedge(deltas, spot=100.0, hedge_bps=0.0)
    assert p.hedge_shares == pytest.approx(-p.position_delta(deltas))


def test_leg_delta_signs():
    d_c = leg_delta(100, 100, 30 / 365, 0.2, "C")
    d_p = leg_delta(100, 100, 30 / 365, 0.2, "P")
    assert 0.5 < d_c < 0.55 and d_p == pytest.approx(d_c - 1)


def test_hedge_trades_and_marks_use_1545_spot_not_close():
    p = _pos()
    p.rehedge({"C": 0.6, "P": -0.4}, spot=101.0, hedge_bps=10.0)  # 15:45 spot
    assert p.spot == 101.0 and p.hedge_shares == pytest.approx(200 * 0.2)
    f = p.mark({"C": 3.4, "P": 2.4}, {"C": 0.2, "P": 0.2}, spot=102.0)  # next 15:45 spot
    assert f.pnl_hedge == pytest.approx(p.hedge_shares * (102.0 - 101.0))
    # re-hedging trades at 15:45 spot with bps cost on the traded notional
    f2 = p.rehedge({"C": 0.7, "P": -0.3}, spot=102.0, hedge_bps=10.0)
    assert f2.cost == pytest.approx(10 / 1e4 * abs(200 * 0.4 - 200 * 0.2) * 102.0)
    assert f2.cash == pytest.approx(-(200 * 0.4 - 200 * 0.2) * 102.0 - f2.cost)


def test_settlement_at_intrinsic_and_unwind_at_close():
    p = _pos()
    p.rehedge({"C": 0.6, "P": -0.4}, spot=100.0, hedge_bps=0.0)
    h = p.hedge_shares
    f = p.settle(close=104.0, hedge_bps=0.0)
    intrinsic = 4.0  # call ITM at K=100, put expires worthless
    assert f.cash == pytest.approx(-intrinsic * 200 + h * 104.0)
    assert f.pnl_option == pytest.approx((3.0 + 2.8 - intrinsic) * 200)
    assert f.pnl_hedge == pytest.approx(h * 4.0)
    assert p.is_closed() and p.liability() == 0 and p.hedge_shares == 0


def test_put_settles_at_intrinsic():
    p = _pos()
    f = p.settle(close=97.0, hedge_bps=0.0)
    assert f.pnl_option == pytest.approx((3.0 + 2.8 - 3.0) * 200)


def test_pnl_components_sum_to_total():
    p = _pos()
    p.rehedge({"C": 0.55, "P": -0.45}, 100.0, 1.0)
    p.mark({"C": 3.5, "P": 2.5}, {"C": 0.21, "P": 0.21}, 101.5)
    p.dividend(0.4)
    p.rehedge({"C": 0.6, "P": -0.4}, 101.5, 1.0)
    p.settle(103.0, 1.0)
    t = p.totals
    cash_in = t.cash
    # position fully closed: total cash equals total pnl (nothing left on the books)
    assert cash_in == pytest.approx(t.pnl_option + t.pnl_hedge - t.cost)


def test_dividend_paid_to_long_hedge_shares():
    p = _pos()
    p.rehedge({"C": 0.6, "P": -0.4}, 100.0, 0.0)
    f = p.dividend(0.5)
    assert f.cash == pytest.approx(p.hedge_shares * 0.5)
    assert f.pnl_hedge == pytest.approx(p.hedge_shares * 0.5)


def test_early_assignment_only_when_time_value_below_dividend():
    # ITM call at spot 105, strike 100: intrinsic 5
    assert Straddle.call_assigned(105.0, 100.0, call_price=5.20, dividend=0.30) is True
    assert Straddle.call_assigned(105.0, 100.0, call_price=5.40, dividend=0.30) is False
    assert Straddle.call_assigned(98.0, 100.0, call_price=0.20, dividend=0.30) is False  # OTM
    assert Straddle.call_assigned(105.0, 100.0, call_price=5.10, dividend=0.0) is False  # no dividend


def test_assignment_buys_back_call_at_intrinsic_and_leaves_put():
    p = _pos()
    p.mark({"C": 5.2, "P": 1.0}, {"C": 0.2, "P": 0.2}, spot=105.0)
    f = p.assign_call(spot=105.0)
    assert f.cash == pytest.approx(-5.0 * 200)
    assert f.pnl_option == pytest.approx((5.2 - 5.0) * 200)
    assert not p.legs["C"].open and p.legs["P"].open
    assert p.liability() == pytest.approx(1.0 * 200)
    assert p.position_delta({"C": 0.9, "P": -0.1}) == pytest.approx(-200 * -0.1)


def test_flow_addition():
    a = Flow(cash=1, pnl_option=2, pnl_hedge=3, cost=4, hedge_notional=5)
    b = Flow(cash=1, cost=1)
    s = a + b
    assert (s.cash, s.pnl_option, s.pnl_hedge, s.cost, s.hedge_notional) == (2, 2, 3, 5, 5)


def test_close_buys_back_at_fills_and_unwinds_hedge_at_spot():
    p = _pos()
    p.rehedge({"C": 0.6, "P": -0.4}, spot=100.0, hedge_bps=0.0)
    p.mark({"C": 3.4, "P": 2.4}, {"C": 0.2, "P": 0.2}, spot=102.0)  # marks at mid
    h = p.hedge_shares
    before = p.totals
    f = p.close({"C": 3.5, "P": 2.5}, spot=102.0, hedge_bps=10.0, reason="corporate_action")
    assert p.closed and p.close_reason == "corporate_action" and not p.open_legs()
    # option cost is the gap between today's mid mark and the buy-back fill; no extra option P&L
    assert f.pnl_option == pytest.approx(0.0)
    assert f.cost == pytest.approx((0.1 + 0.1) * 200 + 10 / 1e4 * abs(h) * 102.0)
    assert f.cash == pytest.approx(-(3.5 + 2.5) * 200 + h * 102.0 - 10 / 1e4 * abs(h) * 102.0)
    assert f.pnl_hedge == pytest.approx(0.0)  # already marked at this spot
    assert p.hedge_shares == 0.0 and p.equity_value() == 0.0
    assert p.totals.pnl_total == pytest.approx(before.pnl_total - f.cost)


def test_close_with_assigned_call_only_buys_back_the_put():
    p = _pos()
    p.assign_call(105.0)
    f = p.close({"P": 1.0}, spot=105.0, hedge_bps=0.0, reason="corporate_action")
    assert f.cash == pytest.approx(-1.0 * 200)
    assert p.closed
