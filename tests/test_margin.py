import pytest

from vrp.backtest import margin


def test_naked_call_and_put_requirements():
    # S=100, K=105 call premium 1: 20%*100 - 5 + 1 = 16 vs 10%*100 + 1 = 11 -> 16
    assert margin.naked_requirement(100, 105, 1.0, "C") == pytest.approx(16.0)
    # deep OTM call, K=130 premium .1: 20 - 30 + .1 < 0 -> floor 10 + .1
    assert margin.naked_requirement(100, 130, 0.1, "C") == pytest.approx(10.1)
    # put K=95 premium 1.5: 20 - 5 + 1.5 = 16.5 vs 10%*95 + 1.5 = 11
    assert margin.naked_requirement(100, 95, 1.5, "P") == pytest.approx(16.5)
    # put floor uses the strike: K=70 premium .05 -> 7 + .05
    assert margin.naked_requirement(100, 70, 0.05, "P") == pytest.approx(7.05)


def test_straddle_put_side_larger():
    # S=100 K=102: call = 20 - 2 + 3 = 21; put = 20 - 0 + 2 = 22
    # call 21 + put premium 2 = 23; put 22 + call premium 3 = 25 -> 25
    req = margin.straddle_requirement(100, 102, 3.0, 2.0, contracts=1, multiplier=100)
    assert req == pytest.approx(25.0 * 100)


def test_straddle_call_side_larger():
    # S=100 K=98: call = 20 - 0 + 2.5 = 22.5; put = 20 - 2 + 1.5 = 19.5
    # call + put prem = 24.0; put + call prem = 22.0 -> call side larger -> 24
    req = margin.straddle_requirement(100, 98, 2.5, 1.5, contracts=2, multiplier=100)
    assert req == pytest.approx(24.0 * 200)


def test_single_leg_after_assignment():
    req = margin.straddle_requirement(100, 100, None, 2.0, contracts=1, multiplier=100)
    assert req == pytest.approx((20 + 2.0) * 100)
