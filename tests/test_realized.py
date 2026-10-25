import math

import numpy as np
import pandas as pd
import pytest

from vrp.vol import realized

L2 = math.log(2)
O = pd.Series([100.0, 101.0, 100.0])
H = pd.Series([102.0, 103.0, 102.0])
Lo = pd.Series([99.0, 100.0, 98.0])
C = pd.Series([101.0, 100.0, 101.0])


def test_close_to_close_matches_hand_value():
    v = realized.close_to_close_var(C)
    assert np.isnan(v[0])
    assert v[1] == pytest.approx(math.log(100 / 101) ** 2)
    assert v[2] == pytest.approx(math.log(101 / 100) ** 2)


def test_parkinson_matches_hand_value():
    v = realized.parkinson_var(H, Lo)
    assert v[0] == pytest.approx(math.log(102 / 99) ** 2 / (4 * L2))


def test_garman_klass_with_overnight_term():
    v = realized.garman_klass_var(O, H, Lo, C)
    assert np.isnan(v[0])
    gk = 0.5 * math.log(103 / 100) ** 2 - (2 * L2 - 1) * math.log(100 / 101) ** 2
    assert v[1] == pytest.approx(math.log(101 / 101) ** 2 + gk)
    gk2 = 0.5 * math.log(102 / 98) ** 2 - (2 * L2 - 1) * math.log(101 / 100) ** 2
    assert v[2] == pytest.approx(math.log(100 / 100) ** 2 + gk2)


def test_yang_zhang_window_two():
    v = realized.yang_zhang_var(O, H, Lo, C, window=2)
    o = [math.log(101 / 101), math.log(100 / 100)]
    c = [math.log(100 / 101), math.log(101 / 100)]
    def rs(h, l, c_, o_):
        return math.log(h / c_) * math.log(h / o_) + math.log(l / c_) * math.log(l / o_)
    rsm = (rs(103, 100, 100, 101) + rs(102, 98, 101, 100)) / 2
    k = 0.34 / (1.34 + 3 / 1)
    var = lambda a: (a[0] - a[1]) ** 2 / 2
    assert v[2] == pytest.approx(var(o) + k * var(c) + (1 - k) * rsm)


def test_constant_prices_zero_variance():
    s = pd.Series([50.0] * 30)
    assert realized.close_to_close_var(s).dropna().eq(0).all()
    assert realized.parkinson_var(s, s).eq(0).all()
    assert realized.garman_klass_var(s, s, s, s).dropna().eq(0).all()
    assert realized.yang_zhang_var(s, s, s, s, window=5).dropna().eq(0).all()
    assert realized.forward_realized_vol(s, 5).dropna().eq(0).all()


def test_annualize():
    assert realized.annualize(pd.Series([0.0004])).iloc[0] == pytest.approx(math.sqrt(0.0004 * 252))


def test_forward_target_uses_exactly_next_h_days():
    close = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 40))))
    h = 5
    f = realized.forward_realized_vol(close, h)
    r = np.log(close / close.shift(1))
    t = 10
    assert f[t] == pytest.approx(math.sqrt(252 * np.mean(r[t + 1:t + 1 + h] ** 2)))
    # changing the close at t or earlier does not move the target at t's window except via r[t+1]
    c2 = close.copy()
    c2[t + h + 1:] *= 2  # beyond the window end (t+h) only the return at t+h+1 changes
    assert realized.forward_realized_vol(c2, h)[t] == pytest.approx(f[t])
    assert f.iloc[-h:].isna().all()


def test_trailing_vol_is_inclusive_of_t():
    close = pd.Series([100.0, 101.0, 99.0, 102.0])
    r = np.log(close / close.shift(1))
    assert realized.trailing_realized_vol(close, 2)[3] == pytest.approx(
        math.sqrt(252 * (r[2] ** 2 + r[3] ** 2) / 2))


def test_dividend_adjusted_returns_add_the_dividend_back():
    close = pd.Series([100.0, 99.0, 99.5], index=pd.bdate_range("2020-01-06", periods=3))
    div = pd.Series([0.0, 1.0, 0.0], index=close.index)  # ex-date on day 1: the drop is the dividend
    r = realized.log_returns(close, div)
    assert r.iloc[1] == pytest.approx(0.0)
    assert r.iloc[2] == pytest.approx(math.log(99.5 / 99.0))
    assert realized.close_to_close_var(close, div).iloc[1] == pytest.approx(0.0)
    assert realized.log_returns(close).iloc[1] == pytest.approx(math.log(0.99))
