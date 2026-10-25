import math

import numpy as np
import pandas as pd
import pytest

from tests.synthetic import bs_chain
from vrp.vol import implied, surface

DATE = "2020-03-02"
STRIKES = np.arange(80, 121, 2.5)


def test_black_scholes_textbook_value():
    # Hull: S=42, K=40, r=10%, sigma=20%, T=0.5 -> call 4.76, put 0.81
    F = 42 * math.exp(0.1 * 0.5)
    assert implied.bs_price(F, 40, 0.5, 0.2, 0.1, "C") == pytest.approx(4.759, abs=1e-3)
    assert implied.bs_price(F, 40, 0.5, 0.2, 0.1, "P") == pytest.approx(0.8086, abs=1e-3)
    assert implied.bs_vega(F, 40, 0.5, 0.2, 0.1) > 0


@pytest.mark.parametrize("K", [70, 90, 100, 110, 140])
@pytest.mark.parametrize("T", [5 / 365, 0.1, 0.5])
@pytest.mark.parametrize("right", ["C", "P"])
def test_iv_round_trip(K, T, right):
    p = implied.bs_price(100.0, K, T, 0.27, 0.03, right)
    disc = math.exp(-0.03 * T)
    intrinsic = disc * (max(100.0 - K, 0.0) if right == "C" else max(K - 100.0, 0.0))
    if p < 1e-8 or p - intrinsic < 1e-6:
        pytest.skip("price carries no vol information (deep in the money / worthless)")
    assert implied.implied_vol(p, 100.0, K, T, 0.03, right) == pytest.approx(0.27, abs=1e-5)


def test_price_below_intrinsic_has_no_iv():
    assert math.isnan(implied.implied_vol(5.0, 100.0, 90.0, 0.25, 0.0, "C"))  # intrinsic 10
    assert math.isnan(implied.implied_vol(1.0, 100.0, 100.0, 0.0, 0.0, "C"))


def test_implied_forward_recovers_input_forward():
    day = bs_chain(DATE, 100.0, 0.2, [30], STRIKES, r=0.04, dividends=[(10, 0.5)])
    T = 30 / 365
    F_true = (100 - 0.5 * math.exp(-0.04 * 10 / 365)) * math.exp(0.04 * T)
    assert implied.implied_forward(day, 0.04, T) == pytest.approx(F_true, abs=1e-6)


def _spot(day, r, dividends=None):
    term = implied.atm_iv_by_expiry(day, r)
    return implied.snapshot_spot(term, DATE, r, dividends)


def test_spot_recovered_without_dividend():
    day = bs_chain(DATE, 101.3, 0.2, [7, 30], STRIKES, r=0.03)
    assert _spot(day, 0.03) == pytest.approx(101.3, abs=1e-6)


def test_spot_recovered_with_dividend_before_expiry():
    divs = [(20, 0.8)]
    day = bs_chain(DATE, 101.3, 0.2, [30, 45], STRIKES, r=0.03, dividends=divs)
    series = pd.Series([0.8], index=[pd.Timestamp(DATE) + pd.Timedelta(days=20)])
    assert _spot(day, 0.03, series) == pytest.approx(101.3, abs=1e-6)
    # a nearer expiry with no dividend is preferred and also recovers the spot
    day2 = bs_chain(DATE, 101.3, 0.2, [10, 30], STRIKES, r=0.03, dividends=divs)
    assert _spot(day2, 0.03, series) == pytest.approx(101.3, abs=1e-6)


def test_atm_iv_recovers_flat_input():
    day = bs_chain(DATE, 100.0, 0.23, [14, 30, 45], STRIKES, r=0.02)
    term = implied.atm_iv_by_expiry(day, 0.02)
    assert term["atm_iv"].tolist() == pytest.approx([0.23] * 3, abs=1e-6)


def test_thirty_day_interpolates_total_variance():
    iv = {21: 0.20, 45: 0.30}
    day = pd.concat([bs_chain(DATE, 100.0, v, [d], STRIKES) for d, v in iv.items()])
    term = implied.atm_iv_by_expiry(day, 0.0)
    wa, wb = 0.2 ** 2 * 21 / 365, 0.3 ** 2 * 45 / 365
    w = wa + (wb - wa) * (30 - 21) / (45 - 21)
    expected = math.sqrt(w / (30 / 365))
    assert implied.constant_maturity_iv(term) == pytest.approx(expected, abs=1e-6)
    assert math.isnan(implied.constant_maturity_iv(term.iloc[:1]))  # no bracketing expiry


def test_thirty_day_exact_expiry():
    day = bs_chain(DATE, 100.0, 0.25, [30, 45], STRIKES)
    term = implied.atm_iv_by_expiry(day, 0.0)
    assert implied.constant_maturity_iv(term) == pytest.approx(0.25, abs=1e-6)


def test_flagged_quotes_are_ignored():
    day = bs_chain(DATE, 100.0, 0.2, [30], STRIKES)
    day.loc[day["strike"] == 100.0, "flag_any"] = True
    term = implied.atm_iv_by_expiry(day, 0.0)
    assert term["atm_iv"].iloc[0] == pytest.approx(0.2, abs=1e-3)


def test_iv30_for_day():
    day = bs_chain(DATE, 100.0, 0.2, [21, 45], STRIKES)
    out = implied.iv30_for_day(day, DATE, 0.0)
    assert out["iv30"] == pytest.approx(0.2, abs=0.01)  # flat in calendar time, not trading time (HAR units)
    assert out["spot"] == pytest.approx(100.0, abs=1e-6)


def test_surface_grid_on_flat_iv_is_flat():
    day = bs_chain(DATE, 100.0, 0.22, [14, 30, 45], STRIKES, r=0.01)
    grid = surface.iv_grid(day, 0.01)
    assert grid.index.tolist() == [14, 30, 45]
    assert np.nanmax(np.abs(grid.to_numpy() - 0.22)) < 1e-4
    assert grid.notna().all(axis=None)


def test_implied_forward_ignores_duplicate_quotes():
    day = bs_chain(DATE, 100.0, 0.2, [30], STRIKES, r=0.04)
    T = 30 / 365
    base = implied.implied_forward(day, 0.04, T)
    assert implied.implied_forward(pd.concat([day, day]), 0.04, T) == pytest.approx(base)


def _flat_trading_variance_term(date, daily_vol, dtes):
    """Term where total variance grows by a constant amount per trading day (weekdays)."""
    rows = []
    for dte in dtes:
        exp = pd.Timestamp(date) + pd.Timedelta(days=dte)
        tdays = implied.trading_days_after(date, exp)
        T = dte / 365
        rows.append({"expiration": exp, "dte": dte, "T": T, "forward": 100.0,
                     "atm_iv": math.sqrt(daily_vol ** 2 * tdays / T), "tdays": tdays})
    return pd.DataFrame(rows)


def _constant_vol_term(date, sigma, expiries, cal):
    """Term for a true annual vol sigma in trading-day units: total variance sigma^2 * tdays / 252."""
    rows = []
    for exp in expiries:
        dte, tdays = (exp - pd.Timestamp(date)).days, implied.trading_days_after(date, exp, cal)
        T = dte / 365
        rows.append({"expiration": exp, "dte": dte, "T": T, "forward": 100.0,
                     "atm_iv": math.sqrt(sigma ** 2 * tdays / 252 / T), "tdays": tdays})
    return pd.DataFrame(rows)


def test_trading_days_after_counts_weekdays_and_holidays():
    from vrp.data.calendar import TradingCalendar
    assert implied.trading_days_after("2020-03-06", "2020-03-09") == 1  # Fri -> Mon
    assert implied.trading_days_after("2020-03-02", "2020-03-06") == 4
    cal = TradingCalendar({pd.Timestamp("2020-03-04").date()}, {})
    assert implied.trading_days_after("2020-03-02", "2020-03-06", cal) == 3


def test_thirty_day_interpolates_in_trading_day_time():
    date = "2020-03-02"  # Monday
    term = _flat_trading_variance_term(date, 0.012, [21, 45])
    target = implied.trading_days_after(date, pd.Timestamp(date) + pd.Timedelta(days=30))
    got = implied.constant_maturity_iv(term, target_tdays=target)
    assert got == pytest.approx(0.012 * math.sqrt(252), rel=1e-9)
    # calendar-time interpolation of the same term is biased (the weekend counts as variance)
    assert implied.constant_maturity_iv(term) != pytest.approx(got, rel=1e-4)


def test_thirty_day_trading_time_respects_holidays():
    from vrp.data.calendar import TradingCalendar
    date = "2020-03-02"
    cal = TradingCalendar({dt for dt in [pd.Timestamp("2020-03-27").date()]}, {})
    day = pd.concat([bs_chain(date, 100.0, v, [d], STRIKES) for d, v in {21: 0.2, 45: 0.3}.items()])
    plain = implied.iv30_for_day(day, date, 0.0)["iv30"]
    holiday = implied.iv30_for_day(day, date, 0.0, calendar=cal)["iv30"]
    assert holiday != pytest.approx(plain, abs=1e-6)


def test_constant_true_vol_gives_the_same_iv30_on_every_weekday_with_friday_expiries():
    from vrp.data.calendar import TradingCalendar
    sigma = 0.2
    cal = TradingCalendar({pd.Timestamp("2020-03-16").date(), pd.Timestamp("2020-04-10").date()}, {})
    fridays = pd.date_range("2020-03-06", "2020-05-29", freq="W-FRI")
    for date in pd.bdate_range("2020-03-02", "2020-04-24"):
        if date in {pd.Timestamp("2020-03-16"), pd.Timestamp("2020-04-10")}:
            continue
        target_dte = pd.Timestamp(date) + pd.Timedelta(days=30)
        lo = fridays[fridays < target_dte][-1]
        hi = fridays[fridays > target_dte][0]
        term = _constant_vol_term(date, sigma, [lo, hi], cal)
        target = implied.trading_days_after(date, target_dte, cal)
        got = implied.constant_maturity_iv(term, target_tdays=target)
        assert got / sigma == pytest.approx(1.0, abs=1e-12), date


def test_thirty_day_exact_expiry_also_annualizes_in_trading_days():
    date = pd.Timestamp("2020-03-02")  # Monday; 30 days out is Wed 2020-04-01
    term = _constant_vol_term(date, 0.2, [date + pd.Timedelta(days=30)], None)
    target = implied.trading_days_after(date, date + pd.Timedelta(days=30))
    assert implied.constant_maturity_iv(term, target_tdays=target) == pytest.approx(0.2, rel=1e-12)
