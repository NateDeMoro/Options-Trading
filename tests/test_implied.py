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


def test_spot_recovered_with_dividend_before_expiry_using_the_last_paid_amount():
    divs = [(20, 0.7)]  # the chain embeds the 0.7 the last paid dividend predicts ...
    day = bs_chain(DATE, 101.3, 0.2, [30, 45], STRIKES, r=0.03, dividends=divs)
    ex = pd.Timestamp(DATE) + pd.Timedelta(days=20)
    # ... while 0.8 is what will really be paid: estimating from the realized amount would miss
    series = pd.Series([0.7, 0.8], index=[pd.Timestamp("2020-01-02"), ex])
    assert _spot(day, 0.03, series) == pytest.approx(101.3, abs=1e-6)
    wrong = pd.Series([0.8], index=[ex])  # nothing paid yet: the dividend is ignored, never read ahead
    assert _spot(day, 0.03, wrong) == pytest.approx(101.3 - 0.7 * math.exp(-0.03 * 20 / 365), abs=1e-4)


def test_spot_uses_only_dividends_already_paid_as_of_the_date():
    divs = [(20, 0.7)]
    day = bs_chain(DATE, 101.3, 0.2, [30, 45], STRIKES, r=0.03, dividends=divs)
    ex = pd.Timestamp(DATE) + pd.Timedelta(days=20)
    a = pd.Series([0.7, 0.8], index=[pd.Timestamp("2020-01-02"), ex])
    b = pd.Series([0.7, 5.0], index=[pd.Timestamp("2020-01-02"), ex])  # a different future amount
    assert _spot(day, 0.03, a) == _spot(day, 0.03, b)


def test_spot_is_the_median_of_the_three_nearest_expiries_at_least_a_week_out():
    r, rows = 0.0, []
    for dte, s in ((3, 105.0), (10, 101.0), (17, 100.0), (24, 100.2), (31, 90.0)):
        rows.append(bs_chain(DATE, s, 0.2, [dte], STRIKES, r=r))
    day = pd.concat(rows, ignore_index=True)
    # the 3-day expiry is skipped (inside 7 days); the 10, 17, 24 day spots 101.0, 100.0, 100.2 -> median
    assert _spot(day, r) == pytest.approx(100.2, abs=1e-6)


def test_spot_falls_back_to_the_nearest_expiry_when_all_are_inside_a_week():
    day = bs_chain(DATE, 100.7, 0.2, [3, 5], STRIKES, r=0.0)
    assert _spot(day, 0.0) == pytest.approx(100.7, abs=1e-6)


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


def test_unscheduled_closure_counts_only_from_its_announcement_date():
    from vrp.data.calendar import TradingCalendar
    closure = pd.Timestamp("2018-12-05").date()
    cal = TradingCalendar({closure}, {}, unscheduled={closure: pd.Timestamp("2018-12-01").date()})
    # Mon 11-26 -> Fri 12-07: nine weekdays after the 26th, the closure is one of them
    assert implied.trading_days_after("2018-11-26", "2018-12-07", cal) == 9  # not yet announced
    assert implied.trading_days_after("2018-12-03", "2018-12-07", cal) == 3  # announced: 4,6,7
    assert implied.trading_days_after("2018-12-01", "2018-12-07", cal) == 4  # announced that day: 3,4,6,7
    assert cal.is_trading_day(closure) is False  # the historical record still has the market shut
    plain = TradingCalendar({pd.Timestamp("2018-11-22").date()}, {}, unscheduled={closure: closure})
    assert implied.trading_days_after("2018-11-19", "2018-11-23", plain) == 3  # scheduled holidays count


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


def test_spot_dividend_estimate_is_the_median_of_the_last_four_paid():
    idx = pd.to_datetime(["2019-03-01", "2019-06-01", "2019-09-01", "2019-12-01", "2020-01-02"])
    ex = pd.Timestamp(DATE) + pd.Timedelta(days=20)
    series = pd.Series([0.5, 0.5, 0.865, 0.5, 0.5], index=idx)  # one irregular payment in the window
    series[ex] = 9.0  # future amount: never read
    out = implied._estimated_dividends(series, pd.Timestamp(DATE), pd.Timestamp(DATE) + pd.Timedelta(days=30))
    assert len(out) == 1 and out[0][1] == pytest.approx(0.5)  # last four paid: .865 .5 .5 .5 -> median .5
    older = pd.Series([0.4, 0.5, 0.6, 0.865, 0.7], index=idx)
    older[ex] = 9.0
    assert implied._estimated_dividends(older, pd.Timestamp(DATE), ex)[0][1] == pytest.approx(0.65)
