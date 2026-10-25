import numpy as np
import pandas as pd
import pytest

from tests.synthetic import gbm_ohlc
from vrp import config
from vrp.vol import walkforward

H = 21
OHLC = gbm_ohlc(1400, vol=0.2, seed=3)
SPOT = OHLC["close"]  # the 15:45 spot; a perturbed copy is used where a test needs it to differ


def _wf(ohlc=OHLC, spot=None, **kw):
    return walkforward.walk_forward(ohlc, SPOT if spot is None else spot, **kw)


def test_gap_rule_no_target_window_past_refit():
    f = _wf().fits
    assert len(f) > 0
    assert (f["last_target_end"] < f["refit_date"]).all()


def test_no_forecast_before_min_training():
    res = _wf()
    first = res.forecasts["har_forecast"].first_valid_index()
    pos = OHLC.index.get_loc(first)
    assert pos >= config.HAR_MIN_TRAIN_ROWS + H + 22 - 1
    assert res.fits["n_train"].min() >= config.HAR_MIN_TRAIN_ROWS


def test_refits_happen_monthly():
    res = _wf()
    months = res.fits["refit_date"].dt.to_period("M")
    assert months.is_unique
    assert (months.diff().dropna().map(lambda x: x.n) == 1).all()
    first_days = OHLC.index.to_series().groupby(OHLC.index.to_period("M")).first()
    assert set(res.fits["refit_date"]) <= set(first_days)


def test_forecast_follows_the_1545_spot_not_the_official_close():
    base = _wf().forecasts
    t = base["har_forecast"].dropna().index[150]
    # changing day t's 15:45 spot changes the forecast on day t
    spot = SPOT.copy()
    spot.loc[t] *= 1.05
    moved = _wf(spot=spot).forecasts
    assert moved.loc[t, "har_forecast"] != base.loc[t, "har_forecast"]
    assert moved.loc[t, "rv_trailing"] != base.loc[t, "rv_trailing"]
    # changing day t's official close (spot held fixed) does not
    alt = OHLC.copy()
    alt.loc[t, ["close", "high", "low"]] *= 1.2
    same = _wf(alt).forecasts
    for col in ("har_forecast", "rv_trailing", "har_var"):
        assert same.loc[t, col] == base.loc[t, col]
    pd.testing.assert_series_equal(same["har_forecast"].loc[:t], base["har_forecast"].loc[:t])
    # error band at t holds only outcomes closed by t-1: unchanged too
    assert same.loc[t, "error_band"] == base.loc[t, "error_band"] or (
        np.isnan(same.loc[t, "error_band"]) and np.isnan(base.loc[t, "error_band"]))


def test_day_without_a_spot_gets_no_forecast():
    base = _wf().forecasts
    t = base["har_forecast"].dropna().index[40]
    fc = _wf(spot=SPOT.drop(t)).forecasts
    assert np.isnan(fc.loc[t, "har_forecast"]) and np.isnan(fc.loc[t, "rv_trailing"])
    assert fc["har_forecast"].notna().sum() == base["har_forecast"].notna().sum() - 1


def test_target_is_the_vol_of_the_21_returns_after_the_decision_day():
    fc = _wf().forecasts
    t = fc["har_forecast"].dropna().index[100]
    pos = OHLC.index.get_loc(t)
    c = OHLC["close"].to_numpy()
    r = np.concatenate([[np.nan], np.log(c[1:] / c[:-1])])  # r[i] is the return of day i
    expected = np.sqrt(252 * np.mean(r[pos + 1:pos + 1 + H] ** 2))
    assert np.isclose(fc.loc[t, "realized_fwd"], expected)


def test_trailing_vol_includes_the_1545_return():
    fc = _wf().forecasts
    t = fc["har_forecast"].dropna().index[100]
    pos = OHLC.index.get_loc(t)
    c = OHLC["close"].to_numpy()
    r = np.concatenate([[np.nan], np.log(c[1:] / c[:-1])])
    expected = np.sqrt(252 * np.mean(r[pos - H + 1:pos + 1] ** 2))  # days pos-H+1 .. pos
    assert np.isclose(fc.loc[t, "rv_trailing"], expected)


def test_har_variance_exceeds_squared_expected_vol_by_exp_sigma2():
    res = _wf()
    fc = res.forecasts.dropna(subset=["har_forecast"])
    ratio = fc["har_var"] / fc["har_forecast"] ** 2
    assert (ratio > 1).all()
    t = fc.index[0]
    sig2 = res.fits.loc[res.fits["refit_date"] <= t, "sigma2"].iloc[-1]
    assert np.isclose(ratio.loc[t], np.exp(sig2))


def test_error_band_only_uses_closed_outcomes_and_min_count():
    res = _wf().forecasts
    err = res["realized_fwd"] - res["har_forecast"]
    j = res["error_band"].dropna().index[5]
    pos = OHLC.index.get_loc(j)
    # at 15:45 on day j the closes through j-1 are known: error i is usable iff i + H <= j - 1
    usable = err.iloc[: pos - H].dropna().iloc[-config.BAND_WINDOW:]
    assert len(usable) >= config.BAND_MIN_ERRORS
    assert np.isclose(res["error_band"].iloc[pos], usable.std())
    first_fc = OHLC.index.get_loc(res["har_forecast"].first_valid_index())
    first_band = OHLC.index.get_loc(res["error_band"].first_valid_index())
    assert first_band == first_fc + H + config.BAND_MIN_ERRORS


def test_error_band_ignores_an_outcome_that_closes_on_the_forecast_day():
    base = _wf().forecasts
    j = base["error_band"].dropna().index[10]
    pos = OHLC.index.get_loc(j)
    alt = OHLC.copy()
    alt.iloc[pos:] = alt.iloc[pos:] * 1.5  # the official closes of day j and later
    new = _wf(alt, SPOT).forecasts
    assert new.loc[j, "error_band"] == base.loc[j, "error_band"]


def test_dividend_adjusted_returns_remove_the_ex_dividend_drop():
    ex = OHLC.index[1000]
    dropped = OHLC["close"].copy()
    dropped.iloc[1000:] = dropped.iloc[1000:] - 1.0  # price falls by the dividend on the ex-date
    with_div = OHLC.assign(close=dropped, dividends_adj=0.0)
    with_div.loc[ex, "dividends_adj"] = 1.0
    no_div = with_div.assign(dividends_adj=0.0)
    clean = _wf().forecasts["rv_trailing"].loc[ex]  # the same path with no dividend drop
    a = _wf(with_div, dropped).forecasts["rv_trailing"].loc[ex]
    b = _wf(no_div, dropped).forecasts["rv_trailing"].loc[ex]
    assert a == pytest.approx(clean)  # adding the dividend back recovers the clean return
    assert b != pytest.approx(clean, rel=1e-6)  # without it the drop counts as volatility
