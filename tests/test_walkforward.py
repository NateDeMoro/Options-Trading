import numpy as np
import pandas as pd

from vrp import config
from vrp.vol import walkforward
from tests.synthetic import gbm_ohlc

H = 21
OHLC = gbm_ohlc(1400, vol=0.2, seed=3)


def test_gap_rule_no_target_window_past_refit():
    res = walkforward.walk_forward(OHLC)
    f = res.fits
    assert len(f) > 0
    assert (f["last_target_end"] < f["refit_date"]).all()


def test_no_forecast_before_min_training():
    res = walkforward.walk_forward(OHLC)
    first = res.forecasts["har_forecast"].first_valid_index()
    pos = OHLC.index.get_loc(first)
    assert pos >= config.HAR_MIN_TRAIN_ROWS + H + 22 - 1
    assert res.fits["n_train"].min() >= config.HAR_MIN_TRAIN_ROWS


def test_refits_happen_monthly():
    res = walkforward.walk_forward(OHLC)
    months = res.fits["refit_date"].dt.to_period("M")
    assert months.is_unique
    assert (months.diff().dropna().map(lambda x: x.n) == 1).all()
    first_days = OHLC.index.to_series().groupby(OHLC.index.to_period("M")).first()
    assert set(res.fits["refit_date"]) <= set(first_days)


def test_forecast_uses_ohlc_only_through_previous_day():
    base = walkforward.walk_forward(OHLC).forecasts
    j = 1200
    alt = OHLC.copy()
    alt.iloc[j:] = alt.iloc[j:] * 1.5  # change day j close (and everything after)
    alt2 = walkforward.walk_forward(alt).forecasts
    cols = ["har_forecast", "error_band", "rv_trailing"]
    pd.testing.assert_frame_equal(base[cols].iloc[: j + 1], alt2[cols].iloc[: j + 1])
    assert base["har_forecast"].iloc[j] > 0


def test_error_band_only_uses_closed_outcomes_and_min_count():
    res = walkforward.walk_forward(OHLC).forecasts
    err = res["realized_fwd"] - res["har_forecast"]
    j = res["error_band"].dropna().index[5]
    pos = OHLC.index.get_loc(j)
    usable = err.iloc[: pos - H + 1].dropna().iloc[-config.BAND_WINDOW:]
    assert len(usable) >= config.BAND_MIN_ERRORS
    assert np.isclose(res["error_band"].iloc[pos], usable.std())
    # band missing until BAND_MIN_ERRORS closed errors exist
    first_fc = OHLC.index.get_loc(res["har_forecast"].first_valid_index())
    first_band = OHLC.index.get_loc(res["error_band"].first_valid_index())
    assert first_band == first_fc + H + config.BAND_MIN_ERRORS - 1
