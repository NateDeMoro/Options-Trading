import numpy as np
import pandas as pd
import pytest

from tests.synthetic import gbm_ohlc
from vrp.vol import har


def test_fit_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(-1.5, 0.3, size=(6000, 3)), columns=har.FEATURES)
    y = pd.Series(0.2 + X.to_numpy() @ np.array([0.3, 0.4, 0.2]) + rng.normal(0, 0.1, 6000))
    m = har.fit_har(X, y)
    assert m.intercept == pytest.approx(0.2, abs=0.05)
    assert m.coefs == pytest.approx([0.3, 0.4, 0.2], abs=0.03)
    assert m.sigma2 == pytest.approx(0.01, rel=0.1)


def test_lag_features_use_only_past_values():
    close = gbm_ohlc(200, seed=2)["close"]
    f = har.har_features(close)
    c2 = close.copy()
    c2.iloc[150:] *= 1.3
    f2 = har.har_features(c2)
    pd.testing.assert_frame_equal(f.iloc[:150], f2.iloc[:150])
    assert f.iloc[:22].isna().any(axis=None)  # monthly window needs history


def test_zero_variance_day_is_finite():
    close = pd.Series([100.0] * 40)
    f = har.har_features(close).dropna()
    assert np.isfinite(f.to_numpy()).all()
    assert f["lag_d"].iloc[0] == pytest.approx(np.log(har.config.HAR_VOL_FLOOR))
    assert np.isfinite(har.har_target(close, 5).dropna()).all()


def test_bias_correction_applied_on_back_transform():
    m = har.HarModel(0.0, np.array([0.0, 0.0, 0.0]), 0.25, 100)
    X = pd.DataFrame([[0.0, 0.0, 0.0]], columns=har.FEATURES)
    assert har.predict(m, X).iloc[0] == pytest.approx(np.exp(0.125))
    assert har.predict_log(m, X).iloc[0] == 0.0


def test_live_features_swap_only_day_t_close_for_the_snapshot_spot():
    close = gbm_ohlc(200, seed=4)["close"]
    base = har.har_features(close)
    live = har.har_live_features(close, close)  # spot equal to the close: same features
    pd.testing.assert_frame_equal(base.iloc[30:], live.iloc[30:], check_exact=False)
    t = close.index[100]
    spot = close.copy()
    spot.loc[t] *= 1.04
    moved = har.har_live_features(close, spot)
    assert (moved.loc[t] != live.loc[t]).all()
    assert moved.drop(t).equals(live.drop(t))  # only day t's own row changes
    c2 = close.copy()
    c2.loc[t] *= 1.3  # the official close of day t is irrelevant to day t's live row
    assert (har.har_live_features(c2, spot).loc[t] == moved.loc[t]).all()


def test_live_features_are_nan_without_a_spot():
    close = gbm_ohlc(100, seed=5)["close"]
    live = har.har_live_features(close, close.drop(close.index[60]))
    assert live.iloc[60].isna().all() and live.iloc[61:].notna().all(axis=None)


def test_predict_var_is_expected_variance_of_lognormal_vol():
    m = har.HarModel(np.log(0.2), np.array([0.0, 0.0, 0.0]), 0.09, 100)
    X = pd.DataFrame([[0.0, 0.0, 0.0]], columns=har.FEATURES)
    assert har.predict_var(m, X).iloc[0] == pytest.approx(0.2 ** 2 * np.exp(2 * 0.09))
    assert har.predict_var(m, X).iloc[0] > har.predict(m, X).iloc[0] ** 2
