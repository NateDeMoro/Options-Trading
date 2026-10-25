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
