import numpy as np
import pandas as pd
import pytest

from vrp import config
from vrp.vol import evaluate


def test_error_metrics_match_hand_values():
    r, f = np.array([0.2, 0.3]), np.array([0.1, 0.4])
    assert evaluate.rmse(r, f) == pytest.approx(0.1)
    assert evaluate.mae(r, f) == pytest.approx(0.1)
    ratio = np.array([0.04 / 0.01, 0.09 / 0.16])
    assert evaluate.qlike(r, f) == pytest.approx(np.mean(ratio - np.log(ratio) - 1))


def test_qlike_penalizes_under_forecast_more():
    assert evaluate.qlike([0.2], [0.15]) > evaluate.qlike([0.2], [0.25])
    assert evaluate.qlike([0.2], [0.2]) == pytest.approx(0.0)


def test_perfect_forecast_gives_intercept_zero_slope_one():
    x = np.random.default_rng(0).uniform(0.1, 0.4, 300)
    mz = evaluate.mincer_zarnowitz(x, x)
    assert mz["mz_alpha"] == pytest.approx(0.0, abs=1e-9)
    assert mz["mz_beta"] == pytest.approx(1.0)


def test_mz_detects_bias():
    x = np.random.default_rng(1).uniform(0.1, 0.4, 500)
    mz = evaluate.mincer_zarnowitz(0.9 * x + 0.02, x)
    assert mz["mz_beta"] == pytest.approx(0.9)
    assert mz["mz_alpha"] == pytest.approx(0.02)


def test_evaluation_excludes_holdout_and_uses_common_sample():
    dates = pd.date_range(config.HOLDOUT_START - pd.Timedelta(days=60), periods=120)
    rng = np.random.default_rng(2)
    real = rng.uniform(0.1, 0.3, len(dates))
    df = pd.DataFrame({"date": dates, "ticker": "SPY", "realized": real,
                       "har": real + 0.01, "rv21": real + 0.02, "iv30": real + 0.03})
    df.loc[:5, "iv30"] = np.nan  # shrinks the common sample for every model
    res = evaluate.evaluate_forecasts(df)
    n_pre = int((dates < pd.Timestamp(config.HOLDOUT_START)).sum()) - 6
    assert (res["n"] == n_pre).all()
    assert set(res["model"]) == {"har", "rv21", "iv30"}
    har = res[res["model"] == "har"].iloc[0]
    assert har["rmse"] == pytest.approx(0.01)


def test_missing_model_is_skipped():
    dates = pd.date_range("2020-01-01", periods=50)
    real = np.linspace(0.1, 0.3, 50)
    df = pd.DataFrame({"date": dates, "ticker": "SPY", "realized": real, "har": real,
                       "rv21": real, "iv30": np.nan})
    assert set(evaluate.evaluate_forecasts(df)["model"]) == {"har", "rv21"}


def test_qlike_finite_when_realized_is_zero():
    assert np.isfinite(evaluate.qlike([0.0, 0.2], [0.2, 0.2]))


def test_qlike_uses_expected_variance_when_given():
    r, f = np.array([0.2, 0.3]), np.array([0.2, 0.2])
    var = f ** 2 * np.exp(0.09)  # the log-normal model's expected variance exceeds f^2
    ratio = r ** 2 / var
    assert evaluate.qlike(r, f, var) == pytest.approx(np.mean(ratio - np.log(ratio) - 1))
    assert evaluate.qlike(r, f, var) != pytest.approx(evaluate.qlike(r, f))


def test_har_scored_with_its_variance_column():
    dates = pd.date_range("2020-01-01", periods=60)
    real = np.linspace(0.15, 0.25, 60)
    df = pd.DataFrame({"date": dates, "ticker": "SPY", "realized": real, "har": real,
                       "har_var": real ** 2 * np.exp(0.2), "rv21": real, "iv30": real})
    res = evaluate.evaluate_forecasts(df).set_index("model")["qlike"]
    assert res["har"] == pytest.approx(evaluate.qlike(real, real, real ** 2 * np.exp(0.2)))
    assert res["rv21"] == pytest.approx(0.0, abs=1e-12)  # no variance column: squared vol
