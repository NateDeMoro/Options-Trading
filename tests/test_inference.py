import numpy as np
import pandas as pd
import pytest

from vrp.analysis import inference


def _noise(n=500, seed=0, scale=0.01):
    return pd.Series(np.random.default_rng(seed).normal(0, scale, n),
                     index=pd.bdate_range("2019-01-02", periods=n))


def test_bootstrap_of_identical_series_is_zero_everywhere():
    r = _noise()
    out = inference.bootstrap_sharpe_diff(r, r, n_boot=200, seed=1)
    assert out["diff"] == 0.0
    assert out["ci_low"] == 0.0 and out["ci_high"] == 0.0


def test_bootstrap_centres_on_observed_diff_and_detects_real_gap():
    base = _noise(1500, seed=2)
    better = base + 0.002  # same noise, higher mean
    out = inference.bootstrap_sharpe_diff(better, base, n_boot=400, seed=3)
    assert out["diff"] > 0 and out["ci_low"] > 0 and out["p_value"] < 0.05


def test_bootstrap_of_independent_noise_straddles_zero():
    out = inference.bootstrap_sharpe_diff(_noise(seed=4), _noise(seed=5), n_boot=400, seed=6)
    assert out["ci_low"] < 0 < out["ci_high"]


def test_bootstrap_is_reproducible_by_seed():
    a, b = _noise(seed=7), _noise(seed=8)
    x = inference.bootstrap_sharpe_diff(a, b, n_boot=100, seed=9)
    y = inference.bootstrap_sharpe_diff(a, b, n_boot=100, seed=9)
    assert x == y


def test_stationary_indices_have_requested_mean_block_length():
    rng = np.random.default_rng(0)
    idx = inference.stationary_indices(100_000, 10.0, rng)
    breaks = (np.diff(idx) != 1) & (np.diff(idx) != -(100_000 - 1))
    assert 1 / breaks.mean() == pytest.approx(10.0, rel=0.1)


def test_block_length_grows_with_autocorrelation():
    rng = np.random.default_rng(0)
    white = rng.normal(size=3000)
    ar = np.zeros(3000)
    for i in range(1, 3000):
        ar[i] = 0.8 * ar[i - 1] + rng.normal()
    assert inference.optimal_block_length(ar) > inference.optimal_block_length(white) >= 1.0


def test_deflated_sharpe_decreases_with_variant_count():
    kw = dict(sr=0.08, var_trials=0.0004, n_obs=1000, skew=0.0, kurt=3.0)
    vals = [inference.deflated_sharpe(n_trials=n, **kw) for n in (1, 5, 50, 500)]
    assert all(a > b for a, b in zip(vals, vals[1:]))
    assert 0 <= min(vals) and max(vals) <= 1


def test_deflated_sharpe_single_trial_is_psr_against_zero():
    p = inference.deflated_sharpe(sr=0.0, n_trials=1, var_trials=0.0, n_obs=500, skew=0.0, kurt=3.0)
    assert p == pytest.approx(0.5)


def test_expected_max_sharpe_grows_with_trials_and_dispersion():
    assert inference.expected_max_sharpe(10, 0.01) < inference.expected_max_sharpe(100, 0.01)
    assert inference.expected_max_sharpe(10, 0.01) < inference.expected_max_sharpe(10, 0.04)
    assert inference.expected_max_sharpe(1, 0.01) == 0.0
