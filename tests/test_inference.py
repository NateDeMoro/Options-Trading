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


def _ar1(phi, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n + 200)
    x = np.zeros(n + 200)
    for i in range(1, n + 200):
        x[i] = phi * x[i - 1] + e[i]
    return x[200:]


def test_politis_white_estimate_rises_with_persistence_and_is_near_one_for_white_noise():
    mean = lambda phi: np.mean([inference.optimal_block_length(_ar1(phi, seed=s)) for s in range(12)])
    b = {phi: mean(phi) for phi in (0.0, 0.3, 0.5, 0.7, 0.9)}
    assert b[0.0] < 2.5
    assert b[0.0] < b[0.3] < b[0.5] < b[0.7] < b[0.9]
    # theory for AR(1) with the stationary bootstrap: (2 phi / ((1 - phi)(1 + phi)))^(2/3) n^(1/3)
    for phi in (0.5, 0.9):
        theory = (2 * phi / ((1 - phi) * (1 + phi))) ** (2 / 3) * 2000 ** (1 / 3)
        assert b[phi] == pytest.approx(theory, rel=0.3)


def test_block_length_cap_is_the_politis_white_cap_not_sqrt_n():
    x = _ar1(0.97, n=3000, seed=1)
    cap = np.ceil(min(3 * np.sqrt(3000), 3000 / 3))
    got = inference.optimal_block_length(x)
    assert 1.0 <= got <= cap and got > np.sqrt(3000)  # a sqrt(n) cap would clip this series


def test_bootstrap_p_value_is_never_exactly_zero_and_has_one_sided_bound():
    base = _noise(1500, seed=2)
    out = inference.bootstrap_sharpe_diff(base + 0.01, base, n_boot=100, seed=3)
    assert out["p_value"] == pytest.approx(1 / 101)  # +1 correction: (1 + 0) / (1 + draws)
    assert out["ci_low_1s"] > 0 and out["ci_low_1s"] >= out["ci_low"]  # one-sided bound is tighter


def test_deflated_sharpe_no_longer_contradicts_the_bootstrap_when_skipped_trades_pay():
    """The filter skips profitable but wild trades: higher Sharpe than always-sell, negative active mean."""
    rng = np.random.default_rng(0)
    n = 2000
    skip = rng.random(n) < 0.3
    trade = np.where(skip, rng.normal(0.0003, 0.03, n), rng.normal(0.0008, 0.005, n))
    idx = pd.bdate_range("2016-01-04", periods=n)
    always = pd.Series(trade, index=idx)
    filtered = pd.Series(np.where(skip, 0.0, trade), index=idx)
    boot = inference.bootstrap_sharpe_diff(filtered, always, n_boot=300, seed=1)
    assert boot["diff"] > 0 and boot["p_value"] < 0.05
    assert (filtered - always).mean() < 0  # the skipped trades earned money
    wrong = inference.deflated_from_series(filtered - always, 10, 0.0001)  # the old input
    right = inference.deflated_from_series(filtered, 10, 0.0001)
    assert wrong["dsr"] < 0.5 < 0.95 < right["dsr"]
    assert right["sr_daily"] == pytest.approx(filtered.mean() / filtered.std(ddof=1))
    assert right["n_trials"] == 10


def test_sharpe_vs_zero_detects_positive_mean_and_not_noise():
    good = _noise(1500, seed=2) + 0.002
    out = inference.bootstrap_sharpe_vs_zero(good, n_boot=300, seed=1)
    assert out["diff"] == pytest.approx(good.mean() / good.std(ddof=1) * np.sqrt(252))
    assert out["p_value"] < 0.05 and out["ci_low_1s"] > 0
    null = inference.bootstrap_sharpe_vs_zero(_noise(1500, seed=3), n_boot=300, seed=1)
    assert null["p_value"] > 0.05 and null["ci_low"] < 0 < null["ci_high"]


def test_studentized_test_is_calibrated_on_fat_tailed_returns():
    rejects = 0
    for seed in range(80):
        r = pd.Series(np.random.default_rng(seed).standard_t(3, 250) * 0.01,
                      index=pd.bdate_range("2019-01-02", periods=250))
        rejects += inference.bootstrap_sharpe_vs_zero(r, n_boot=100, seed=seed)["p_value"] < 0.05
    assert rejects / 80 <= 0.14  # nominal 5%; the percentile bootstrap ran 13-29% over-confident


def test_effective_sample_size_is_n_for_independent_returns_and_smaller_when_autocorrelated():
    iid = _noise(1500, seed=4)
    out = inference.bootstrap_sharpe_vs_zero(iid, n_boot=300, seed=1)
    assert 0.6 * 1500 < out["n_eff"] < 1.6 * 1500 and out["n_obs"] == 1500
    ar = pd.Series(_ar1(0.6, n=1500, seed=5) * 0.01, index=iid.index) + 0.0003
    out_ar = inference.bootstrap_sharpe_vs_zero(ar, n_boot=300, seed=1)
    assert out_ar["n_eff"] < 0.7 * 1500 and out_ar["se"] > 0 and out_ar["se_hac"] > 0


def test_deflated_sharpe_uses_the_effective_sample_size():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.0006, 0.01, 1500))
    full = inference.deflated_from_series(r, 10, 0.0001)
    cut = inference.deflated_from_series(r, 10, 0.0001, n_eff=300)
    assert full["dsr_n_obs"] == 1500 and cut["dsr_n_obs"] == 300
    assert cut["dsr"] < full["dsr"]
    assert inference.deflated_from_series(r, 10, 0.0001, n_eff=5000)["dsr_n_obs"] == 1500  # capped at n
