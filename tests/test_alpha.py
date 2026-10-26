import numpy as np
import pandas as pd
import pytest

from vrp import config
from vrp.analysis import alpha

N = 1260


def _world(seed, share=0.3, edge=0.0, n=N, run=10):
    """Always-sell daily excess returns `a` with a persistent vol regime, and a part-time subset `f`
    that holds a random `share` of the days in runs (plus `edge` on the days it holds)."""
    rng = np.random.default_rng(seed)
    regime = np.repeat(np.exp(rng.normal(0, 0.4, n // 60 + 1)), 60)[:n]
    a = rng.normal(0.0004, 0.01, n) * regime
    m = np.repeat(rng.random(n // run + 1) < share, run)[:n]
    idx = pd.bdate_range("2018-01-02", periods=n)
    return pd.Series(m * (a + edge), idx), pd.Series(a, idx), m.mean()


def test_ols_matches_numpy_lstsq():
    f, a, _ = _world(1)
    got_alpha, got_beta = alpha.ols(f.to_numpy(), a.to_numpy())
    coef = np.linalg.lstsq(np.column_stack([np.ones(len(a)), a.to_numpy()]), f.to_numpy(), rcond=None)[0]
    assert (got_alpha, got_beta) == pytest.approx((coef[0], coef[1]))


def test_bootstrap_resamples_day_pairs_jointly():
    idx = pd.bdate_range("2020-01-02", periods=300)
    x = pd.Series(np.random.default_rng(0).normal(size=300), idx)
    y = 2.0 * x + 0.001  # an exact pairing: any broken pair would move alpha or beta
    draws = alpha.bootstrap_alphas(y.to_numpy(), x.to_numpy(), n_boot=50, block=21, seed=3)
    assert draws == pytest.approx(np.full(50, 0.001))


def test_no_skill_part_time_subset_has_zero_alpha_and_beta_near_its_share():
    alphas, betas = [], []
    for s in range(30):
        f, a, share = _world(s, n=2520)
        r = alpha.alpha_test(f, a, n_boot=100, block=63)
        alphas.append(r["alpha_ann"])
        betas.append(r["beta"] - share)
    assert abs(np.mean(alphas)) < 0.01 and abs(np.mean(betas)) < 0.03


def test_no_skill_world_rejects_near_the_nominal_rate_at_the_63_126_rule():
    rej = []
    for s in range(150):
        f, a, _ = _world(1000 + s)
        rej.append(alpha.alpha_result(f, a, n_boot=199, seed=s)["passes"])
    assert np.mean(rej) <= 0.08  # the two-block rule is at most as liberal as one block at 5%


def test_real_skill_gives_positive_alpha_and_power():
    wins, alphas = 0, []
    for s in range(20):
        f, a, _ = _world(2000 + s, share=0.5, edge=0.004)
        r = alpha.alpha_result(f, a, n_boot=199, seed=s)
        alphas.append(r["alpha_ann"])
        wins += bool(r["passes"])
    assert min(alphas) > 0 and wins >= 14


def test_pass_needs_both_blocks_and_ignores_the_21_sensitivity():
    assert config.ALPHA_PASS_BLOCKS == (63, 126) and config.ALPHA_SENSITIVITY_BLOCKS == (21,)
    assert alpha.passes({63: 0.01, 126: 0.04, 21: 0.9}) is True
    assert alpha.passes({63: 0.01, 126: 0.06, 21: 0.001}) is False
    assert alpha.passes({63: 0.06, 126: 0.01, 21: 0.001}) is False
    assert alpha.passes({63: float("nan"), 126: 0.01}) is None


def test_result_carries_every_block_and_the_cross_checks():
    f, a, _ = _world(5, share=0.5, edge=0.004)
    r = alpha.alpha_result(f, a, n_boot=99, seed=0)
    assert {"p_value", "p_block_21", "p_block_126", "passes", "alpha_ann", "beta", "se", "se_hac", "ir",
            "n_obs", "block_too_long"} <= set(r)
    assert r["se"] > 0 and r["se_hac"] > 0 and r["ir"] > 0 and r["block_too_long"] is False


def test_hac_se_is_close_to_the_classical_se_for_iid_data():
    rng = np.random.default_rng(4)
    x = rng.normal(size=4000)
    y = 0.3 * x + rng.normal(size=4000)
    a_hat, b_hat = alpha.ols(y, x)
    resid = y - a_hat - b_hat * x
    classic = np.sqrt(resid.var(ddof=2) * (1 / len(x) + x.mean() ** 2 / ((x - x.mean()) ** 2).sum()))
    assert alpha.hac_se_alpha(y, x) == pytest.approx(classic, rel=0.15)


def test_block_at_least_the_number_of_days_gives_nan_and_no_pass():
    f, a, _ = _world(6, n=100)
    r = alpha.alpha_test(f, a, n_boot=50, block=100)
    assert np.isnan(r["p_value"]) and np.isnan(r["se"]) and r["block_too_long"] is True
    res = alpha.alpha_result(f, a, n_boot=50)  # the 126-day block exceeds the 100 days
    assert res["passes"] is None and res["block_too_long"] is True


def _daily(f, a, draws):
    frames = []
    for name, params, s in [("always", "p", a), ("filtered", "p|f", f)] + draws:
        frames.append(pd.DataFrame({"date": s.index, "ticker": "COMBINED", "strategy": name,
                                    "params": params, "ret_excess": s.to_numpy()}))
    return pd.concat(frames, ignore_index=True)


def test_alpha_results_rank_the_filter_among_common_shift_draws():
    f, a, _ = _world(7, share=0.5, edge=0.004)
    rng = np.random.default_rng(0)
    draws = [("random_common", f"p|f|seed={i}", pd.Series(np.roll(f.to_numpy(), int(rng.integers(50, 1000))) * 0
                                                         + (a * (rng.random(len(a)) < 0.5)).to_numpy(), f.index))
             for i in range(20)]
    res = alpha.alpha_results(_daily(f, a, draws), n_boot=49)
    assert res["rank"]["n_random"] == 20 and 1 / 21 <= res["rank"]["rank_share"] <= 0.2  # real skill ranks near the top
    assert res["primary"]["alpha_ann"] > 0 and res["tickers"] == {}
    assert alpha.alpha_results(_daily(f, a, []), n_boot=49)["rank"] is None
