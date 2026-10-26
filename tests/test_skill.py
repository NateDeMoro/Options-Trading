import numpy as np
import pandas as pd
import pytest

from vrp.analysis import skill


def _world(beta, n_dates=300, seed=0, tickers=("XLE", "XLF", "XLK"), offsets=(0.0, 0.5, -0.4), noise=1.0,
           noises=None):
    """One position per ticker per date; return on premium = ticker level + beta * band_z + noise
    (`noises`: one noise scale per ticker, overriding `noise`)."""
    rng = np.random.default_rng(seed)
    noises = noises or (noise,) * len(tickers)
    dates = pd.bdate_range("2019-01-02", periods=n_dates)
    rows = []
    for t, off, nz in zip(tickers, offsets, noises):
        z = rng.normal(size=n_dates)
        ret = off + beta * z + rng.normal(scale=nz, size=n_dates)
        rows.append(pd.DataFrame({"ticker": t, "entry_date": dates, "ret": ret, "band_z": z}))
    return pd.concat(rows, ignore_index=True).sort_values(["entry_date", "ticker"]).reset_index(drop=True)


def test_fixed_effects_slope_ignores_ticker_levels():
    df = _world(0.3, n_dates=2000, offsets=(0.0, 5.0, -4.0))
    assert skill.fe_slope(df) == pytest.approx(0.3, abs=0.05)
    shifted = df.assign(band_z=df["band_z"] + df["ticker"].map({"XLE": 0, "XLF": 3, "XLK": -3}))
    assert skill.fe_slope(shifted) == pytest.approx(skill.fe_slope(df), abs=1e-9)  # levels are absorbed


def test_skilled_world_gives_a_significant_positive_slope():
    res = skill.skill_test(_world(0.25, n_dates=500), n_boot=500, seed=1)
    assert res["slope"] == pytest.approx(0.25, abs=0.08)
    assert res["p_value"] < 0.05
    assert res["n_positions"] == 1500 and res["n_dates"] == 500


def test_no_skill_world_has_zero_slope_and_rejects_near_the_nominal_rate():
    rejects, slopes = 0, []
    for seed in range(60):
        res = skill.skill_test(_world(0.0, n_dates=250, seed=seed), n_boot=300, seed=seed)
        slopes.append(res["slope"])
        rejects += res["p_value"] < 0.05
    assert abs(np.mean(slopes)) < 0.02
    assert rejects / 60 <= 0.15  # nominal 5%; 60 seeds allow some slack


def test_resampling_keeps_same_date_positions_together_in_consecutive_blocks():
    df = _world(0.0, n_dates=60)
    rng = np.random.default_rng(3)
    out = skill.resample_positions(df, block=7, rng=rng)
    for _, g in out.groupby("draw"):
        assert g["entry_date"].nunique() == 1 and sorted(g["ticker"]) == ["XLE", "XLF", "XLK"]
        src = df[df["entry_date"] == g["entry_date"].iloc[0]].sort_values("ticker")
        assert np.allclose(g.sort_values("ticker")["ret"], src["ret"])
    assert out["draw"].nunique() == 60
    dates = np.sort(df["entry_date"].unique())
    pos = pd.Series(range(60), index=dates)
    slots = out.drop_duplicates("draw")["entry_date"].map(pos).to_numpy()
    steps = np.diff(slots[:7]) % 60  # the first block runs over consecutive dates
    assert (steps == 1).all()


def test_vectorized_bootstrap_matches_resampled_regressions():
    df = _world(0.2, n_dates=80)
    fast = skill.bootstrap_slopes(df, n_boot=5, block=10, seed=11)
    rng = np.random.default_rng(11)
    slow = []
    for _ in range(5):
        idx = skill.draw_date_indices(80, 10, rng)  # same draws, then the plain regression
        dates = np.sort(df["entry_date"].unique())[idx]
        parts = [df[df["entry_date"] == d] for d in dates]
        slow.append(skill.fe_slope(pd.concat(parts, ignore_index=True), weighted=True))  # weights re-estimated
    assert np.allclose(fast, slow)
    fast_u = skill.bootstrap_slopes(df, n_boot=5, block=10, seed=11, weighted=False)
    assert not np.allclose(fast_u, fast)


def test_effective_n_and_minimum_detectable_slope():
    res = skill.skill_test(_world(0.0, n_dates=400), n_boot=400, seed=2)
    assert 0.4 * res["n_positions"] < res["n_eff"] < 2.0 * res["n_positions"]  # independent world
    assert res["mde_slope"] == pytest.approx((1.6449 + 0.8416) * res["se"], rel=1e-3)
    # one signal and one shock per date shared by all three tickers: about a third of the information
    rng = np.random.default_rng(5)
    z, shock = np.repeat(rng.normal(size=400), 3), np.repeat(rng.normal(size=400), 3)
    base = _world(0.0, n_dates=400)
    clustered = base.assign(band_z=z, ret=shock + rng.normal(scale=0.3, size=1200))
    assert skill.skill_test(clustered, n_boot=400, block=21, seed=2)["n_eff"] < 0.6 * 1200


def test_quintile_table_rises_with_a_skilled_signal():
    qt = skill.quintile_table(_world(0.5, n_dates=600))
    assert list(qt["quintile"]) == [1, 2, 3, 4, 5] and qt["n"].sum() == 1800
    assert qt["ret_mean"].is_monotonic_increasing and qt["band_z_mean"].is_monotonic_increasing


def _positions(df, status="settled"):
    """A positions frame in the shape the engine writes, from a regression sample."""
    return pd.DataFrame({
        "ticker": df["ticker"], "entry_date": df["entry_date"], "strategy": "always",
        "status": status, "contracts": 1.0, "entry_mid_call": 1.0, "entry_mid_put": 1.5,
        "pnl_total": df["ret"] * 250.0, "entry_band_z": df["band_z"],
        "exit_date": df["entry_date"] + pd.Timedelta(days=10)})


def test_position_table_filters_and_computes_return_on_premium():
    df = _world(0.0, n_dates=20)
    pos = _positions(df)
    pos.loc[0, "status"] = "open"
    pos.loc[1, "entry_band_z"] = np.nan
    pos.loc[2, "strategy"] = "filtered"
    out = skill.position_table(pos)
    assert len(out) == len(df) - 3
    ok = skill.position_table(_positions(df))
    assert np.allclose(ok["ret"], df.sort_values(["entry_date", "ticker"])["ret"])  # 250 / (2.5 * 100)
    pos = _positions(df).assign(exit_date=lambda d: d["entry_date"] + pd.Timedelta(days=1))
    cut = skill.position_table(pos, start=df["entry_date"].iloc[30], end=df["entry_date"].iloc[-3] + pd.Timedelta(days=30))
    assert cut["entry_date"].min() >= df["entry_date"].iloc[30] and cut["entry_date"].max() < df["entry_date"].iloc[-3] + pd.Timedelta(days=30)


def test_position_table_refuses_positions_that_exit_on_or_after_the_end():
    df = _world(0.0, n_dates=20)
    end = df["entry_date"].iloc[10]
    pos = _positions(df)
    with pytest.raises(ValueError, match="cannot enter the pre-holdout"):
        skill.position_table(pos.assign(exit_date=end), end=end)
    # an open position (the engine's pre-holdout cut) is dropped, not refused; a late entry is out of scope
    ok = skill.position_table(pos.assign(exit_date=lambda d: d["entry_date"] + pd.Timedelta(days=1),
                                        status=lambda d: np.where(d["entry_date"] >= end - pd.Timedelta(days=3), "open", "settled")),
                              end=end)
    assert len(ok) > 0
    with pytest.raises(ValueError, match="need an exit_date"):
        skill.position_table(pos.assign(exit_date=pd.NaT), end=end)
    with pytest.raises(ValueError, match="exit_date"):
        skill.position_table(pos.drop(columns="exit_date"), end=end)


def test_skill_block_is_the_preregistered_63_with_21_and_126_as_sensitivity():
    from vrp import config
    assert skill.BLOCK == config.SKILL_BLOCK == 63 and config.SKILL_SENSITIVITY_BLOCKS == (21, 126)
    df = pd.concat([_world(0.3, n_dates=300)], ignore_index=True)
    rows, _ = skill.skill_tables(_positions(df), n_boot=100, seed=0)
    r = rows.iloc[0]
    assert r["block"] == 63 and np.isfinite(r["p_block_21"]) and np.isfinite(r["p_block_126"])


def test_skill_tables_pool_the_three_etfs_and_report_spy_separately():
    df = pd.concat([_world(0.3, n_dates=300), _world(0.3, n_dates=300, seed=9, tickers=("SPY",),
                                                    offsets=(0.1,))], ignore_index=True)
    rows, quints = skill.skill_tables(_positions(df), n_boot=200, seed=0)
    assert list(rows["sample"]) == ["pooled", "SPY"]
    assert rows.set_index("sample").loc["pooled", "n_positions"] == 900  # SPY is not in the pool
    assert set(quints["sample"]) == {"pooled", "SPY"}


def test_weighted_slope_matches_a_hand_computed_wls_with_ticker_dummies():
    df = _world(0.3, n_dates=120, noises=(0.5, 1.0, 3.0))
    w = 1.0 / df.groupby("ticker")["ret"].var(ddof=1)
    assert np.allclose(skill.ticker_weights(df), w)
    X = np.column_stack([df["band_z"], *[(df["ticker"] == t).astype(float) for t in ("XLE", "XLF", "XLK")]])
    sw = np.sqrt(df["ticker"].map(w).to_numpy())
    beta = np.linalg.lstsq(X * sw[:, None], df["ret"].to_numpy() * sw, rcond=None)[0]
    assert skill.fe_slope(df, weighted=True) == pytest.approx(beta[0], rel=1e-9)
    assert skill.skill_test(df, n_boot=50)["slope"] == pytest.approx(beta[0], rel=1e-9)
    assert skill.skill_test(df, n_boot=50)["slope_unweighted"] == pytest.approx(skill.fe_slope(df), rel=1e-9)


def test_weights_use_dispersion_only_not_the_signal_return_relationship():
    df = _world(0.0, n_dates=100, noises=(0.5, 1.0, 3.0))
    steep = df.assign(ret=df["ret"] + 5.0 * df["band_z"])  # a huge slope: residual variance unchanged
    flat_w, steep_w = skill.ticker_weights(df), skill.ticker_weights(steep)
    # weights follow the raw variance of ret, so they move with the added signal term
    assert not np.allclose(flat_w, steep_w)
    shifted = df.assign(ret=df["ret"] + df["ticker"].map({"XLE": 10.0, "XLF": -3.0, "XLK": 1.0}))
    assert np.allclose(skill.ticker_weights(shifted), flat_w)  # level shifts do not matter


def test_weighted_test_keeps_nominal_size_in_a_no_skill_world():
    rejects = 0
    for seed in range(120):
        res = skill.skill_test(_world(0.0, n_dates=400, seed=seed, noises=(0.5, 1.0, 3.0)), n_boot=300,
                               block=21, seed=seed)
        rejects += res["p_value"] < 0.05
    assert rejects / 120 <= 0.15  # nominal 5% (about 8-9% measured at this size); slack for 120 seeds


def test_weighting_lowers_slope_spread_when_one_ticker_is_noisy():
    w, u = [], []
    for seed in range(80):
        df = _world(0.2, n_dates=150, seed=seed, noises=(0.5, 0.5, 3.0))
        w.append(skill.fe_slope(df, weighted=True))
        u.append(skill.fe_slope(df))
    assert np.std(w) < 0.8 * np.std(u)
    assert abs(np.mean(w) - 0.2) < 0.03  # still unbiased


def test_quintiles_are_ranked_within_ticker():
    # ticker levels in band_z differ a lot and returns have no slope: pooled raw sorting would
    # show a rising pattern through the ticker levels; within-ticker sorting must not
    df = _world(0.0, n_dates=600, offsets=(-2.0, 0.0, 2.0))
    df["band_z"] = df["band_z"] + df["ticker"].map({"XLE": -5.0, "XLF": 0.0, "XLK": 5.0})
    qt = skill.quintile_table(df)
    assert list(qt["n"]) == [360] * 5  # each ticker contributes 120 to every quintile
    assert qt["ret_mean"].max() - qt["ret_mean"].min() < 0.3
    assert qt["band_z_mean"].between(-1.6, 1.6).all()  # raw band_z means are comparable across quintiles


def test_pass_rule_needs_both_the_63_and_126_blocks_and_ignores_21():
    from vrp import config
    assert config.SKILL_PASS_BLOCKS == (63, 126)
    assert skill.passes(0.01, 0.04) is True
    assert skill.passes(0.01, 0.06) is False  # 63 alone is not enough
    assert skill.passes(0.06, 0.01) is False
    assert skill.passes(float("nan"), 0.01) is None
    rows, _ = skill.skill_tables(_positions(_world(0.4, n_dates=300)), n_boot=100, seed=0)
    r = rows.iloc[0]
    assert skill.passes(r["p_value"], r["p_block_126"]) is True  # p_block_21 is not an argument


def _stats_two_tickers(b_ret, b_dates):
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-02", periods=60)
    z = rng.normal(size=60)
    a = pd.DataFrame({"ticker": "A", "entry_date": dates, "band_z": z, "ret": 2 * z + rng.normal(size=60)})
    zb = rng.normal(size=len(b_dates))
    b = pd.DataFrame({"ticker": "B", "entry_date": dates[b_dates], "band_z": zb,
                      "ret": np.asarray(b_ret(zb), dtype=float)})
    both = pd.concat([a, b], ignore_index=True)
    return a, both, skill._date_stats(both), len(skill._date_stats(both)[0])


def test_a_ticker_with_constant_returns_in_a_resample_gets_no_weight():
    a, both, mats, n_dates = _stats_two_tickers(lambda zb: np.full(len(zb), 0.1), list(range(60)))
    got = skill._slopes_from_stats(np.ones((1, n_dates)), mats, True)[0]
    assert got == pytest.approx(skill.fe_slope(a))  # roundoff variance (~1e-17) must not become weight 1e16


def test_a_ticker_with_too_few_distinct_dates_in_a_resample_gets_no_weight():
    a, both, mats, n_dates = _stats_two_tickers(lambda zb: zb * 5.0, [3, 4])
    got = skill._slopes_from_stats(np.ones((1, n_dates)), mats, True)[0]
    assert got == pytest.approx(skill.fe_slope(a))


def test_block_at_least_the_number_of_entry_dates_gives_nan_and_a_flag():
    df = _world(0.4, n_dates=30)
    r = skill.skill_test(df, n_boot=50, block=30)
    assert np.isnan(r["p_value"]) and np.isnan(r["se"]) and r["block_too_long"] is True
    assert skill.skill_test(df, n_boot=50, block=10)["block_too_long"] is False
    rows, _ = skill.skill_tables(_positions(_world(0.4, n_dates=100)), n_boot=50)
    row = rows.iloc[0]  # the 126-date block exceeds 100 dates: no pass
    assert bool(row["block_too_long"]) and skill.passes_row(row) is None


def test_passes_row_reads_the_blocks_from_config():
    from vrp import config
    row = {"p_value": 0.01, "p_block_21": 0.5, "p_block_126": 0.04}
    assert config.SKILL_PASS_BLOCKS == (63, 126) and skill.passes_row(row) is True
    assert skill.passes_row({**row, "p_block_126": 0.06}) is False
    assert skill.passes_row({**row, "p_value": float("nan")}) is None
