import json
import zlib

import numpy as np
import pandas as pd
import pytest

from vrp import config, run_all
from vrp.analysis import robustness
from vrp.analysis.robustness import Registry, Spec

TABLES = ["headline_metrics.csv", "inference.csv", "robustness_grid.csv", "crisis_windows.csv"]
FIGURES = ["equity_curves.png", "drawdowns.png", "forecast_vs_realized.png",
           "threshold_heatmap.png", "vol_surface.png"]


def _daily(seed, spec, n_random=0, start="2018-01-02", end="2024-06-28", edge=0.0004):
    idx = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    pid = spec.params_prefix
    extra = f"{spec.variant}>{float(spec.threshold)}"
    frames = []
    for t in ["XLE", "XLF", "XLK", "COMBINED"]:
        base = rng.normal(0.0002, 0.004, len(idx))
        runs = [("always", pid, base), ("filtered", f"{pid}|{extra}", base + edge)]
        runs += [(name, f"{pid}|{extra}|seed={s}", base + rng.normal(0, 0.0003, len(idx)))
                 for name in ("random", "random_common") for s in range(n_random)]
        for name, params, r in runs:
            frames.append(pd.DataFrame({
                "date": idx, "ticker": t, "strategy": name, "params": params, "ret_excess": r,
                "ret_total": r, "pnl_total": r * 1e6, "pnl_excess": r * 1e6, "n_entries": 1,
                "n_open": 1, "hedge_notional": 1e5, "option_notional": 1e5, "margin": 2e5,
                "n_model_marks": 0, "n_open_legs": 2}))
    return pd.concat(frames, ignore_index=True)


def _fake_runner(spec, n_random=0):
    return _daily(zlib.crc32(spec.id.encode()) % 1000, spec, n_random)


def _test_row(inf, name):
    """One row of the tidy inference table by its test name."""
    return inf[inf["test"] == name].iloc[0]


def _positions(skill_slope=0.0, seed=0, start="2018-04-02", end="2024-06-14"):
    """Always-sell positions in the shape the engine writes (status settled), for the skill test."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    rows = []
    for t in ["XLE", "XLF", "XLK", "SPY"]:
        z = rng.normal(size=len(idx))
        ret = skill_slope * z + rng.normal(scale=1.0, size=len(idx))
        rows.append(pd.DataFrame({"ticker": t, "entry_date": idx, "strategy": "always", "status": "settled",
                                  "contracts": 1.0, "entry_mid_call": 1.0, "entry_mid_put": 1.0,
                                  "entry_premium_mid": 200.0, "pnl_total": ret * 200.0, "entry_band_z": z,
                                  "exit_date": idx + pd.Timedelta(days=10)}))
    return pd.concat(rows, ignore_index=True)


class _RunnerWithPositions:
    """A fake run_fn with the positions_for hook make_runner provides."""

    def __init__(self, slope):
        self.positions = _positions(slope)

    def __call__(self, spec, n_random=0):
        return _fake_runner(spec, n_random)

    def positions_for(self, spec):
        return self.positions


def _forecasts():
    idx = pd.bdate_range("2018-01-02", "2024-06-28")
    fc = pd.concat([pd.DataFrame({"date": idx, "ticker": t, "har_forecast": 0.2, "realized_fwd": 0.18,
                                  "error_band": 0.03, "rv_trailing": 0.19, "iv30": 0.22})
                    for t in ["XLE", "XLF", "XLK"]])
    return fc


def _grids():
    g = pd.DataFrame(np.full((3, 5), 0.2), index=pd.Index([20, 30, 40], name="dte"),
                     columns=np.linspace(-0.1, 0.1, 5))
    return {"calm": g, "stressed": g * 2}


def test_run_analysis_regenerates_every_table_and_figure(tmp_path):
    tables, figs = tmp_path / "tables", tmp_path / "figs"
    out = run_all.run_analysis(_fake_runner, _forecasts(), _grids(), tables, figs,
                               tmp_path / "registry.json", tmp_path / "freeze.json",
                               tmp_path / "holdout.json", n_random=6, n_boot=50)
    for f in TABLES:
        assert (tables / f).exists(), f
    for f in FIGURES:
        assert (figs / f).exists(), f
    assert set(out) >= set(TABLES + FIGURES)
    inf = _test_row(pd.read_csv(tables / "inference.csv"), "filtered_vs_tbills")
    assert inf["n_trials"] == Registry(tmp_path / "registry.json").n_variants()
    assert inf["n_trials"] == len([s for s in robustness.grid_specs() if s.is_trial]) == 20  # signal x threshold only
    assert len(robustness.grid_specs()) > 20  # the execution and sizing variants are swept but are not trials
    grid = pd.read_csv(tables / "robustness_grid.csv")
    assert {"XLE", "XLF", "XLK", "COMBINED"} <= set(grid["ticker"])
    crisis = pd.read_csv(tables / "crisis_windows.csv")
    assert not crisis["window"].isin(["2024-08", "2025-04"]).any()


def test_headline_metrics_cover_every_ticker_and_strategy(tmp_path):
    run_all.run_analysis(_fake_runner, _forecasts(), _grids(), tmp_path / "t", tmp_path / "f",
                         tmp_path / "r.json", tmp_path / "fr.json", tmp_path / "h.json",
                         n_random=3, n_boot=20)
    h = pd.read_csv(tmp_path / "t" / "headline_metrics.csv")
    assert set(h["ticker"]) == {"XLE", "XLF", "XLK", "COMBINED"}
    assert set(h["strategy"]) == {"always", "filtered", "random", "random_common"}
    assert {"sharpe", "max_drawdown_at_actual_exposure", "cvar_5_at_actual_exposure", "peak_margin_share",
            "mean_open", "vm_scale",
            "vm_cvar_5", "vm_worst_week", "vm_max_drawdown"} <= set(h.columns)
    a = h[(h["ticker"] == "COMBINED") & (h["strategy"] == "always")].iloc[0]
    assert a["vm_scale"] == pytest.approx(1.0) and a["mean_open"] == 1
    crisis = pd.read_csv(tmp_path / "t" / "crisis_windows.csv")
    assert {"mean_open", "model_mark_share", "total_return_at_actual_exposure",
            "worst_day_at_actual_exposure", "max_drawdown_at_actual_exposure"} <= set(crisis.columns)
    assert "total_return" not in crisis.columns and "max_drawdown" not in h.columns  # always labelled


def test_random_final_rank_table_is_written_with_the_common_shift_as_reference(tmp_path):
    run_all.run_analysis(_fake_runner, _forecasts(), _grids(), tmp_path / "t", tmp_path / "f",
                         tmp_path / "r.json", tmp_path / "fr.json", tmp_path / "h.json",
                         n_random=4, n_boot=20)
    r = pd.read_csv(tmp_path / "t" / "random_final_rank.csv")
    assert set(r["baseline"]) == {"random_common", "random"} and {"COMBINED", "XLE"} <= set(r["ticker"])
    assert set(r.loc[r["baseline"] == "random_common", "role"]) == {"REFERENCE"}
    assert r["rank_share"].between(0.2, 1.0).all() and (r["n_draws"] == 4).all()
    assert "filtered_final_return_at_actual_exposure" in r.columns


def test_rerun_after_freeze_does_not_touch_the_registry(tmp_path):
    kw = dict(n_random=2, n_boot=20)
    args = (_forecasts(), _grids(), tmp_path / "t", tmp_path / "f", tmp_path / "r.json",
            tmp_path / "fr.json", tmp_path / "h.json")
    run_all.run_analysis(_fake_runner, *args, **kw)
    reg = Registry(tmp_path / "r.json")
    robustness.freeze(reg, Spec(), tmp_path / "fr.json")
    before = (tmp_path / "r.json").read_text()
    run_all.run_analysis(_fake_runner, *args, **kw)
    assert (tmp_path / "r.json").read_text() == before


def test_holdout_stage_runs_once_and_unlocks_post_holdout_crisis_windows(tmp_path):
    def runner(spec, n_random=0):
        return _daily(1, spec, n_random, start="2018-01-02", end="2025-06-30")

    args = (_forecasts(), _grids(), tmp_path / "t", tmp_path / "f", tmp_path / "r.json",
            tmp_path / "fr.json", tmp_path / "h.json")
    run_all.run_analysis(runner, *args, n_random=2, n_boot=20)
    run_all.freeze_choices(tmp_path / "r.json", tmp_path / "fr.json")
    res = run_all.run_holdout(runner, tmp_path / "fr.json", tmp_path / "r.json", tmp_path / "h.json",
                              n_boot=20)
    assert res["start"] >= str(config.HOLDOUT_START)
    with pytest.raises(robustness.HoldoutError):
        run_all.run_holdout(runner, tmp_path / "fr.json", tmp_path / "r.json", tmp_path / "h.json",
                            n_boot=20)
    run_all.run_analysis(runner, *args, n_random=2, n_boot=20)
    crisis = pd.read_csv(tmp_path / "t" / "crisis_windows.csv")
    assert {"2024-08", "2025-04"} <= set(crisis["window"])
    assert json.loads((tmp_path / "h.json").read_text())["n_variants"] == 20  # signal x threshold trials only


def test_make_runner_drives_the_backtest_on_synthetic_inputs(tmp_path):
    from tests.test_backtest_build import _write
    from vrp.data.calendar import TradingCalendar

    ohlc = _write(tmp_path)
    run_fn = run_all.make_runner(
        ["XLE", "XLF", "XLK"], holdout=ohlc.index[90], scratch=tmp_path / "scratch",
        chains_dir=tmp_path / "chains", underlying_dir=tmp_path / "und",
        rates_path=tmp_path / "rates.parquet", forecasts_path=tmp_path / "forecasts.parquet",
        iv30_path=tmp_path / "iv30.parquet", calendar=TradingCalendar(set(), {}))
    daily = run_fn(Spec(cost_level="zero", fill="mid"), 2)
    # only the common-shift baseline runs, as systematic monthly shifts (config.BASELINE_SHIFT_STEP)
    assert set(daily["strategy"]) == {"always", "filtered", "random_common"}
    shifts = daily.loc[daily["strategy"] == "random_common", "params"].unique()
    assert len(shifts) > 0 and all("seed=shift" in p for p in shifts)
    assert (tmp_path / "scratch" / "pre" / "daily.parquet").exists()
    prim = run_all._primary_rows(daily, Spec(cost_level="zero", fill="mid"))
    assert set(prim["strategy"]) == {"always", "filtered", "random_common"}
    pos = run_fn.positions_for(Spec(cost_level="zero", fill="mid"))  # what the skill test reads
    assert set(pos["strategy"]) == {"always"} and pos["entry_band_z"].notna().all() and len(pos) > 0


def test_holdout_vol_rebuild_leaves_pre_holdout_forecasts_and_iv_unchanged(tmp_path, monkeypatch):
    from tests.synthetic import bs_chain, gbm_ohlc
    from vrp.vol import build as vol_build

    ohlc = gbm_ohlc(1400, vol=0.18, seed=11)
    holdout = ohlc.index[1300]
    und, chains = tmp_path / "und", tmp_path / "chains"
    und.mkdir()
    chains.mkdir()
    ohlc.assign(dividends=0.0, splits=0.0, close_traded=ohlc["close"]).to_parquet(und / "SPY.parquet")
    pd.DataFrame({"dtb3": 1.0, "rate": 0.01}, index=ohlc.index).to_parquet(tmp_path / "rates.parquet")
    dates = list(ohlc.index[1100:1110]) + list(ohlc.index[1295:1305])  # straddles the holdout
    pd.concat([bs_chain(d, ohlc.loc[d, "close"], 0.2, [21, 45], np.arange(60, 141, 2.5), r=0.01,
                        ticker="SPY") for d in dates]).to_parquet(chains / "SPY.parquet")
    paths = dict(chains_dir=chains, underlying_dir=und, rates_path=tmp_path / "rates.parquet")
    vol_build.run(["SPY"], holdout=holdout, forecasts_path=tmp_path / "fc.parquet",
                  iv30_path=tmp_path / "iv.parquet", eval_path=tmp_path / "eval.csv", **paths)

    seen = {}
    monkeypatch.setattr(run_all, "make_runner",
                        lambda tickers, **kw: seen.update(kw) or (lambda spec, n=0: pd.DataFrame()))
    run_all.make_holdout_runner(["SPY"], inputs_dir=tmp_path / "hin", **paths)(Spec(), 0)
    assert seen["holdout"] == run_all.FAR_FUTURE and seen["tag"] == "holdout"
    assert seen["start"] == config.HOLDOUT_START  # no position opened before it is simulated

    pre_fc, pre_iv = pd.read_parquet(tmp_path / "fc.parquet"), pd.read_parquet(tmp_path / "iv.parquet")
    new_fc = pd.read_parquet(tmp_path / "hin" / "forecasts.parquet")
    new_iv = pd.read_parquet(tmp_path / "hin" / "iv30.parquet")
    assert len(new_fc) > len(pre_fc) and new_fc["date"].max() > holdout  # it really extends past it
    assert new_iv["date"].max() > holdout and pre_iv["date"].max() < holdout
    cut = new_fc[new_fc["date"] < holdout].reset_index(drop=True)
    cols = ["date", "ticker", "har_forecast", "error_band", "rv_trailing"]  # every column the signal reads
    pd.testing.assert_frame_equal(cut[cols], pre_fc[cols].reset_index(drop=True), check_exact=True)
    both = cut.merge(pre_fc, on=["date", "ticker"], suffixes=("", "_pre"))
    known = both["realized_fwd_pre"].notna()  # outcome column: only its unknown tail may be filled in
    assert (both.loc[known, "realized_fwd"] == both.loc[known, "realized_fwd_pre"]).all()
    pd.testing.assert_frame_equal(new_iv[new_iv["date"] < holdout].reset_index(drop=True),
                                  pre_iv.reset_index(drop=True), check_exact=True)


def test_primary_and_sweep_share_one_common_start_and_dsr_uses_filtered_sharpes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PRIMARY_SAMPLE_START", pd.Timestamp("2018-04-02").date())
    late = {"band_z>2": "2018-04-02"}  # one spec only gets a defined signal later

    def runner(spec, n_random=0):
        d = _daily(zlib.crc32(spec.id.encode()) % 1000, spec, n_random)
        start = pd.Timestamp(late.get(f"{spec.variant}>{spec.threshold:g}", "2018-01-02"))
        d.loc[(d["strategy"] == "always") & (d["date"] < start), "n_entries"] = 0
        return d

    tables = tmp_path / "t"
    run_all.run_analysis(runner, _forecasts(), _grids(), tables, tmp_path / "f", tmp_path / "r.json",
                         tmp_path / "fr.json", tmp_path / "h.json", n_random=4, n_boot=20)
    grid = pd.read_csv(tables / "robustness_grid.csv", parse_dates=["common_start"])
    assert (grid["common_start"] == pd.Timestamp("2018-04-02")).all()
    reg = Registry(tmp_path / "r.json")
    assert {e["n_obs"] for e in reg.entries} == {len(pd.bdate_range("2018-04-02", "2024-06-28"))}
    table = pd.read_csv(tables / "inference.csv")
    n_days = len(pd.bdate_range("2018-04-02", "2024-06-28"))
    assert _test_row(table, "always_vs_tbills")["n_obs"] == n_days  # the primary too
    # trial variance comes from the registry's filtered daily Sharpes (signal x threshold trials only)
    sr = [e["sharpe_filtered_daily"] for e in reg.entries if robustness.spec_is_trial(e["spec"])]
    assert len(sr) == 20 and reg.trial_variance() == pytest.approx(np.var(sr, ddof=1))
    flt = _test_row(table, "filtered_vs_tbills")
    assert flt["sr0_daily"] == pytest.approx(
        run_all.inference.expected_max_sharpe(reg.n_variants(), reg.trial_variance()))
    assert flt["dsr_n_obs"] <= n_days
    # random-sell share carries the +1 correction: never exactly zero
    for name in ("random_rank_shift", "random_rank_common_shift"):
        assert 0 < _test_row(table, name)["rank_share"] <= 1
    diff = _test_row(table, "filtered_minus_always")
    assert diff["ci_low_1s"] <= diff["estimate"]


def test_inference_table_deflates_the_filtered_sharpe_not_the_active_series(tmp_path):
    spec = Spec()
    d = _daily(3, spec, n_random=3, edge=0.001)
    reg = Registry(tmp_path / "r.json")
    reg.record(spec, robustness.variant_metrics(d, "COMBINED"))
    reg.record(Spec(threshold=2.0), {"sharpe_filtered_daily": 0.01})
    inf = _test_row(run_all.inference_table(d, reg, n_boot=20), "filtered_vs_tbills")
    f = robustness.returns(d, "filtered")
    assert inf["estimate"] == pytest.approx(f.mean() / f.std(ddof=1) * np.sqrt(252))  # its own Sharpe
    expect = run_all.inference.deflated_from_series(f, reg.n_variants(), reg.trial_variance(),
                                                    n_eff=inf["n_eff"])
    assert inf["dsr"] == pytest.approx(expect["dsr"]) and inf["dsr_n_obs"] == expect["dsr_n_obs"]


def test_adding_a_variant_does_not_move_the_primarys_start(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PRIMARY_SAMPLE_START", pd.Timestamp("2018-04-02").date())
    late_spec = Spec(variant="premium_z", threshold=2.0)

    def runner(spec, n_random=0):
        d = _daily(zlib.crc32(spec.id.encode()) % 1000, spec, n_random)
        if spec == late_spec:  # a longer warm-up: no entries until much later
            d.loc[(d["strategy"] == "always") & (d["date"] < "2019-06-03"), "n_entries"] = 0
        return d

    starts = []
    for name, extra in (("small", []), ("big", [late_spec])):
        monkeypatch.setattr(robustness, "grid_specs", lambda extra=extra: [Spec(), Spec(threshold=2.0)] + extra)
        tables = tmp_path / name
        run_all.run_analysis(runner, _forecasts(), _grids(), tables, tmp_path / f"f{name}",
                             tmp_path / f"{name}.json", tmp_path / f"fr{name}.json",
                             tmp_path / f"h{name}.json", n_random=2, n_boot=20)
        grid = pd.read_csv(tables / "robustness_grid.csv", parse_dates=["common_start"])
        inf = _test_row(pd.read_csv(tables / "inference.csv"), "always_vs_tbills")
        starts.append((grid["common_start"].unique().tolist(), inf["n_obs"]))
    assert starts[0] == starts[1]
    assert starts[0][0] == [pd.Timestamp("2018-04-02")]


# ---- pre-registered test wiring ---------------------------------------------------------------

def test_inference_table_carries_every_pre_registered_answer(tmp_path):
    spec = Spec()
    d = _daily(3, spec, n_random=3, edge=0.001)
    reg = Registry(tmp_path / "r.json")
    reg.record(spec, robustness.variant_metrics(d, "COMBINED"))
    reg.record(Spec(threshold=2.0), {"sharpe_filtered_daily": 0.01})
    inf = run_all.inference_table(d, reg, n_boot=50, positions=_positions(0.4))
    assert list(inf["test"]) == ["always_vs_tbills", "filtered_vs_tbills", "alpha_vs_always",
                                 "alpha_vs_always_xle", "alpha_vs_always_xlf", "alpha_vs_always_xlk",
                                 "skill_pooled", "skill_spy", "filtered_minus_always",
                                 "random_rank_common_shift", "random_rank_shift", "alpha_rank_common_shift"]
    al = _test_row(inf, "alpha_vs_always")
    assert "PRIMARY" in al["note"] and al["se"] > 0 and al["se_hac"] > 0 and np.isfinite(al["beta"])
    assert 0 < _test_row(inf, "alpha_rank_common_shift")["rank_share"] <= 1
    assert "REFERENCE" in _test_row(inf, "random_rank_common_shift")["note"]
    assert "secondary" in _test_row(inf, "random_rank_shift")["note"]
    skill_row = _test_row(inf, "skill_pooled")
    assert skill_row["estimate"] == pytest.approx(0.4, abs=0.1) and skill_row["p_value"] < 0.05
    assert bool(skill_row["passes"]) and skill_row["mde"] > 0 and skill_row["n_eff"] > 0
    assert "supporting" in skill_row["note"] and "uninformative" in _test_row(inf, "filtered_minus_always")["note"]
    null = run_all.inference_table(d, reg, n_boot=50, positions=_positions(0.0, seed=7))
    assert not bool(_test_row(null, "skill_pooled")["passes"])
    assert {"p_block_21", "p_block_126"} <= set(run_all.inference_table(d, reg, n_boot=50, positions=_positions(0.4)).columns)
    assert "skill_pooled" not in set(run_all.inference_table(d, reg, n_boot=20)["test"])  # no positions


def test_run_analysis_writes_the_skill_rows_and_quintiles_when_positions_exist(tmp_path):
    run_all.run_analysis(_RunnerWithPositions(0.3), _forecasts(), _grids(), tmp_path / "t", tmp_path / "f",
                         tmp_path / "r.json", tmp_path / "fr.json", tmp_path / "h.json",
                         n_random=2, n_boot=30)
    inf = pd.read_csv(tmp_path / "t" / "inference.csv")
    assert _test_row(inf, "skill_pooled")["estimate"] == pytest.approx(0.3, abs=0.1)
    q = pd.read_csv(tmp_path / "t" / "skill_quintiles.csv")
    assert set(q["sample"]) == {"pooled", "SPY"} and set(q["quintile"]) == {1, 2, 3, 4, 5}


def test_freeze_stores_provenance_and_the_grid(tmp_path):
    reg = Registry(tmp_path / "r.json")
    reg.record(Spec(), {"sharpe_filtered_daily": 0.01})
    reg.record(Spec(threshold=2.0), {"sharpe_filtered_daily": 0.02})
    rec = robustness.freeze(reg, Spec(), tmp_path / "fr.json")
    prov = rec["provenance"]
    assert set(prov) == {"git_commit", "git_dirty", "config_hash", "source_hash"}
    assert len(rec["inputs_hash"]) == 64
    assert len(rec["grid"]["specs"]) == len(robustness.grid_specs()) and "band_z" in rec["grid"]["thresholds"]
    assert json.loads((tmp_path / "fr.json").read_text())["provenance"] == prov


def test_real_source_hash_is_a_sha256_of_this_checkout():
    assert len(robustness.source_hash()) == 64 and robustness.source_hash() == robustness.source_hash()


def test_source_hash_changes_with_sources_not_with_docs(tmp_path, monkeypatch):
    (tmp_path / "vrp").mkdir()
    (tmp_path / "vrp" / "a.py").write_text("x = 1")
    for n in ("pyproject.toml", "uv.lock", "README.md"):
        (tmp_path / n).write_text("v1")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "t.py").write_text("t")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    h = robustness.source_hash()
    (tmp_path / "README.md").write_text("v2")
    (tmp_path / "tests" / "t.py").write_text("t2")
    assert robustness.source_hash() == h
    for f, text in (("vrp/a.py", "x = 2"), ("uv.lock", "v2"), ("pyproject.toml", "v2")):
        (tmp_path / f).write_text(text)
        assert robustness.source_hash() != h
        h = robustness.source_hash()


@pytest.mark.parametrize("bad", [{"git_commit": None, "git_dirty": None}, {"git_commit": "abc", "git_dirty": True},
                                 {"git_commit": "abc", "git_dirty": None}])
def test_freeze_refuses_a_dirty_tree_or_missing_git(tmp_path, monkeypatch, bad):
    reg = Registry(tmp_path / "r.json")
    reg.record(Spec(), {"sharpe_filtered_daily": 0.01})
    reg.record(Spec(threshold=2.0), {"sharpe_filtered_daily": 0.02})
    monkeypatch.setattr(robustness, "provenance", lambda: {**_clean(), **bad})
    with pytest.raises(robustness.HoldoutError, match="dirty"):
        robustness.freeze(reg, Spec(), tmp_path / "fr.json")
    assert not (tmp_path / "fr.json").exists()


def _clean(**kw):
    return {"git_commit": "abc", "git_dirty": False, "config_hash": "h1", "source_hash": "s1", **kw}


def _frozen(tmp_path, monkeypatch, **kw):
    def runner(spec, n_random=0):
        return _daily(1, spec, n_random, start="2018-01-02", end="2025-06-30")

    args = (_forecasts(), _grids(), tmp_path / "t", tmp_path / "f", tmp_path / "r.json",
            tmp_path / "fr.json", tmp_path / "h.json")
    monkeypatch.setattr(robustness, "provenance", lambda: _clean(**kw))
    run_all.run_analysis(runner, *args, n_random=2, n_boot=20)
    run_all.freeze_choices(tmp_path / "r.json", tmp_path / "fr.json")
    return runner


@pytest.mark.parametrize("now", [_clean(config_hash="h2"), _clean(source_hash="s2")])
def test_holdout_refuses_when_the_config_or_source_fingerprint_changed(tmp_path, monkeypatch, now):
    runner = _frozen(tmp_path, monkeypatch)
    monkeypatch.setattr(robustness, "provenance", lambda: now)
    with pytest.raises(robustness.HoldoutError, match="changed after freezing"):
        run_all.run_holdout(runner, tmp_path / "fr.json", tmp_path / "r.json", tmp_path / "h.json", n_boot=20)
    assert not (tmp_path / "h.json").exists()  # the one-shot was not used up


@pytest.mark.parametrize("now", [_clean(git_dirty=True), _clean(git_commit=None, git_dirty=None)])
def test_holdout_refuses_a_dirty_tree_or_missing_git(tmp_path, monkeypatch, now):
    runner = _frozen(tmp_path, monkeypatch)
    monkeypatch.setattr(robustness, "provenance", lambda: now)
    with pytest.raises(robustness.HoldoutError, match="dirty"):
        run_all.run_holdout(runner, tmp_path / "fr.json", tmp_path / "r.json", tmp_path / "h.json", n_boot=20)
    assert not (tmp_path / "h.json").exists()


def test_a_new_commit_with_the_same_fingerprints_does_not_void_the_holdout(tmp_path, monkeypatch):
    runner = _frozen(tmp_path, monkeypatch)
    monkeypatch.setattr(robustness, "provenance", lambda: _clean(git_commit="later-docs-commit"))
    pos = _positions(0.0, start="2024-07-01", end="2025-05-30")
    r = type("R", (), {"__call__": lambda self, spec, n=0: runner(spec, n),
                       "positions_for": lambda self, spec: pos})()
    res = run_all.run_holdout(r, tmp_path / "fr.json", tmp_path / "r.json", tmp_path / "h.json", n_boot=20)
    assert "answer1_always" in res


def test_holdout_refuses_a_freeze_record_without_provenance(tmp_path, monkeypatch):
    runner = _frozen(tmp_path, monkeypatch)
    rec = json.loads((tmp_path / "fr.json").read_text())
    del rec["provenance"]
    (tmp_path / "fr.json").write_text(json.dumps(rec))
    with pytest.raises(robustness.HoldoutError, match="no provenance"):
        run_all.run_holdout(runner, tmp_path / "fr.json", tmp_path / "r.json", tmp_path / "h.json", n_boot=20)


def test_holdout_reports_the_three_answers_descriptively(tmp_path, monkeypatch):
    base = _frozen(tmp_path, monkeypatch)
    pos = _positions(0.0, start="2024-07-01", end="2025-05-30")
    runner = type("R", (), {"__call__": lambda self, spec, n=0: base(spec, n),
                            "positions_for": lambda self, spec: pos})()
    res = run_all.run_holdout(runner, tmp_path / "fr.json", tmp_path / "r.json", tmp_path / "h.json", n_boot=30)
    assert {"answer1_always", "answer2_filtered", "skill", "descriptive_only", "provenance"} <= set(res)
    assert res["answer1_always"]["diff"] == pytest.approx(res["sharpe_always"])
    assert [r["sample"] for r in res["skill"]] == ["pooled", "SPY"]
    assert res["skill"][0]["n_positions"] > 100
    assert "diff" in res["filtered_minus_always"] and "p_value" in res["filtered_minus_always"]  # relabelled
    assert res["headline"].startswith("PRIMARY") and res["supporting"]["skill_pooled"]["sample"] == "pooled"
    assert list(res)[:3] == ["headline", "standalone_filtered", "primary_alpha"]  # standalone and alpha lead
    assert {"total_pnl", "ann_return", "sharpe", "max_drawdown", "cvar_5", "mean_open", "sharpe_test"} \
        <= set(res["standalone_filtered"])
    assert {"alpha_ann", "beta", "se", "se_hac", "p_value", "ir"} <= set(res["primary_alpha"])
    assert set(res["alpha_secondary"]["tickers"]) == {"XLE", "XLF", "XLK"}
    on_disk = json.loads((tmp_path / "h.json").read_text())
    assert list(on_disk)[0] == "headline" and on_disk["supporting"]["skill_pooled"]["sample"] == "pooled"


# ---- freeze lock: dirty check, inputs hash, source-hashed registry, refreeze guard ---------------

def test_is_dirty_ignores_untracked_figures_and_data_only():
    assert not robustness.is_dirty("")
    assert not robustness.is_dirty("?? figures/equity_curves.png\n?? data/results/tables/x.csv\n")
    assert robustness.is_dirty(" M vrp/config.py\n")  # tracked change
    assert robustness.is_dirty(" M figures/equity_curves.png\n")  # tracked figure modified: still refuses
    assert robustness.is_dirty("?? figures/a.png\n?? vrp/new_module.py\n")  # untracked source
    assert robustness.is_dirty("?? notes/scratch.md\n")
    assert robustness.is_dirty("A  vrp/x.py\n")


def test_provenance_clean_check_on_a_real_git_repo(tmp_path, monkeypatch):
    import subprocess

    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.email=t@t", "-c", "user.name=t", *a],
                       check=True, capture_output=True)

    (tmp_path / "vrp").mkdir()
    (tmp_path / "vrp" / "config.py").write_text("x = 1")
    git("init")
    git("add", ".")
    git("commit", "-m", "init", "--no-verify")
    monkeypatch.undo()  # drop the autouse stub: this test needs the real provenance()
    monkeypatch.setattr(config, "ROOT", tmp_path)
    assert robustness.provenance()["git_dirty"] is False
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "a.png").write_text("png")
    (tmp_path / "data" / "results").mkdir(parents=True)
    (tmp_path / "data" / "results" / "r.csv").write_text("1")
    assert robustness.provenance()["git_dirty"] is False  # generated outputs only
    (tmp_path / "vrp" / "new.py").write_text("y = 2")
    assert robustness.provenance()["git_dirty"] is True  # untracked source refuses
    (tmp_path / "vrp" / "new.py").unlink()
    (tmp_path / "vrp" / "config.py").write_text("x = 2")
    assert robustness.provenance()["git_dirty"] is True  # tracked change refuses


def test_inputs_hash_covers_chains_underlying_rates_and_calendar(tmp_path, monkeypatch):
    monkeypatch.undo()  # drop the autouse stub
    for d in ("c", "u"):
        (tmp_path / d).mkdir()
    (tmp_path / "c" / "SPY.parquet").write_bytes(b"chain")
    (tmp_path / "u" / "SPY.parquet").write_bytes(b"und")
    (tmp_path / "rates.parquet").write_bytes(b"rates")
    (tmp_path / "cal").mkdir()
    (tmp_path / "cal" / "2020.parquet").write_bytes(b"calendar")
    kw = dict(chains_dir=tmp_path / "c", underlying_dir=tmp_path / "u", rates_path=tmp_path / "rates.parquet",
              calendar_dir=tmp_path / "cal")
    h = robustness.inputs_hash(**kw)
    assert robustness.inputs_hash(**kw) == h and len(h) == 64
    (tmp_path / "c" / "notes.txt").write_text("not parquet")
    assert robustness.inputs_hash(**kw) == h
    for f in ("c/SPY.parquet", "u/SPY.parquet", "rates.parquet", "cal/2020.parquet"):
        (tmp_path / f).write_bytes(b"changed")
        assert robustness.inputs_hash(**kw) != h
        h = robustness.inputs_hash(**kw)
    (tmp_path / "c" / "XLE.parquet").write_bytes(b"new ticker")
    assert robustness.inputs_hash(**kw) != h


def test_holdout_refuses_when_the_processed_inputs_changed(tmp_path, monkeypatch):
    runner = _frozen(tmp_path, monkeypatch)
    monkeypatch.setattr(robustness, "inputs_hash", lambda *a, **k: "different")
    with pytest.raises(robustness.HoldoutError, match="processed inputs"):
        run_all.run_holdout(runner, tmp_path / "fr.json", tmp_path / "r.json", tmp_path / "h.json", n_boot=20)
    assert not (tmp_path / "h.json").exists()


def _two_trials(tmp_path):
    reg = Registry(tmp_path / "r.json")
    reg.record(Spec(), {"sharpe_filtered_daily": 0.01})
    reg.record(Spec(threshold=2.0), {"sharpe_filtered_daily": 0.02})
    return reg


def test_registry_entries_carry_the_source_hash_and_freeze_refuses_stale_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(robustness, "provenance", lambda: _clean())
    reg = _two_trials(tmp_path)
    assert all(e["source_hash"] == robustness.source_hash() for e in reg.entries)
    reg.entries[1]["source_hash"] = "old-code"
    with pytest.raises(robustness.HoldoutError, match="different sources"):
        robustness.freeze(reg, Spec(), tmp_path / "fr.json")
    legacy = Registry(tmp_path / "legacy.json")
    legacy.entries = [{k: v for k, v in e.items() if k != "source_hash"} for e in reg.entries]
    with pytest.raises(robustness.HoldoutError, match="different sources"):
        robustness.freeze(legacy, Spec(), tmp_path / "fr.json")
    reg.record(Spec(threshold=2.0), {"sharpe_filtered_daily": 0.02})  # a rerun on current code replaces it
    robustness.freeze(reg, Spec(), tmp_path / "fr.json")


def test_freeze_refuses_to_overwrite_or_follow_a_holdout_without_the_force_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(robustness, "provenance", lambda: _clean())
    reg = _two_trials(tmp_path)
    first = robustness.freeze(reg, Spec(), tmp_path / "fr.json")
    with pytest.raises(robustness.HoldoutError, match="already exists"):
        robustness.freeze(reg, Spec(), tmp_path / "fr.json")
    assert json.loads((tmp_path / "fr.json").read_text())["frozen_at"] == first["frozen_at"]
    again = robustness.freeze(reg, Spec(), tmp_path / "fr.json", force_refreeze=True)
    assert "refrozen_at" in again and "refrozen_at" not in first
    assert again["holdout_result_existed"] is False and "holdout_result_existed" not in first
    assert [r["frozen_at"] for r in again["previous_freezes"]] == [first["frozen_at"]]  # the old record is kept
    third = robustness.freeze(reg, Spec(), tmp_path / "fr.json", force_refreeze=True)
    assert [r["frozen_at"] for r in third["previous_freezes"]] == [first["frozen_at"], again["frozen_at"]]
    assert all("previous_freezes" not in r for r in third["previous_freezes"])
    (tmp_path / "h.json").write_text("{}")
    with pytest.raises(robustness.HoldoutError, match="holdout result exists"):
        robustness.freeze(reg, Spec(), tmp_path / "fr2.json", holdout_path=tmp_path / "h.json")
    after = robustness.freeze(reg, Spec(), tmp_path / "fr2.json", holdout_path=tmp_path / "h.json",
                              force_refreeze=True)
    assert after["holdout_result_existed"] is True
    with pytest.raises(robustness.HoldoutError, match="holdout result exists"):
        run_all.freeze_choices(tmp_path / "r.json", tmp_path / "fr3.json", holdout_path=tmp_path / "h.json")


def test_filtered_headline_table_reports_the_standalone_strategy(tmp_path):
    out = run_all.run_analysis(_fake_runner, _forecasts(), _grids(), tmp_path / "t", tmp_path / "f",
                               tmp_path / "r.json", tmp_path / "fr.json", tmp_path / "h.json",
                               n_random=2, n_boot=30)
    assert list(out)[1] == "filtered_headline.csv"  # written first among the tables
    h = pd.read_csv(tmp_path / "t" / "filtered_headline.csv")
    assert len(h) == 1
    assert {"total_pnl", "ann_return_at_actual_exposure", "sharpe", "sharpe_p_value", "max_drawdown_at_actual_exposure",
            "cvar_5_at_actual_exposure", "mean_open"} <= set(h.columns)
    assert h["total_pnl"].iloc[0] > 0 and 0 < h["sharpe_p_value"].iloc[0] <= 1
    inf = pd.read_csv(tmp_path / "t" / "inference.csv")
    assert {"alpha_vs_always", "alpha_rank_common_shift"} <= set(inf["test"])
