import json

import numpy as np
import pandas as pd
import pytest

from vrp import config
from vrp.analysis import inference, robustness
from vrp.analysis.robustness import HoldoutError, Registry, Spec


def _daily(spec_seed=0, start="2018-01-02", end="2025-06-30", edge=0.0003):
    """Synthetic per-spec daily frame: always and filtered rows for two tickers plus COMBINED."""
    idx = pd.bdate_range(start, end)
    rng = np.random.default_rng(spec_seed)
    rows = []
    for t in ["XLE", "COMBINED"]:
        base = rng.normal(0.0002, 0.004, len(idx))
        for name, r in (("always", base), ("filtered", base + edge)):
            rows.append(pd.DataFrame({
                "date": idx, "ticker": t, "strategy": name, "ret_excess": r, "ret_total": r,
                "pnl_total": r * 1e6, "pnl_excess": r * 1e6, "n_entries": 1, "n_open": 1,
                "hedge_notional": 1e5, "option_notional": 1e5, "margin": 2e5, "n_model_marks": 0}))
    return pd.concat(rows, ignore_index=True)


def test_spec_ids_are_unique_and_stable():
    a, b = Spec(), Spec(threshold=2.0)
    assert a.id == Spec().id and a.id != b.id


def test_cost_levels_map_to_cost_models():
    assert Spec(cost_level="zero").cost_model().commission_per_contract == 0.0
    assert Spec(cost_level="double").cost_model().hedge_bps == 2 * config.HEDGE_COST_BPS
    assert Spec(fill="mid").cost_model().fill_mode == "mid"


def test_grid_contains_primary_once_and_covers_every_axis():
    g = robustness.grid_specs()
    assert g.count(robustness.PRIMARY) == 1
    assert {s.variant for s in g} == set(robustness.VARIANTS)
    assert {s.fill for s in g} == {"bidask", "fraction", "mid"}
    assert {s.cost_level for s in g} == {"zero", "base", "double"}
    assert {s.hedge_every for s in g} == {1, 5}
    assert len({s.id for s in g}) == len(g)


def test_every_run_is_written_to_the_registry(tmp_path):
    reg = Registry(tmp_path / "registry.json")
    specs = [Spec(), Spec(threshold=2.0)]
    calls = []

    def run_fn(spec):
        calls.append(spec)
        return _daily(len(calls))

    table = robustness.run_sweep(specs, run_fn, reg)
    saved = json.loads((tmp_path / "registry.json").read_text())
    assert [e["id"] for e in saved] == [s.id for s in specs]
    assert Registry(tmp_path / "registry.json").n_variants() == 2
    assert {"XLE", "COMBINED"} <= set(table["ticker"])
    assert {"sharpe_filtered", "sharpe_always", "sharpe_diff"} <= set(table.columns)


def test_registry_counts_distinct_variants_and_reports_trial_variance(tmp_path):
    reg = Registry(tmp_path / "r.json")
    for i, spec in enumerate([Spec(), Spec(threshold=2.0), Spec()]):  # last is a rerun
        reg.record(spec, {"sharpe_filtered_daily": 0.01 * i, "sharpe_active_daily": 5.0 * i,
                          "sharpe_filtered": 1, "sharpe_always": 1, "n_obs": 100})
    assert reg.n_variants() == 2
    # latest run of each variant: Spec() -> 0.02, Spec(threshold=2) -> 0.01, from the filtered
    # Sharpes (the active Sharpes, 10 and 5, play no part)
    assert reg.trial_variance() == pytest.approx(np.var([0.02, 0.01], ddof=1))
    reg.record(Spec(threshold=1.5), {"sharpe_active_daily": 1.0})  # an old-format entry is ignored
    assert reg.trial_variance() == pytest.approx(np.var([0.02, 0.01], ddof=1))
    assert reg.n_variants() == 2  # old-format entries count toward neither N nor the variance


def test_registry_counts_variants_with_undefined_sharpe_in_n_but_not_variance(tmp_path):
    reg = Registry(tmp_path / "r.json")
    reg.record(Spec(), {"sharpe_filtered_daily": 0.02})
    reg.record(Spec(threshold=2.0), {"sharpe_filtered_daily": 0.01})
    reg.record(Spec(threshold=3.0), {"sharpe_filtered_daily": float("nan")})  # never traded
    reg.record(Spec(threshold=4.0), {"sharpe_filtered_daily": None})
    reloaded = Registry(tmp_path / "r.json")  # NaN survives the JSON round trip
    assert reloaded.n_variants() == 4
    assert reloaded.trial_variance() == pytest.approx(np.var([0.02, 0.01], ddof=1))


def test_registry_raises_when_fewer_than_two_variants_have_a_filtered_sharpe(tmp_path):
    reg = Registry(tmp_path / "r.json")
    with pytest.raises(robustness.RegistryError, match="at least 2"):
        reg.trial_variance()
    for i in range(3):  # an old-format registry: no filtered daily Sharpes at all
        reg.record(Spec(threshold=float(i)), {"sharpe_active_daily": 0.1, "n_obs": 10})
    for call in (reg.trial_variance, reg.n_variants):
        with pytest.raises(robustness.RegistryError, match="at least 2"):
            call()
    reg.record(Spec(), {"sharpe_filtered_daily": 0.01})
    with pytest.raises(robustness.RegistryError):  # one scored variant is still not enough
        reg.n_variants()
    with pytest.raises(robustness.RegistryError):
        robustness.freeze(reg, Spec(), tmp_path / "fr.json")


def test_analysis_start_is_first_entry_day():
    d = _daily(start="2020-01-06", end="2020-03-31")
    d.loc[(d["strategy"] == "always") & (d["date"] < "2020-02-03"), "n_entries"] = 0
    out = robustness.trim_to_analysis(d)
    assert out["date"].min() == pd.Timestamp("2020-02-03")


def test_variant_metrics_records_the_filtered_daily_sharpe():
    d = _daily(start="2020-01-06", end="2020-12-31", edge=0.001)
    m = robustness.variant_metrics(d, "COMBINED")
    f = robustness.returns(d, "filtered", "COMBINED")
    assert m["sharpe_filtered_daily"] == pytest.approx(f.mean() / f.std(ddof=1))
    assert m["sharpe_filtered"] == pytest.approx(m["sharpe_filtered_daily"] * np.sqrt(252))


def test_sweep_scores_every_spec_on_one_common_start(tmp_path):
    reg = Registry(tmp_path / "registry.json")
    starts = {Spec().id: "2018-01-02", Spec(threshold=2.0).id: "2018-03-01"}

    def run_fn(spec):
        d = _daily(1, start="2018-01-02", end="2018-12-31")
        late = pd.Timestamp(starts[spec.id])
        d.loc[(d["strategy"] == "always") & (d["date"] < late), "n_entries"] = 0
        return d

    table = robustness.run_sweep([Spec(), Spec(threshold=2.0)], run_fn, reg)
    common = pd.Timestamp("2018-03-01")
    assert (table["common_start"] == common).all()
    # the early spec's registry Sharpe is computed from the common start, not its own earlier one
    d = run_fn(Spec())
    f = robustness.returns(robustness.trim_from(d, common), "filtered", "COMBINED")
    assert reg.entries[0]["sharpe_filtered_daily"] == pytest.approx(f.mean() / f.std(ddof=1))
    assert reg.entries[0]["n_obs"] == len(f)
    assert reg.entries[0]["n_obs"] == reg.entries[1]["n_obs"]


def test_active_series_is_filtered_minus_always():
    d = _daily(start="2020-01-06", end="2020-03-31")
    a = robustness.active_series(d, "COMBINED")
    assert a.mean() == pytest.approx(0.0003)


def test_crisis_windows_slice_dates_and_withhold_holdout_windows():
    daily = _daily()
    pre = robustness.crisis_table(daily, holdout_done=False)
    assert set(pre["window"]) == {"2018-02", "2020-03", "2022"}
    row = pre[(pre["window"] == "2020-03") & (pre["strategy"] == "always")].iloc[0]
    sel = daily[(daily["ticker"] == "COMBINED") & (daily["strategy"] == "always")
                & (daily["date"].between("2020-03-01", "2020-03-31"))]
    assert row["n_days"] == len(sel) and row["total_return"] == pytest.approx(sel["ret_excess"].sum())
    post = robustness.crisis_table(daily, holdout_done=True)
    assert {"2024-08", "2025-04"} <= set(post["window"])


def test_pre_holdout_windows_never_include_post_holdout_dates():
    daily = _daily()
    pre = robustness.crisis_table(daily, holdout_done=False)
    assert not pre["window"].isin(["2024-08", "2025-04"]).any()


# ---- freeze and holdout -----------------------------------------------------------------------

def _frozen(tmp_path):
    reg = Registry(tmp_path / "registry.json")
    reg.record(Spec(), {"sharpe_active_daily": 0.02, "sharpe_filtered": 1.0, "sharpe_always": 0.5,
                        "sharpe_filtered_daily": 0.06, "n_obs": 100})
    reg.record(Spec(threshold=2.0), {"sharpe_filtered_daily": 0.04})
    robustness.freeze(reg, Spec(), tmp_path / "freeze.json")
    return reg


def test_holdout_runs_once_on_frozen_choice(tmp_path):
    _frozen(tmp_path)
    seen = []

    def run_fn(spec):
        seen.append(spec)
        return _daily(5)

    res = inference.evaluate_holdout(tmp_path / "freeze.json", tmp_path / "registry.json", run_fn,
                                     tmp_path / "holdout.json", n_boot=50)
    assert seen == [Spec()] and res["n_obs"] > 0 and "p_value" in res
    assert res["start"] >= str(config.HOLDOUT_START)
    with pytest.raises(HoldoutError, match="already"):
        inference.evaluate_holdout(tmp_path / "freeze.json", tmp_path / "registry.json", run_fn,
                                   tmp_path / "holdout.json", n_boot=50)


def test_holdout_refuses_when_registry_changed_after_freeze(tmp_path):
    reg = _frozen(tmp_path)
    reg.record(Spec(threshold=3.0), {"sharpe_active_daily": 0.0, "sharpe_filtered": 0,
                                     "sharpe_always": 0, "n_obs": 10})
    with pytest.raises(HoldoutError, match="changed after freezing"):
        inference.evaluate_holdout(tmp_path / "freeze.json", tmp_path / "registry.json",
                                   lambda s: _daily(), tmp_path / "holdout.json", n_boot=10)
    assert not (tmp_path / "holdout.json").exists()


def test_holdout_refuses_without_freeze_record(tmp_path):
    Registry(tmp_path / "registry.json")
    with pytest.raises(HoldoutError, match="freeze"):
        inference.evaluate_holdout(tmp_path / "freeze.json", tmp_path / "registry.json",
                                   lambda s: _daily(), tmp_path / "holdout.json", n_boot=10)


def test_crisis_table_random_rows_are_medians_over_draws_not_sums():
    idx = pd.bdate_range("2020-03-02", "2020-03-31")
    frames = [pd.DataFrame({"date": idx, "ticker": "COMBINED", "strategy": "random",
                            "params": f"p|seed={s}", "ret_excess": 0.001}) for s in range(5)]
    t = robustness.crisis_table(pd.concat(frames), holdout_done=False)
    row = t[(t["window"] == "2020-03") & (t["strategy"] == "random")].iloc[0]
    assert row["n_days"] == len(idx) and row["total_return"] == pytest.approx(0.001 * len(idx))


def test_primary_sample_start_is_a_fixed_config_constant_from_the_longest_warmup():
    assert config.SIGNAL_WARMUP_DAYS == 201  # premium_z: ceil(0.8 * 252) - 1; band needs only 147
    first = np.busday_offset(config.OPTION_START.isoformat(), 0, roll="forward")
    got = np.busday_count(first, np.datetime64(config.PRIMARY_SAMPLE_START))
    assert got == config.SIGNAL_WARMUP_DAYS + config.HOLIDAY_ALLOWANCE_DAYS
    assert config.PRIMARY_SAMPLE_START < config.HOLDOUT_START
