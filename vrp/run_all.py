"""Run phases 1 to 4 end to end from cache, and the analysis stage on its own.

Run: uv run python -m vrp.run_all [--from-stage data|vol|analysis] [--n-random 0|1]
     [--freeze] [--run-holdout]
Pre-registered design (README "Hypothesis"): the headline is the filtered strategy on its own
(filtered_headline.csv: total P&L, excess return, Sharpe vs T-bills by studentized block bootstrap,
drawdown, CVaR); the primary test is the alpha of the filtered daily excess returns on always-sell's
(vrp.analysis.alpha: joint day-pair block bootstrap, one-sided; passes at p < 0.05 at both the 63-
and the 126-day block). Supporting: the trade-level skill test (vrp.analysis.skill), always-sell vs
T-bills, the filtered-minus-always Sharpe difference, the deflated Sharpe and the shifted-baseline ranks.
Open when changing the pipeline order, the analysis tables/figures written, or the freeze and
holdout steps. Data downloads need the reader's own ThetaData key (phase 1); everything after
reads cached parquet. The analysis stage sweeps the robustness grid (recording every variant in
the registry), writes tables to data/results/tables (level metrics are labelled `_at_actual_exposure`) and
figures to figures/. `--freeze` stores the
chosen spec, the registry digest, the git commit, the config and source hashes and the grid (refusing on a dirty tree); `--run-holdout` then evaluates the frozen spec on dates on or
after HOLDOUT_START exactly once (it refuses if the registry, the config hash or the source fingerprint changed after freezing, or the tree is dirty). Once a
freeze record exists, re-running the analysis stage reuses the stored grid and never touches the
registry.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from vrp import config
from vrp.analysis import alpha, figures, inference, metrics, robustness, skill
from vrp.analysis.robustness import PRIMARY, RANDOM_STRATEGIES, Registry, Spec

TABLES_DIR = config.RESULTS / "tables"
FIGURES_DIR = config.ROOT / "figures"
REGISTRY = config.RESULTS / "registry.json"
FREEZE = config.RESULTS / "freeze.json"
HOLDOUT_RESULT = config.RESULTS / "holdout.json"
SWEEP_DIR = config.RESULTS / "sweep"
VOL_PATHS = ("chains_dir", "underlying_dir", "rates_path")  # shared by the vol rebuild and the backtest
FAR_FUTURE = pd.Timestamp("2100-01-01")  # opens the dated view for the holdout run only


def _primary_rows(daily: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """Use to keep the rows of one spec: always-sell, its filtered strategy and its shifted-pattern
    random draws (per-ticker and common shift)."""
    pre = spec.params_prefix
    extra = f"{spec.variant}>{float(spec.threshold)}"
    p = daily["params"]
    keep = (((daily["strategy"] == "always") & (p == pre))
            | ((daily["strategy"] == "filtered") & (p == f"{pre}|{extra}"))
            | (daily["strategy"].isin(RANDOM_STRATEGIES) & p.str.startswith(f"{pre}|{extra}|seed=")))
    return daily[keep]


def headline_table(daily: pd.DataFrame) -> pd.DataFrame:
    """Use for metrics per (ticker, strategy); random baselines are medians over their draws.

    Level metrics are at actual exposure, with `mean_open` (average open positions) beside them;
    the vm_* tail metrics rescale each series to always-sell's realized volatility for the ticker.
    """
    always_vol = {t: metrics.ann_vol(g.sort_values("date")["ret_excess"])
                  for (t, name), g in daily.groupby(["ticker", "strategy"]) if name == "always"}
    rows = []
    for (t, name), g in daily.groupby(["ticker", "strategy"]):
        cap = metrics.capital_for(t)
        tv = always_vol.get(t, float("nan"))
        if name in RANDOM_STRATEGIES:
            per = pd.DataFrame([metrics.summarize(x, cap, target_vol=tv) for _, x in g.groupby("params")])
            row = per.median().to_dict()
            row["n_draws"] = len(per)
        else:
            row = metrics.summarize(g, cap, target_vol=tv)
        rows.append({"ticker": t, "strategy": name, **row})
    return pd.DataFrame(rows)


def _random_rank(daily: pd.DataFrame, strategy: str, sf: float) -> tuple[float, int]:
    """Share of a baseline's draws whose COMBINED Sharpe is at or above the filter's (+1 corrected)."""
    rnd = daily[(daily["strategy"] == strategy) & (daily["ticker"] == "COMBINED")]
    sr = [metrics.sharpe(g.set_index("date")["ret_excess"]) for _, g in rnd.groupby("params")]
    share = (float((1 + (pd.Series(sr) >= sf).sum()) / (1 + len(sr)))
             if sr and np.isfinite(sf) else float("nan"))
    return share, len(sr)


BASELINES = (("random_common", "REFERENCE"), ("random", "secondary"))


def final_rank_table(daily: pd.DataFrame) -> pd.DataFrame:
    """Use for where the filter's final cumulative excess return falls among the shifted-pattern
    draws, per ticker and COMBINED: rank_share is the share of draws at or above it (+1
    corrected). Returns are at actual exposure; the common-shift baseline is the reference."""
    rows = []
    for t in sorted(daily["ticker"].unique()):
        f = robustness.returns(daily, "filtered", t)
        if f.empty:
            continue
        final = float(f.sum())
        for name, role in BASELINES:
            n = int(daily[(daily["strategy"] == name) & (daily["ticker"] == t)]["params"].nunique())
            if n:
                rows.append({"ticker": t, "baseline": name, "role": role, "n_draws": n,
                             "filtered_final_return_at_actual_exposure": final,
                             "rank_share": figures.random_final_rank(daily, final, t, name)})
    return pd.DataFrame(rows, columns=["ticker", "baseline", "role", "n_draws",
                                       "filtered_final_return_at_actual_exposure", "rank_share"])


def standalone_table(daily: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Use for the headline "is the filtered strategy good on its own?": one row of the filtered
    equal-capital portfolio's total P&L, annualized excess return, Sharpe with its one-sided test
    against zero (studentized block bootstrap), max drawdown, CVaR and mean open positions. Level
    metrics are labelled at actual exposure (`ann_return` is the excess return over T-bills)."""
    s = inference.standalone_filtered(daily, n_boot)
    test = s.pop("sharpe_test")
    row = {**s, "sharpe_p_value": test["p_value"], "sharpe_se": test["se"],
           "sharpe_ci_low_1s": test["ci_low_1s"], "sharpe_n_eff": test["n_eff"]}
    return metrics.label_actual_exposure(pd.DataFrame([row]))


INFERENCE_COLUMNS = ["test", "estimate", "se", "p_value", "ci_low_1s", "n_obs", "n_eff", "mde",
                     *[f"p_block_{b}" for b in config.SKILL_SENSITIVITY_BLOCKS],
                     "passes", "beta", "se_hac", "ir", "block_too_long", "sharpe_filtered", "sharpe_always", "n_trials", "sr0_daily",
                     "dsr_n_obs", "dsr", "rank_share", "n_random", "note"]


def inference_table(daily: pd.DataFrame, registry: Registry, n_boot: int,
                    positions: pd.DataFrame | None = None, start=config.PRIMARY_SAMPLE_START,
                    end=config.HOLDOUT_START) -> pd.DataFrame:
    """Use for the pre-registered tests, one row each (all p-values one-sided).

    1. always_vs_tbills and 2. filtered_vs_tbills: Sharpe of daily excess returns above zero
    (studentized block bootstrap); row 2 also carries the deflated Sharpe (trials = signal x
    threshold variants, effective sample size from the bootstrap). 3. alpha_vs_always (PRIMARY,
    `passes` at p < 0.05 at both the 63- and 126-day blocks): the filtered daily excess returns
    regressed on always-sell's (estimate = annualized alpha; beta, HAC SE and residual IR beside it),
    with `alpha_vs_always_<ticker>` rows (SPY alone included) and `alpha_rank_common_shift` (the
    alpha's rank among the common-shift draws, last). Supporting: skill_pooled (`passes` at both
    blocks, from config.SKILL_PASS_BLOCKS) and skill_spy: the skill regression on always-sell's
    positions, when `positions` are given. Also filtered_minus_always (a joint test of skill and exposure,
    uninformative when always-sell's Sharpe is near zero) and the random-baseline ranks of the
    filtered Sharpe: one common shift across tickers is the reference, the per-ticker shift is
    secondary (it breaks cross-ticker clustering). Standard errors, effective n, minimum detectable
    slopes and Sharpe intervals are approximate (the bootstrap SE runs about 6-16% small in heavy tails).
    """
    f = robustness.returns(daily, "filtered")
    a = robustness.returns(daily, "always")
    sf, sa = metrics.sharpe(f), metrics.sharpe(a)
    rows = []

    def add(test, estimate, boot=None, **kw):
        b = boot or {}
        rows.append({"test": test, "estimate": estimate, "se": b.get("se"), "p_value": b.get("p_value"),
                     "ci_low_1s": b.get("ci_low_1s"), "n_obs": b.get("n_obs"), "n_eff": b.get("n_eff"),
                     "sharpe_filtered": sf, "sharpe_always": sa, **kw})

    add("always_vs_tbills", sa, inference.bootstrap_sharpe_vs_zero(a, n_boot=n_boot),
        note="Sharpe of daily excess returns, equal-capital XLE+XLF+XLK, above zero (SE and n_eff approximate)")
    boot_f = inference.bootstrap_sharpe_vs_zero(f, n_boot=n_boot)
    dsr = inference.deflated_from_series(f, max(registry.n_variants(), 1), registry.trial_variance(),
                                         n_eff=boot_f["n_eff"])
    add("filtered_vs_tbills", sf, boot_f, n_trials=dsr["n_trials"], sr0_daily=dsr["sr0_daily"],
        dsr_n_obs=dsr["dsr_n_obs"], dsr=dsr["dsr"],
        note="same statistic for the filtered strategy; dsr deflates by signal x threshold trials")
    ares = alpha.alpha_results(daily, n_boot)

    def add_alpha(test, r, note):
        add(test, r["alpha_ann"], se=r["se"], p_value=r["p_value"], n_obs=r["n_obs"],
            **{c: r[c] for c in r if c.startswith("p_block_")}, passes=r.get("passes"), beta=r["beta"],
            se_hac=r["se_hac"], ir=r["ir"], block_too_long=r["block_too_long"], note=note)

    add_alpha("alpha_vs_always", ares["primary"],
              "PRIMARY: annualized alpha of filtered on always-sell daily excess returns, joint day-pair "
              "block bootstrap (SE approximate; HAC SE cross-check)")
    for t, r in ares["tickers"].items():
        add_alpha(f"alpha_vs_always_{t.lower()}", r, "secondary: same regression for this ticker alone"
                  if t == "SPY" else "secondary: same regression for this ticker")
    if positions is not None:
        rows_s, _ = skill.skill_tables(positions, start, end, n_boot=n_boot)
        for _, r in rows_s.iterrows():
            primary = r["sample"] == "pooled"
            rows.append({"test": f"skill_{r['sample'].lower()}", "estimate": r["slope"], "se": r["se"],
                         "p_value": r["p_value"], "n_obs": r["n_positions"], "n_eff": r["n_eff"],
                         "mde": r["mde_slope"], **{c: r[c] for c in r.index if c.startswith("p_block_")},
                         "sharpe_filtered": sf, "sharpe_always": sa,
                         "passes": skill.passes_row(r) if primary else None,
                         "block_too_long": r["block_too_long"],
                         "note": ("supporting: slope of return on premium on entry band_z, ticker fixed "
                                  "effects, date-block bootstrap (SE, mde and n_eff approximate)" if primary else "secondary: SPY alone")})
    diff = inference.bootstrap_sharpe_diff(f, a, n_boot=n_boot)
    add("filtered_minus_always", diff["diff"], diff,
        note="joint test of skill and exposure; uninformative when always-sell's Sharpe is near zero")
    for name, label, role in (("random_common", "random_rank_common_shift", "REFERENCE"),
                              ("random", "random_rank_shift", "secondary")):
        share, n = _random_rank(daily, name, sf)
        if n:
            add(label, sf, rank_share=share, n_random=n,
                note=(f"{role}: share of shifted-pattern draws with Sharpe at or above the filter's (+1 corrected); "
                      + ("one shift common to all tickers keeps the filter's cross-ticker clustering"
                         if name == "random_common" else
                         "per-ticker shifts break that clustering and bias the rank against the filter")))
    if ares["rank"]:
        add("alpha_rank_common_shift", ares["primary"]["alpha_ann"], rank_share=ares["rank"]["rank_share"],
            n_random=ares["rank"]["n_random"],
            note="REFERENCE: share of common-shift draws whose alpha on always-sell is at or above the "
                 "filter's (+1 corrected)")
    return pd.DataFrame(rows).reindex(columns=INFERENCE_COLUMNS)


def run_analysis(run_fn, forecasts: pd.DataFrame, grids: dict, tables_dir, figures_dir, registry_path,
                 freeze_path, holdout_path, n_random: int = 1000, n_boot: int = 2000) -> dict:
    """Use to sweep the grid, write every table and figure; returns {file name: path}.

    run_fn(spec, n_random=0) -> daily frame (always/filtered[/random], per ticker plus COMBINED).
    forecasts: date, ticker, har_forecast, realized_fwd and iv30 for the forecast figure.
    The skill test (answer 3) needs always-sell's positions with `entry_band_z`: it uses
    `run_fn.positions_for(PRIMARY)` when the runner provides it (make_runner does) and is skipped
    otherwise.
    """
    tables_dir, figures_dir = Path(tables_dir), Path(figures_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    registry = Registry(registry_path)
    frozen = Path(freeze_path).exists()
    grid_path = tables_dir / "robustness_grid.csv"
    primary = _primary_rows(run_fn(PRIMARY, n_random), PRIMARY)
    positions_for = getattr(run_fn, "positions_for", None)
    primary_positions = positions_for(PRIMARY) if positions_for else None  # before the sweep reruns it
    sample_start = pd.Timestamp(config.PRIMARY_SAMPLE_START)  # fixed in config, not from the grid
    if frozen and grid_path.exists():
        grid = pd.read_csv(grid_path)  # the registry is locked; reuse the stored sweep
        if "common_start" in grid:
            grid["common_start"] = pd.to_datetime(grid["common_start"])
    else:
        grid = robustness.run_sweep(robustness.grid_specs(), run_fn, registry, start=sample_start)
        grid.to_csv(grid_path, index=False)
    primary = robustness.trim_from(primary, sample_start)  # the same start as every sweep spec
    holdout_done = Path(holdout_path).exists()
    full = primary
    if holdout_done:
        hd = pd.read_parquet(Path(holdout_path).with_suffix(".daily.parquet"))
        full = pd.concat([primary, _primary_rows(hd, PRIMARY)], ignore_index=True)
    out = {"robustness_grid.csv": grid_path}
    tables = [("filtered_headline.csv", standalone_table(primary, n_boot)),
              ("headline_metrics.csv", metrics.label_actual_exposure(headline_table(primary))),
              ("inference.csv", inference_table(primary, registry, n_boot, primary_positions)),
              ("crisis_windows.csv", metrics.label_actual_exposure(robustness.crisis_table(full, holdout_done))),
              ("random_final_rank.csv", final_rank_table(primary))]
    if primary_positions is not None:
        tables.append(("skill_quintiles.csv", skill.quintile_tables(
            primary_positions, config.PRIMARY_SAMPLE_START, config.HOLDOUT_START)))
    for name, df in tables:
        df.to_csv(tables_dir / name, index=False)
        out[name] = tables_dir / name
    base = ((grid["ticker"] == "COMBINED") & (grid["fill"] == PRIMARY.fill)
            & (grid["cost_level"] == PRIMARY.cost_level) & (grid["hedge_every"] == PRIMARY.hedge_every)
            & (grid["sizing"] == PRIMARY.sizing if "sizing" in grid else True))
    combined = grid[base]  # signal x threshold at the primary fill, cost and hedge settings
    out["equity_curves.png"] = figures.plot_equity(primary, figures_dir / "equity_curves.png")
    out["drawdowns.png"] = figures.plot_drawdowns(primary, figures_dir / "drawdowns.png")
    out["forecast_vs_realized.png"] = figures.plot_forecast_vs_realized(
        forecasts, figures_dir / "forecast_vs_realized.png")
    out["threshold_heatmap.png"] = figures.plot_threshold_heatmap(
        combined, figures_dir / "threshold_heatmap.png")
    out["vol_surface.png"] = figures.plot_surface(grids, figures_dir / "vol_surface.png")
    return out


def freeze_choices(registry_path, freeze_path, spec: Spec = PRIMARY, holdout_path=None,
                   force_refreeze: bool = False) -> dict:
    """Use once the sweep is done and choices are final: lock the spec, the registry digest, the
    git commit, the config and source hashes, the processed-inputs hash and the grid. Refuses to
    replace an existing freeze or to freeze after a holdout result unless `force_refreeze`."""
    holdout_path = Path(freeze_path).with_name(HOLDOUT_RESULT.name) if holdout_path is None else holdout_path
    return robustness.freeze(Registry(registry_path), spec, freeze_path, holdout_path=holdout_path,
                             force_refreeze=force_refreeze)


def run_holdout(run_fn, freeze_path, registry_path, result_path, n_boot: int = 2000) -> dict:
    """Use once on the frozen spec; run_fn(spec, n_random=0) must cover dates after HOLDOUT_START.
    The headline metrics and alpha regression (descriptive on the holdout) need only the daily frame; the skill test uses `run_fn.positions_for` when it exists."""
    return inference.evaluate_holdout(freeze_path, registry_path, lambda s: run_fn(s, 0), result_path,
                                      n_boot=n_boot, positions_fn=getattr(run_fn, "positions_for", None))


# ---- real-data wiring --------------------------------------------------------------------------

def make_runner(tickers, holdout=config.HOLDOUT_START, tag: str = "pre", scratch=SWEEP_DIR,
                start=None, positions_cache: dict | None = None, **paths):
    """Use for the real run_fn(spec, n_random=0): the phase 3 backtest for one spec.

    `run_fn.positions_for(spec)` returns always-sell's positions (with `entry_band_z`) from that
    spec's latest run, for the skill test; `positions_cache` lets runners share the store.

    The primary spec with random draws writes the canonical data/results outputs; sweep specs
    write scratch files under `scratch` (data/results/sweep). `holdout` is the date the dated view cuts at;
    `start` is the first simulated day (the holdout run starts at HOLDOUT_START).
    """
    from vrp.backtest import build

    def run_fn(spec: Spec, n_random: int = 0) -> pd.DataFrame:
        names = ("always", "filtered") + (config.BASELINE_STRATEGIES if n_random else ())
        canonical = spec == PRIMARY and n_random > 0 and tag == "pre"
        d = Path(scratch) / tag
        out = ({} if canonical or "out_daily" in paths else
               {"out_daily": d / "daily.parquet", "out_positions": d / "pos.parquet",
                "out_skips": d / "skips.parquet"})
        daily, positions, _ = build.run(tickers, names, spec.cost_model(), spec.variant, spec.threshold,
                                        n_random, spec.hedge_every, sizing=spec.sizing,
                                        shift_step=config.BASELINE_SHIFT_STEP, holdout=holdout,
                                        start=start, **paths, **out)
        cache[spec.id] = positions[positions["strategy"] == "always"]
        return daily

    cache = {} if positions_cache is None else positions_cache
    run_fn.positions_for = lambda spec: cache.get(spec.id)
    return run_fn


def make_holdout_runner(tickers, inputs_dir=None, **paths):
    """Use for the one holdout run: rebuild forecasts and IV past the holdout, then backtest from HOLDOUT_START
    (positions opened earlier are never simulated, so none of their P&L enters the holdout).

    Phase 2 outputs are pre-holdout only, so this extends them into a separate directory; the
    walk-forward fits are expanding, so forecasts before the holdout are unchanged (tested in
    tests/test_analysis_integration.py). `paths` (chains_dir, underlying_dir, rates_path) override
    the data locations for both the vol rebuild and the backtest; tests use them.
    """
    from vrp.vol import build as vol_build

    d = Path(inputs_dir) if inputs_dir else config.RESULTS / "holdout_inputs"
    fpath, ipath = d / "forecasts.parquet", d / "iv30.parquet"
    cache: dict = {}

    def run_fn(spec: Spec, n_random: int = 0) -> pd.DataFrame:
        if not fpath.exists():
            d.mkdir(parents=True, exist_ok=True)
            vol_build.run(tickers, holdout=FAR_FUTURE, forecasts_path=fpath, iv30_path=ipath,
                          eval_path=d / "forecast_eval.csv",
                          **{k: v for k, v in paths.items() if k in VOL_PATHS})
        return make_runner(tickers, holdout=FAR_FUTURE, tag="holdout", start=config.HOLDOUT_START,
                           positions_cache=cache, forecasts_path=fpath, iv30_path=ipath, **paths)(spec, 0)

    run_fn.positions_for = lambda spec: cache.get(spec.id)
    return run_fn


def _surface_grids(ticker: str, iv30: pd.DataFrame) -> dict:
    """Use to build the calm (lowest iv30) and stressed (highest iv30) date IV grids for the figure."""
    from vrp.vol import surface
    from vrp.vol.build import load_rates

    g = iv30[iv30["ticker"] == ticker].dropna(subset=["iv30"])
    rates = load_rates(config.RAW_RATES)
    out = {}
    for label, row in (("calm", g.loc[g["iv30"].idxmin()]), ("stressed", g.loc[g["iv30"].idxmax()])):
        d = pd.Timestamp(row["date"])
        day = pd.read_parquet(config.CHAINS / f"{ticker}.parquet", filters=[("date", "==", d)])
        out[f"{ticker} {label} {d.date()}"] = surface.iv_grid(day, float(rates.reindex([d], method="ffill").iloc[0]))
    return out


def main(argv=None) -> None:
    """Use to run the pipeline from the command line."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tickers", nargs="+", default=config.TICKERS)
    ap.add_argument("--from-stage", default="data", choices=["data", "vol", "analysis"])
    ap.add_argument("--n-random", type=int, default=1,
                    help="0 skips the shifted-pattern baselines; any positive value runs the systematic "
                         "monthly common shifts (config.BASELINE_SHIFT_STEP)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--freeze", action="store_true", help="lock the primary spec and registry")
    ap.add_argument("--force-refreeze", action="store_true",
                    help="with --freeze: replace an existing freeze record or freeze although a holdout "
                         "result exists (deliberate, recorded as refrozen_at; never needed normally)")
    ap.add_argument("--run-holdout", action="store_true", help="evaluate the frozen spec once")
    ap.add_argument("--workers", type=int, default=config.BACKTEST_WORKERS,
                    help="backtest replay processes (each holds every ticker's chains, ~1.5 GB); 0 or 1 = serial")
    a = ap.parse_args(argv)
    config.BACKTEST_WORKERS, config.BACKTEST_PROGRESS = a.workers, True
    stages = ["data", "vol", "analysis"]  # the backtest runs inside the analysis stage
    start = stages.index(a.from_stage)
    if start <= 0:
        from vrp.data import build as data_build
        data_build.main([])
    if start <= 1:
        from vrp.vol import build as vol_build
        vol_build.run(a.tickers)
    forecasts = pd.read_parquet(config.FORECASTS).merge(
        pd.read_parquet(config.IV30)[["date", "ticker", "iv30"]], on=["date", "ticker"], how="left")
    ticker = "SPY" if "SPY" in a.tickers else a.tickers[0]
    grids = _surface_grids(ticker, pd.read_parquet(config.IV30))

    def analysis():
        run_analysis(make_runner(a.tickers), forecasts, grids, TABLES_DIR, FIGURES_DIR, REGISTRY, FREEZE,
                     HOLDOUT_RESULT, a.n_random, a.n_boot)

    analysis()
    if a.freeze:
        print(freeze_choices(REGISTRY, FREEZE, force_refreeze=a.force_refreeze))
    if a.run_holdout:
        res = run_holdout(make_holdout_runner(a.tickers), FREEZE, REGISTRY, HOLDOUT_RESULT, a.n_boot)
        print(json.dumps({k: res[k] for k in ("headline", "standalone_filtered", "primary_alpha", "start", "end", "answer1_always",
                                              "answer2_filtered")}, indent=1, default=float))
        analysis()  # adds the post-holdout crisis windows; the registry is locked
    print(f"tables in {TABLES_DIR}, figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
