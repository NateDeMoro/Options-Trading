"""Run phases 1 to 4 end to end from cache, and the analysis stage on its own.

Run: uv run python -m vrp.run_all [--from-stage data|vol|analysis] [--n-random 1000]
     [--freeze] [--run-holdout]
Open when changing the pipeline order, the analysis tables/figures written, or the freeze and
holdout steps. Data downloads need the reader's own ThetaData key (phase 1); everything after
reads cached parquet. The analysis stage sweeps the robustness grid (recording every variant in
the registry), writes tables to data/results/tables and figures to figures/. `--freeze` stores the
chosen spec and the registry digest; `--run-holdout` then evaluates the frozen spec on dates on or
after HOLDOUT_START exactly once (it refuses if the registry changed after freezing). Once a
freeze record exists, re-running the analysis stage reuses the stored grid and never touches the
registry.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from vrp import config
from vrp.analysis import figures, inference, metrics, robustness
from vrp.analysis.robustness import PRIMARY, Registry, Spec

TABLES_DIR = config.RESULTS / "tables"
FIGURES_DIR = config.ROOT / "figures"
REGISTRY = config.RESULTS / "registry.json"
FREEZE = config.RESULTS / "freeze.json"
HOLDOUT_RESULT = config.RESULTS / "holdout.json"
SWEEP_DIR = config.RESULTS / "sweep"
VOL_PATHS = ("chains_dir", "underlying_dir", "rates_path")  # shared by the vol rebuild and the backtest
FAR_FUTURE = pd.Timestamp("2100-01-01")  # opens the dated view for the holdout run only


def _primary_rows(daily: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """Use to keep the rows of one spec: always-sell, its filtered strategy and its random draws."""
    pre = spec.params_prefix
    extra = f"{spec.variant}>{float(spec.threshold)}"
    p = daily["params"]
    keep = (((daily["strategy"] == "always") & (p == pre))
            | ((daily["strategy"] == "filtered") & (p == f"{pre}|{extra}"))
            | ((daily["strategy"] == "random") & p.str.startswith(f"{pre}|{extra}|seed=")))
    return daily[keep]


def headline_table(daily: pd.DataFrame) -> pd.DataFrame:
    """Use for metrics per (ticker, strategy); random-sell is the median over its draws."""
    rows = []
    for (t, name), g in daily.groupby(["ticker", "strategy"]):
        cap = metrics.capital_for(t)
        if name == "random":
            per = pd.DataFrame([metrics.summarize(x, cap) for _, x in g.groupby("params")])
            row = per.median().to_dict()
            row["n_draws"] = len(per)
        else:
            row = metrics.summarize(g, cap)
        rows.append({"ticker": t, "strategy": name, **row})
    return pd.DataFrame(rows)


def inference_table(daily: pd.DataFrame, registry: Registry, n_boot: int) -> pd.DataFrame:
    """Use for the primary tests: paired bootstrap of filtered minus always-sell Sharpe; deflated
    Sharpe of the filtered strategy's own Sharpe (trials and variance from the registry's filtered
    Sharpes); and the random-sell rank (share at or above the filter, with a +1 correction)."""
    f = robustness.returns(daily, "filtered")
    a = robustness.returns(daily, "always")
    boot = inference.bootstrap_sharpe_diff(f, a, n_boot=n_boot)
    dsr = inference.deflated_from_series(f, max(registry.n_variants(), 1), registry.trial_variance())
    rnd = daily[(daily["strategy"] == "random") & (daily["ticker"] == "COMBINED")]
    sr_rand = [metrics.sharpe(g.set_index("date")["ret_excess"]) for _, g in rnd.groupby("params")]
    sf = metrics.sharpe(f)
    share = (float((1 + (pd.Series(sr_rand) >= sf).sum()) / (1 + len(sr_rand)))
             if sr_rand and np.isfinite(sf) else float("nan"))
    return pd.DataFrame([{"sharpe_filtered": sf, "sharpe_always": metrics.sharpe(a), **boot, **dsr,
                          "n_random": len(sr_rand), "share_random_at_or_above_filtered": share}])


def run_analysis(run_fn, forecasts: pd.DataFrame, grids: dict, tables_dir, figures_dir, registry_path,
                 freeze_path, holdout_path, n_random: int = 1000, n_boot: int = 2000) -> dict:
    """Use to sweep the grid, write every table and figure; returns {file name: path}.

    run_fn(spec, n_random=0) -> daily frame (always/filtered[/random], per ticker plus COMBINED).
    forecasts: date, ticker, har_forecast, realized_fwd and iv30 for the forecast figure.
    """
    tables_dir, figures_dir = Path(tables_dir), Path(figures_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    registry = Registry(registry_path)
    frozen = Path(freeze_path).exists()
    grid_path = tables_dir / "robustness_grid.csv"
    primary = _primary_rows(run_fn(PRIMARY, n_random), PRIMARY)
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
    for name, df in (("headline_metrics.csv", headline_table(primary)),
                     ("inference.csv", inference_table(primary, registry, n_boot)),
                     ("crisis_windows.csv", robustness.crisis_table(full, holdout_done))):
        df.to_csv(tables_dir / name, index=False)
        out[name] = tables_dir / name
    base = ((grid["ticker"] == "COMBINED") & (grid["fill"] == PRIMARY.fill)
            & (grid["cost_level"] == PRIMARY.cost_level) & (grid["hedge_every"] == PRIMARY.hedge_every))
    combined = grid[base]  # signal x threshold at the primary fill, cost and hedge settings
    out["equity_curves.png"] = figures.plot_equity(primary, figures_dir / "equity_curves.png")
    out["drawdowns.png"] = figures.plot_drawdowns(primary, figures_dir / "drawdowns.png")
    out["forecast_vs_realized.png"] = figures.plot_forecast_vs_realized(
        forecasts, figures_dir / "forecast_vs_realized.png")
    out["threshold_heatmap.png"] = figures.plot_threshold_heatmap(
        combined, figures_dir / "threshold_heatmap.png")
    out["vol_surface.png"] = figures.plot_surface(grids, figures_dir / "vol_surface.png")
    return out


def freeze_choices(registry_path, freeze_path, spec: Spec = PRIMARY) -> dict:
    """Use once the sweep is done and choices are final: lock the spec and the registry digest."""
    return robustness.freeze(Registry(registry_path), spec, freeze_path)


def run_holdout(run_fn, freeze_path, registry_path, result_path, n_boot: int = 2000) -> dict:
    """Use once on the frozen spec; run_fn(spec, n_random=0) must cover dates after HOLDOUT_START."""
    return inference.evaluate_holdout(freeze_path, registry_path, lambda s: run_fn(s, 0), result_path,
                                      n_boot=n_boot)


# ---- real-data wiring --------------------------------------------------------------------------

def make_runner(tickers, holdout=config.HOLDOUT_START, tag: str = "pre", scratch=SWEEP_DIR,
                start=None, **paths):
    """Use for the real run_fn(spec, n_random=0): the phase 3 backtest for one spec.

    The primary spec with random draws writes the canonical data/results outputs; sweep specs
    write scratch files under `scratch` (data/results/sweep). `holdout` is the date the dated view cuts at;
    `start` is the first simulated day (the holdout run starts at HOLDOUT_START).
    """
    from vrp.backtest import build

    def run_fn(spec: Spec, n_random: int = 0) -> pd.DataFrame:
        names = ("always", "filtered") + (("random",) if n_random else ())
        canonical = spec == PRIMARY and n_random > 0 and tag == "pre"
        d = Path(scratch) / tag
        out = ({} if canonical or "out_daily" in paths else
               {"out_daily": d / "daily.parquet", "out_positions": d / "pos.parquet",
                "out_skips": d / "skips.parquet"})
        daily, _, _ = build.run(tickers, names, spec.cost_model(), spec.variant, spec.threshold,
                                n_random, spec.hedge_every, holdout=holdout, start=start, **paths, **out)
        return daily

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

    def run_fn(spec: Spec, n_random: int = 0) -> pd.DataFrame:
        if not fpath.exists():
            d.mkdir(parents=True, exist_ok=True)
            vol_build.run(tickers, holdout=FAR_FUTURE, forecasts_path=fpath, iv30_path=ipath,
                          eval_path=d / "forecast_eval.csv",
                          **{k: v for k, v in paths.items() if k in VOL_PATHS})
        return make_runner(tickers, holdout=FAR_FUTURE, tag="holdout", start=config.HOLDOUT_START,
                           forecasts_path=fpath, iv30_path=ipath, **paths)(spec, 0)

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
    ap.add_argument("--n-random", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--freeze", action="store_true", help="lock the primary spec and registry")
    ap.add_argument("--run-holdout", action="store_true", help="evaluate the frozen spec once")
    a = ap.parse_args(argv)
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
        print(freeze_choices(REGISTRY, FREEZE))
    if a.run_holdout:
        res = run_holdout(make_holdout_runner(a.tickers), FREEZE, REGISTRY, HOLDOUT_RESULT, a.n_boot)
        print(json.dumps({k: res[k] for k in ("start", "end", "sharpe_filtered", "sharpe_always",
                                              "diff", "ci_low", "ci_high", "p_value")}, indent=1))
        analysis()  # adds the post-holdout crisis windows; the registry is locked
    print(f"tables in {TABLES_DIR}, figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
