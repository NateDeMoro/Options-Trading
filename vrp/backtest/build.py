"""Phase 3 entry point: run the backtest and write daily P&L, positions and skipped days.

Run: uv run python -m vrp.backtest.build [--tickers SPY] [--strategies always filtered random random_common]
     [--fill mid --zero-costs] [--sizing fixed|inv_iv] [--variant band_z --threshold 1] [--n-random 20]
Open when changing the outputs (data/results/daily_pnl.parquet, positions.parquet,
skipped_days.parquet), the strategy/parameter registry or the CLI. Only dates before
HOLDOUT_START are read or written. Daily rows carry total and excess P&L and returns (excess is
total minus the T-bill return on the capital base); the COMBINED rows sum the equal-capital
XLE, XLF, XLK portfolio.
"""
import argparse
import atexit
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pandas as pd

from vrp import config, progress
from vrp.backtest import strategies
from vrp.backtest.costs import CostModel
from vrp.backtest.engine import DatedView, Engine, EngineParams
from vrp.data.calendar import TradingCalendar
from vrp.data.fetch_underlying import read_cached
from vrp.signal import compute_signals
from vrp.vol.build import load_rates

SUM_COLS = ["pnl_total", "pnl_option", "pnl_hedge", "pnl_cost", "pnl_interest", "pnl_excess", "cash",
            "equity", "margin", "n_open", "n_entries", "hedge_notional", "option_notional",
            "n_model_marks", "n_corp_closed", "n_open_legs"]


def load_cached_calendar(cache_dir=config.RAW_CALENDAR) -> TradingCalendar:
    """Use for the holiday-aware calendar from the phase 1 cache; raises if nothing is cached."""
    return TradingCalendar.from_cache(cache_dir)


def signal_table(forecasts: pd.DataFrame, iv30: pd.DataFrame, calendar: TradingCalendar) -> pd.DataFrame:
    """Use to merge phase 2 outputs and compute every signal variant (columns of compute_signals)."""
    m = forecasts.merge(iv30[["date", "ticker", "iv30"]], on=["date", "ticker"], how="inner")
    df = m.rename(columns={"iv30": "iv", "har_forecast": "forecast", "error_band": "band"})
    return compute_signals(df[["date", "ticker", "iv", "forecast", "band"]], calendar=calendar)


def signal_inputs(forecasts: pd.DataFrame, iv30: pd.DataFrame, calendar: TradingCalendar,
                  variant: str) -> pd.DataFrame:
    """Use to merge phase 2 outputs and compute the chosen signal variant as column `signal`."""
    sig = signal_table(forecasts, iv30, calendar)
    return sig.assign(signal=sig[variant])[["date", "ticker", "signal"]]


def attach_entry_band_z(positions: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Use to add `entry_band_z` (the band_z on each position's entry date) for the skill test."""
    if positions.empty:
        return positions.assign(entry_band_z=pd.Series(dtype=float))
    key = table[["date", "ticker", "band_z"]].assign(date=lambda d: pd.DatetimeIndex(d["date"]).normalize())
    key = key.rename(columns={"date": "entry_date", "band_z": "entry_band_z"})
    return positions.merge(key, on=["entry_date", "ticker"], how="left")


def params_id(costs: CostModel, hedge_every: int, extra: str = "", sizing: str = "fixed") -> str:
    """Use as the parameter-set label stored beside every output row (sizing only when not fixed)."""
    s = (f"fill={costs.fill_mode}|frac={costs.fill_fraction}|comm={costs.commission_per_contract}"
         f"|fee={costs.option_fee_per_contract}|hspread={costs.hedge_spread_per_share}"
         f"|hcomm={costs.hedge_commission_per_share}|hedge_every={hedge_every}")
    if sizing != "fixed":
        s += f"|sizing={sizing}"
    return f"{s}|{extra}" if extra else s


def combine(daily: pd.DataFrame, tickers, capital: float) -> pd.DataFrame:
    """Use to sum per-ticker daily rows into the equal-capital portfolio (all tickers required).

    Each date's returns divide by the capital of the tickers that have a row that date, so
    a ticker whose history starts later does not dilute the earlier combined returns. That
    per-date capital is kept in the `capital` column so turnover and margin share use the same base.
    """
    d = daily[daily["ticker"].isin(tickers)]
    if d["ticker"].nunique() < len(tickers):
        return d.iloc[0:0]
    g = d.groupby("date")[SUM_COLS].sum().reset_index()
    cap = capital * d.groupby("date")["ticker"].nunique().reindex(g["date"]).to_numpy()
    g["capital"] = cap  # that date's capital base: metrics divide margin and notional by it too
    g["ret_total"], g["ret_excess"] = g["pnl_total"] / cap, g["pnl_excess"] / cap
    g["ticker"] = "COMBINED"
    return g


def _entry_days(daily) -> set:
    return set(daily.loc[daily["n_entries"] > 0, "date"])


def _load_inputs(tickers, chains_dir, underlying_dir, rates_path, holdout) -> dict:
    """Use to load what every replay reads (the dated view, rates and per-ticker first chain day)."""
    chains, ohlc = {}, {}
    for t in tickers:
        chains[t] = pd.read_parquet(Path(chains_dir) / f"{t}.parquet",
                                    filters=[("date", "<", pd.Timestamp(holdout))])
        ohlc[t] = read_cached(Path(underlying_dir) / f"{t}.parquet")  # as-traded dividends
    return {"view": DatedView(chains, ohlc, holdout=holdout), "rates": load_rates(rates_path),
            "first": {t: chains[t]["date"].min() for t in tickers},
            "index": {t: ohlc[t].index for t in tickers}, "holdout": pd.Timestamp(holdout)}


def _make_strategy(desc: tuple, frame: pd.DataFrame):
    """Use to build a strategy from its picklable description inside whichever process replays it."""
    kind = desc[0]
    if kind == "always":
        return strategies.AlwaysSell(frame)
    if kind == "filtered":
        return strategies.Filtered(frame)
    _, seed, common, shift, pattern, enterable = desc
    return strategies.ShiftedSell(frame, seed, pattern, enterable, common=common, shift=shift)


_WORKER: dict = {}  # per-process inputs, set once by the pool initializer


def _init_worker(args: tuple) -> None:
    _WORKER.update(_load_inputs(*args))


def _replay(job: dict, inputs: dict | None = None):
    """Use to run one (strategy run, ticker) replay; returns (daily, positions, skips, seconds)."""
    t0 = time.monotonic()
    inp = _WORKER if inputs is None else inputs
    t = job["ticker"]
    first = inp["first"][t] if job["start"] is None else max(pd.Timestamp(job["start"]), inp["first"][t])
    days = [d for d in inp["index"][t] if d >= first and d < inp["holdout"]]
    eng = Engine(inp["view"], inp["rates"], _make_strategy(job["strategy"], job["frame"]), job["params"])
    res = eng.run(t, days)
    return res.daily, res.positions, res.skips, time.monotonic() - t0


_POOL: dict = {"key": None, "pool": None}


def shutdown_pool() -> None:
    """Use to stop the cached replay pool (tests; it also stops at interpreter exit)."""
    pool, _POOL["pool"], _POOL["key"] = _POOL["pool"], None, None
    if pool is not None:
        pool.shutdown(wait=True, cancel_futures=True)


atexit.register(shutdown_pool)


def _get_pool(workers: int, init_args: tuple) -> ProcessPoolExecutor:
    """Use for the replay pool: one pool is reused across calls with the same inputs (the sweep calls
    run 25 times), so each worker loads the chains once. Start method `spawn`: the workers load their
    own data, so nothing is inherited, and forking a process that holds pandas/BLAS threads is unsafe
    on macOS (spawn is also its default). The key includes the input files' mtimes."""
    tickers, chains_dir, underlying_dir, rates_path, holdout = init_args
    files = ([Path(chains_dir) / f"{t}.parquet" for t in tickers]
             + [Path(underlying_dir) / f"{t}.parquet" for t in tickers] + [Path(rates_path)])
    key = (workers, tuple(tickers), str(chains_dir), str(underlying_dir), str(rates_path), str(holdout),
           tuple(f.stat().st_mtime_ns for f in files))
    if _POOL["key"] != key:
        shutdown_pool()
        _POOL["pool"] = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                            initializer=_init_worker, initargs=(init_args,))
        _POOL["key"] = key
    return _POOL["pool"]


def run(tickers=config.TICKERS, strategy_names=("always", "filtered"), costs: CostModel | None = None,
        variant="band_z", threshold=1.0, n_random=20, hedge_every=1, capital=config.CAPITAL_PER_TICKER,
        sizing="fixed", shift_step: int | None = None,
        holdout=config.HOLDOUT_START, start=None, chains_dir=config.CHAINS, underlying_dir=config.RAW_UNDERLYING,
        rates_path=config.RAW_RATES, forecasts_path=config.FORECASTS, iv30_path=config.IV30,
        calendar: TradingCalendar | None = None, out_daily=config.DAILY_PNL,
        out_positions=config.POSITIONS, out_skips=config.SKIPPED_DAYS, workers: int | None = None,
        progress_on: bool | None = None, progress_log=None):
    """Use to run phase 3 from the on-disk phase 1-2 outputs; returns (daily, positions, skips).

    `start`: first simulated day (default: the first chain day). The holdout run sets it to
    HOLDOUT_START so no position opened earlier contributes P&L. `sizing` is "fixed" or "inv_iv".
    Positions carry `entry_band_z` (the band_z on the entry date) for the skill test. The baseline
    strategies "random" (independent circular shifts of the filter's entry days per ticker) and
    "random_common" (one shift across tickers) take n_random seeds each. With `shift_step`,
    "random_common" instead runs one baseline per systematic shift (every `shift_step` eligible
    days, see strategies.systematic_shifts) and n_random is ignored for it.

    Each (strategy run, ticker) replay is independent, so they run in a process pool of `workers`
    (default config.BACKTEST_WORKERS; 0 or 1 = serial in-process). Always-sell and filtered replay
    first (the shifted baselines need the filter's entry days and always-sell's enterable days),
    then every baseline. Results are assembled in the serial order, so the output is identical either
    way. With `progress_on` (default config.BACKTEST_PROGRESS) each finished replay logs a line.
    """
    costs = costs or CostModel.bidask()
    calendar = calendar or load_cached_calendar()
    sigtab = signal_table(pd.read_parquet(forecasts_path), pd.read_parquet(iv30_path), calendar)
    sigs = sigtab.assign(signal=sigtab[variant])[["date", "ticker", "signal"]]
    frame = strategies.signal_frame(sigs, threshold)
    workers = config.BACKTEST_WORKERS if workers is None else workers
    init_args = (tuple(tickers), chains_dir, underlying_dir, rates_path, holdout)
    parallel = workers > 1
    inputs = None if parallel else _load_inputs(*init_args)
    filtered_days: dict = {}  # ticker -> days the filter really entered (the shifted baselines' pattern)
    enterable: dict = {}  # ticker -> days an always-sell run really opens a position (baseline's pool)
    params = EngineParams(capital=capital, costs=costs, hedge_every=hedge_every, sizing=sizing)

    # (name, params extra, strategy description; baselines get their patterns once stage 1 is done)
    runs = []
    if "always" in strategy_names:
        runs.append(("always", "", ("always",)))
    if "filtered" in strategy_names:
        runs.append(("filtered", f"{variant}>{threshold}", ("filtered",)))
    for name, common in (("random", False), ("random_common", True)):
        if name not in strategy_names:
            continue
        if common and shift_step:
            shifts = strategies.systematic_shifts(strategies.eligible_union_size(frame), shift_step)
            runs += [(name, f"{variant}>{threshold}|seed=shift{k}", ("shifted", 0, True, k)) for k in shifts]
        else:
            runs += [(name, f"{variant}>{threshold}|seed={s}", ("shifted", s, common, None))
                     for s in range(n_random)]
    # stage 1: the runs whose entry days the baselines read (quiet when not requested)
    base = [r for r in runs if r[0] in ("always", "filtered")]
    shifted = [r for r in runs if r[0] not in ("always", "filtered")]
    quiet = []
    if shifted:
        quiet = [(n, "", (n,)) for n in ("filtered", "always") if not any(r[0] == n for r in base)]
    stage1 = [(r, False) for r in base] + [(r, True) for r in quiet]
    total = (len(stage1) + len(shifted)) * len(tickers)
    counter = progress.Counter(total, progress.enabled(progress_on), progress_log)

    def execute(batch):
        """batch: [(run, quiet)] -> {(index in batch, ticker): (daily, positions, skips)}."""
        jobs = [(i, t, {"strategy": run[2], "ticker": t, "frame": frame, "params": params, "start": start})
                for i, (run, _) in enumerate(batch) for t in tickers]
        out = {}
        if not parallel:
            for i, t, job in jobs:
                d, p, k, secs = _replay(job, inputs)
                counter.tick(batch[i][0][0], batch[i][0][1], t, secs, batch[i][1])
                out[(i, t)] = (d, p, k)
            return out
        pool = _get_pool(workers, init_args)
        futs = {pool.submit(_replay, job): (i, t)
                for i, t, job in sorted(jobs, key=lambda j: j[1] != "SPY")}  # slowest ticker first
        try:
            for f in as_completed(futs):
                i, t = futs[f]
                d, p, k, secs = f.result()
                counter.tick(batch[i][0][0], batch[i][0][1], t, secs, batch[i][1])
                out[(i, t)] = (d, p, k)
        except BrokenProcessPool:
            shutdown_pool()
            raise
        return out

    res1 = execute(stage1)
    for i, ((name, _, _), _) in enumerate(stage1):
        for t in tickers:
            if name == "filtered":
                filtered_days[t] = _entry_days(res1[(i, t)][0])
            else:
                enterable[t] = _entry_days(res1[(i, t)][0])
    batch2 = [((n, x, ("shifted", d[1], d[2], d[3], filtered_days, enterable)), False) for n, x, d in shifted]
    res2 = execute(batch2)
    done = [(r, res1, i) for i, (r, q) in enumerate(stage1) if not q] + \
        [(r, res2, i) for i, (r, _) in enumerate(batch2)]  # serial order: always, filtered, baselines
    daily, positions, skips = [], [], []
    for (name, extra, _), res, i in done:
        pid = params_id(costs, hedge_every, extra, sizing)
        per_ticker = []
        for t in tickers:
            d, p, k = res[(i, t)]
            per_ticker.append(d)
            positions.append(attach_entry_band_z(p, sigtab).assign(strategy=name, params=pid))
            skips.append(k.assign(strategy=name, params=pid))
        d = pd.concat(per_ticker, ignore_index=True)
        d = pd.concat([d, combine(d, [t for t in config.COMBINED_TICKERS if t in tickers], capital)],
                      ignore_index=True)
        daily.append(d.assign(strategy=name, params=pid))
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()
    daily, positions, skips = cat(daily), cat(positions), cat(skips)
    for df, path in ((daily, out_daily), (positions, out_positions), (skips, out_skips)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
    return daily, positions, skips


def main(argv=None) -> None:
    """Use when running phase 3 from the command line."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tickers", nargs="+", default=config.TICKERS)
    ap.add_argument("--strategies", nargs="+", default=["always", "filtered"],
                    choices=["always", "filtered", "random", "random_common"])
    ap.add_argument("--fill", default="bidask", choices=["bidask", "mid", "fraction"])
    ap.add_argument("--fill-fraction", type=float, default=config.FILL_FRACTION)
    ap.add_argument("--commission", type=float, default=config.COMMISSION_PER_CONTRACT)
    ap.add_argument("--option-fee", type=float, default=config.OPTION_FEE_PER_CONTRACT)
    ap.add_argument("--hedge-spread", type=float, default=config.HEDGE_SPREAD_PER_SHARE,
                    help="share spread in dollars; half is paid per share traded")
    ap.add_argument("--hedge-commission", type=float, default=config.HEDGE_COMMISSION_PER_SHARE)
    ap.add_argument("--sizing", default="fixed", choices=["fixed", "inv_iv"])
    ap.add_argument("--zero-costs", action="store_true", help="no commission, fees or hedge cost")
    ap.add_argument("--variant", default="band_z")
    ap.add_argument("--threshold", type=float, default=1.0)
    ap.add_argument("--n-random", type=int, default=20)
    ap.add_argument("--hedge-every", type=int, default=1, help="1 daily, 5 weekly")
    ap.add_argument("--workers", type=int, default=config.BACKTEST_WORKERS,
                    help="replay processes (each holds every ticker's chains, ~1.5 GB); 0 or 1 = serial")
    a = ap.parse_args(argv)
    config.BACKTEST_WORKERS, config.BACKTEST_PROGRESS = a.workers, True
    z = 0.0 if a.zero_costs else 1.0
    costs = CostModel(a.fill, a.fill_fraction, z * a.commission, z * a.hedge_spread,
                      z * a.hedge_commission, z * a.option_fee)
    daily, _, _ = run(a.tickers, a.strategies, costs, a.variant, a.threshold, a.n_random,
                      a.hedge_every, sizing=a.sizing)
    print(daily.groupby(["strategy", "params", "ticker"])[["pnl_total", "pnl_excess"]].sum().to_string())


if __name__ == "__main__":
    main()
