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
from pathlib import Path

import pandas as pd

from vrp import config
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


def run(tickers=config.TICKERS, strategy_names=("always", "filtered"), costs: CostModel | None = None,
        variant="band_z", threshold=1.0, n_random=20, hedge_every=1, capital=config.CAPITAL_PER_TICKER,
        sizing="fixed", shift_step: int | None = None,
        holdout=config.HOLDOUT_START, start=None, chains_dir=config.CHAINS, underlying_dir=config.RAW_UNDERLYING,
        rates_path=config.RAW_RATES, forecasts_path=config.FORECASTS, iv30_path=config.IV30,
        calendar: TradingCalendar | None = None, out_daily=config.DAILY_PNL,
        out_positions=config.POSITIONS, out_skips=config.SKIPPED_DAYS):
    """Use to run phase 3 from the on-disk phase 1-2 outputs; returns (daily, positions, skips).

    `start`: first simulated day (default: the first chain day). The holdout run sets it to
    HOLDOUT_START so no position opened earlier contributes P&L. `sizing` is "fixed" or "inv_iv".
    Positions carry `entry_band_z` (the band_z on the entry date) for the skill test. The baseline
    strategies "random" (independent circular shifts of the filter's entry days per ticker) and
    "random_common" (one shift across tickers) take n_random seeds each. With `shift_step`,
    "random_common" instead runs one baseline per systematic shift (every `shift_step` eligible
    days, see strategies.systematic_shifts) and n_random is ignored for it.
    """
    costs = costs or CostModel.bidask()
    calendar = calendar or load_cached_calendar()
    rates = load_rates(rates_path)
    sigtab = signal_table(pd.read_parquet(forecasts_path), pd.read_parquet(iv30_path), calendar)
    sigs = sigtab.assign(signal=sigtab[variant])[["date", "ticker", "signal"]]
    frame = strategies.signal_frame(sigs, threshold)
    chains, ohlc = {}, {}
    for t in tickers:
        chains[t] = pd.read_parquet(Path(chains_dir) / f"{t}.parquet",
                                    filters=[("date", "<", pd.Timestamp(holdout))])
        ohlc[t] = read_cached(Path(underlying_dir) / f"{t}.parquet")  # as-traded dividends
    view = DatedView(chains, ohlc, holdout=holdout)
    filtered_days: dict = {}  # ticker -> days the filter really entered (the shifted baselines' pattern)
    enterable: dict = {}  # ticker -> days an always-sell run really opens a position (baseline's pool)

    def new_params() -> EngineParams:
        return EngineParams(capital=capital, costs=costs, hedge_every=hedge_every, sizing=sizing)

    def ensure_random_inputs() -> tuple[dict, dict]:
        """Run quiet passes for whichever of the filter's entry days and the enterable days
        this run has not produced yet."""
        if not filtered_days:
            eng = Engine(view, rates, strategies.Filtered(frame), new_params())
            for t in tickers:
                filtered_days[t] = _entry_days(eng.run(t, _run_days(t)).daily)
        if not enterable:
            eng = Engine(view, rates, strategies.AlwaysSell(frame), new_params())
            for t in tickers:
                enterable[t] = _entry_days(eng.run(t, _run_days(t)).daily)
        return filtered_days, enterable

    def _entry_days(daily) -> set:
        return set(daily.loc[daily["n_entries"] > 0, "date"])

    def _run_days(t):
        first = chains[t]["date"].min() if start is None else max(pd.Timestamp(start), chains[t]["date"].min())
        return [d for d in ohlc[t].index if d >= first and d < pd.Timestamp(holdout)]

    runs = []
    if "always" in strategy_names:
        runs.append(("always", "", lambda: strategies.AlwaysSell(frame)))
    if "filtered" in strategy_names:
        runs.append(("filtered", f"{variant}>{threshold}", lambda: strategies.Filtered(frame)))
    for name, common in (("random", False), ("random_common", True)):
        if name not in strategy_names:
            continue
        if common and shift_step:
            shifts = strategies.systematic_shifts(strategies.eligible_union_size(frame), shift_step)
            runs += [(name, f"{variant}>{threshold}|seed=shift{k}",
                      lambda k=k: strategies.ShiftedSell(frame, 0, *ensure_random_inputs(), common=True,
                                                         shift=k))
                     for k in shifts]
        else:
            runs += [(name, f"{variant}>{threshold}|seed={s}",
                      lambda s=s, c=common: strategies.ShiftedSell(frame, s, *ensure_random_inputs(), common=c))
                     for s in range(n_random)]
    daily, positions, skips = [], [], []
    for name, extra, make in runs:
        strat = make()
        pid = params_id(costs, hedge_every, extra, sizing)
        eng = Engine(view, rates, strat, new_params())
        per_ticker = []
        for t in tickers:
            res = eng.run(t, _run_days(t))
            if name == "filtered":
                filtered_days[t] = _entry_days(res.daily)
            if name == "always":
                enterable[t] = _entry_days(res.daily)
            per_ticker.append(res.daily)
            positions.append(attach_entry_band_z(res.positions, sigtab).assign(strategy=name, params=pid))
            skips.append(res.skips.assign(strategy=name, params=pid))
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
    a = ap.parse_args(argv)
    z = 0.0 if a.zero_costs else 1.0
    costs = CostModel(a.fill, a.fill_fraction, z * a.commission, z * a.hedge_spread,
                      z * a.hedge_commission, z * a.option_fee)
    daily, _, _ = run(a.tickers, a.strategies, costs, a.variant, a.threshold, a.n_random,
                      a.hedge_every, sizing=a.sizing)
    print(daily.groupby(["strategy", "params", "ticker"])[["pnl_total", "pnl_excess"]].sum().to_string())


if __name__ == "__main__":
    main()
