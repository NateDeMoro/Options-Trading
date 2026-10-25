"""Phase 3 entry point: run the backtest and write daily P&L, positions and skipped days.

Run: uv run python -m vrp.backtest.build [--tickers SPY] [--strategies always filtered random]
     [--fill mid --zero-costs] [--variant band_z --threshold 1] [--n-random 20]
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
from vrp.signal import compute_signals
from vrp.vol.build import load_rates

SUM_COLS = ["pnl_total", "pnl_option", "pnl_hedge", "pnl_cost", "pnl_interest", "pnl_excess", "cash",
            "equity", "margin", "n_open", "n_entries", "hedge_notional", "option_notional",
            "n_model_marks"]


def load_cached_calendar(cache_dir=config.RAW_CALENDAR) -> TradingCalendar:
    """Use for the holiday-aware calendar from the phase 1 cache; raises if nothing is cached."""
    files = sorted(Path(cache_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no cached calendar in {cache_dir}; run phase 1 (vrp.data.build)")
    return TradingCalendar.from_frames([pd.read_parquet(f) for f in files])


def signal_inputs(forecasts: pd.DataFrame, iv30: pd.DataFrame, calendar: TradingCalendar,
                  variant: str) -> pd.DataFrame:
    """Use to merge phase 2 outputs and compute the chosen signal variant as column `signal`."""
    m = forecasts.merge(iv30[["date", "ticker", "iv30"]], on=["date", "ticker"], how="inner")
    df = m.rename(columns={"iv30": "iv", "har_forecast": "forecast", "error_band": "band"})
    sig = compute_signals(df[["date", "ticker", "iv", "forecast", "band"]], calendar=calendar)
    return sig.assign(signal=sig[variant])[["date", "ticker", "signal"]]


def params_id(costs: CostModel, hedge_every: int, extra: str = "") -> str:
    """Use as the parameter-set label stored beside every output row."""
    s = (f"fill={costs.fill_mode}|frac={costs.fill_fraction}|comm={costs.commission_per_contract}"
         f"|hbps={costs.hedge_bps}|hedge_every={hedge_every}")
    return f"{s}|{extra}" if extra else s


def combine(daily: pd.DataFrame, tickers, capital: float) -> pd.DataFrame:
    """Use to sum per-ticker daily rows into the equal-capital portfolio (all tickers required)."""
    d = daily[daily["ticker"].isin(tickers)]
    if d["ticker"].nunique() < len(tickers):
        return d.iloc[0:0]
    g = d.groupby("date")[SUM_COLS].sum().reset_index()
    cap = capital * len(tickers)
    g["ret_total"], g["ret_excess"] = g["pnl_total"] / cap, g["pnl_excess"] / cap
    g["ticker"] = "COMBINED"
    return g


def run(tickers=config.TICKERS, strategy_names=("always", "filtered"), costs: CostModel | None = None,
        variant="band_z", threshold=1.0, n_random=20, hedge_every=1, capital=config.CAPITAL_PER_TICKER,
        holdout=config.HOLDOUT_START, chains_dir=config.CHAINS, underlying_dir=config.RAW_UNDERLYING,
        rates_path=config.RAW_RATES, forecasts_path=config.FORECASTS, iv30_path=config.IV30,
        calendar: TradingCalendar | None = None, out_daily=config.DAILY_PNL,
        out_positions=config.POSITIONS, out_skips=config.SKIPPED_DAYS):
    """Use to run phase 3 from the on-disk phase 1-2 outputs; returns (daily, positions, skips)."""
    costs = costs or CostModel.bidask()
    calendar = calendar or load_cached_calendar()
    rates = load_rates(rates_path)
    sigs = signal_inputs(pd.read_parquet(forecasts_path), pd.read_parquet(iv30_path), calendar, variant)
    frame = strategies.signal_frame(sigs, threshold)
    chains, ohlc = {}, {}
    for t in tickers:
        chains[t] = pd.read_parquet(Path(chains_dir) / f"{t}.parquet",
                                    filters=[("date", "<", pd.Timestamp(holdout))])
        o = pd.read_parquet(Path(underlying_dir) / f"{t}.parquet")
        o.index = pd.to_datetime(o.index)
        ohlc[t] = o
    view = DatedView(chains, ohlc, holdout=holdout)
    runs = []
    if "always" in strategy_names:
        runs.append(("always", "", strategies.AlwaysSell(frame)))
    if "filtered" in strategy_names:
        runs.append(("filtered", f"{variant}>{threshold}", strategies.Filtered(frame)))
    if "random" in strategy_names:
        runs += [("random", f"{variant}>{threshold}|seed={s}", strategies.RandomSell(frame, s))
                 for s in range(n_random)]
    daily, positions, skips = [], [], []
    for name, extra, strat in runs:
        pid = params_id(costs, hedge_every, extra)
        eng = Engine(view, rates, strat, EngineParams(capital=capital, costs=costs,
                                                      hedge_every=hedge_every))
        per_ticker = []
        for t in tickers:
            days = [d for d in ohlc[t].index if d >= chains[t]["date"].min() and d < pd.Timestamp(holdout)]
            res = eng.run(t, days)
            per_ticker.append(res.daily)
            positions.append(res.positions.assign(strategy=name, params=pid))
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
                    choices=["always", "filtered", "random"])
    ap.add_argument("--fill", default="bidask", choices=["bidask", "mid", "fraction"])
    ap.add_argument("--fill-fraction", type=float, default=config.FILL_FRACTION)
    ap.add_argument("--commission", type=float, default=config.COMMISSION_PER_CONTRACT)
    ap.add_argument("--hedge-bps", type=float, default=config.HEDGE_COST_BPS)
    ap.add_argument("--zero-costs", action="store_true", help="no commission and no hedge cost")
    ap.add_argument("--variant", default="band_z")
    ap.add_argument("--threshold", type=float, default=1.0)
    ap.add_argument("--n-random", type=int, default=20)
    ap.add_argument("--hedge-every", type=int, default=1, help="1 daily, 5 weekly")
    a = ap.parse_args(argv)
    costs = CostModel(a.fill, a.fill_fraction, 0.0 if a.zero_costs else a.commission,
                      0.0 if a.zero_costs else a.hedge_bps)
    daily, _, _ = run(a.tickers, a.strategies, costs, a.variant, a.threshold, a.n_random, a.hedge_every)
    print(daily.groupby(["strategy", "params", "ticker"])[["pnl_total", "pnl_excess"]].sum().to_string())


if __name__ == "__main__":
    main()
