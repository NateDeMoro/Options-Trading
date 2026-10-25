"""Phase 1 entry point: fetch, normalize, quality-check and write chains and reports.

Run: uv run python -m vrp.data.build [--tickers XLE SPY] [--start 2016-01-01] [--end 2024-12-31]
Open when changing the on-disk outputs (data/processed/chains/<ticker>.parquet,
quality_report.csv, coverage_missing.csv) or the CLI.
"""
import argparse
import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from vrp import config
from vrp.data import fetch_options, quality, schema
from vrp.data.calendar import TradingCalendar


@dataclass
class BuildResult:
    summary: pd.DataFrame
    missing: pd.DataFrame
    ticker: str = ""


def build_ticker(ticker: str, start: dt.date, end: dt.date, cal: TradingCalendar, rates,
                 raw_dir: Path = config.RAW_OPTIONS, chains_dir: Path = config.CHAINS,
                 include_holdout: bool = False) -> BuildResult:
    """Use when turning cached raw days for one ticker into the flagged canonical chain parquet.

    Reads only the on-disk cache (offline). Writes <chains_dir>/<ticker>.parquet and returns the
    quality summary and the list of trading days with no quotes. The summary and coverage list
    exclude dates >= HOLDOUT_START unless include_holdout (the chain parquet keeps every day).
    """
    frames = []
    for day, raw in fetch_options.load_cached(raw_dir, ticker, start, end, cal):
        if raw.empty:
            continue
        frames.append(schema.normalize_thetadata(raw, ticker, day))
    chain = (pd.concat(frames, ignore_index=True) if frames
             else pd.DataFrame(columns=schema.CANONICAL_COLUMNS + schema.EXTRA_COLUMNS))
    flagged = quality.flag_quotes(chain, rates)
    chains_dir = Path(chains_dir)
    chains_dir.mkdir(parents=True, exist_ok=True)
    flagged.to_parquet(chains_dir / f"{ticker}.parquet")
    days = cal.trading_days(start, end)
    report = flagged
    if not include_holdout:
        days = [d for d in days if d < config.HOLDOUT_START]
        report = flagged[pd.to_datetime(flagged["date"]) < pd.Timestamp(config.HOLDOUT_START)]
    missing = quality.coverage_check(chain, days, ticker)
    return BuildResult(quality.summarize(report), missing, ticker)


def write_reports(result: BuildResult, quality_path: Path = config.QUALITY_REPORT,
                  coverage_path: Path = config.COVERAGE_REPORT) -> None:
    """Use when writing reports; replaces this run's tickers' rows and keeps other tickers'."""
    for df, path in ((result.summary, quality_path), (result.missing, coverage_path)):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            old = pd.read_csv(path)
            drop = set(df["ticker"]) | ({result.ticker} if result.ticker else set())
            df = pd.concat([old[~old["ticker"].isin(drop)], df], ignore_index=True)
        df.to_csv(path, index=False)


def main(argv=None) -> None:
    """Use when running phase 1 from the command line (see module docstring for flags)."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tickers", nargs="+", default=config.TICKERS)
    ap.add_argument("--start", type=dt.date.fromisoformat, default=config.OPTION_START)
    ap.add_argument("--end", type=dt.date.fromisoformat,
                    default=dt.date.today() - dt.timedelta(days=1))
    ap.add_argument("--include-holdout", action="store_true",
                    help="include dates >= HOLDOUT_START in quality_report/coverage_missing")
    ap.add_argument("--workers", type=int, default=config.FETCH_WORKERS)
    args = ap.parse_args(argv)

    from thetadata import ThetaClient
    from vrp.data import fetch_rates, fetch_underlying

    client = fetch_options.with_deadline(ThetaClient(dataframe_type="pandas"))
    cal = TradingCalendar.load(client, args.start.year - 1, args.end.year)
    rates = fetch_rates.fetch_rates()["rate"]
    for ticker in args.tickers:
        fetch_underlying.fetch_underlying(ticker)
        results = fetch_options.fetch_range(client, ticker, args.start, args.end, cal,
                                            workers=args.workers)
        failed = [r for r in results if r.status == "failed"]
        print(f"{ticker}: {len(results)} days, {len(failed)} failed "
              f"(see {fetch_options.failures_path(config.RAW_OPTIONS, ticker)})")
        write_reports(build_ticker(ticker, args.start, args.end, cal, rates,
                                    include_holdout=args.include_holdout))


if __name__ == "__main__":
    main()
