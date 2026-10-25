import datetime as dt

import pandas as pd
import pytest

from tests.fixtures.frames import parity_chain
from vrp.data import build, calendar, fetch_options, schema

CAL = calendar.TradingCalendar(set(), {})
DAYS = [dt.date(2020, 1, 2), dt.date(2020, 1, 3), dt.date(2020, 1, 6)]


def _write_raw_day(raw_dir, day, break_strike=None):
    """Write a cached raw day (as fetch_options would) from the parity fixture."""
    c = parity_chain(date=day.isoformat(), offsets={break_strike: 0.6} if break_strike else None)
    raw = pd.DataFrame({
        "symbol": "XLE", "expiration": c["expiration"].dt.strftime("%Y-%m-%d"),
        "strike": c["strike"], "right": c["right"].map({"C": "CALL", "P": "PUT"}),
        "timestamp": pd.Timestamp(f"{day} 15:44:30-05:00"), "bid_size": 10, "ask_size": 10,
        "bid": c["bid"], "ask": c["ask"], "prev_day_volume": 100.0,
    })
    p = fetch_options.cache_path(raw_dir, "XLE", day)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(p)


def test_fixture_raw_days_to_canonical_parquet_with_flags(tmp_path):
    raw_dir, chains = tmp_path / "raw", tmp_path / "chains"
    _write_raw_day(raw_dir, DAYS[0])
    _write_raw_day(raw_dir, DAYS[1], break_strike=52.0)
    # DAYS[2] intentionally missing
    result = build.build_ticker("XLE", DAYS[0], DAYS[2], CAL, rates=0.0, raw_dir=raw_dir,
                                chains_dir=chains)
    out = pd.read_parquet(chains / "XLE.parquet")
    assert list(out.columns[:13]) == schema.CANONICAL_COLUMNS
    for col in ("flag_parity", "flag_any"):
        assert col in out.columns
    assert len(out) == 20
    day2 = out[out.date == pd.Timestamp(DAYS[1])]
    assert day2[day2.strike == 52.0]["flag_parity"].all()
    assert not out[out.date == pd.Timestamp(DAYS[0])]["flag_parity"].any()
    assert result.missing["date"].tolist() == [pd.Timestamp(DAYS[2])]
    assert set(result.summary.columns) >= {"ticker", "year", "share_flag_any"}


def test_reports_merge_across_ticker_runs(tmp_path):
    q, m = tmp_path / "q.csv", tmp_path / "m.csv"
    a = build.BuildResult(pd.DataFrame({"ticker": ["XLE"], "year": [2020]}),
                          pd.DataFrame({"ticker": ["XLE"], "date": [pd.Timestamp("2020-01-03")]}))
    b = build.BuildResult(pd.DataFrame({"ticker": ["SPY"], "year": [2020]}),
                          pd.DataFrame({"ticker": ["SPY"], "date": [pd.Timestamp("2020-01-03")]}))
    build.write_reports(a, q, m)
    build.write_reports(b, q, m)
    assert set(pd.read_csv(q)["ticker"]) == {"XLE", "SPY"}
    build.write_reports(a, q, m)
    assert len(pd.read_csv(q)) == 2


@pytest.mark.live
def test_live_one_xle_day_through_normalize(tmp_path):
    from thetadata import ThetaClient
    client = ThetaClient(dataframe_type="pandas")
    cal = calendar.TradingCalendar.load(client, 2024, 2024, tmp_path / "cal")
    day = dt.date(2024, 3, 22)
    res = fetch_options.fetch_day(client, "XLE", day, cal, tmp_path / "raw")
    assert res.status == "fetched"
    raw = pd.read_parquet(fetch_options.cache_path(tmp_path / "raw", "XLE", day))
    out = schema.normalize_thetadata(raw, "XLE", day)
    assert not out.empty and out["dte"].max() <= 60
    assert (out["quote_time"].dt.hour == 15).mean() > 0.9 or out["quote_time"].dt.hour.max() <= 15


def test_rerun_with_no_missing_days_clears_old_coverage_rows(tmp_path):
    q, m = tmp_path / "q.csv", tmp_path / "m.csv"
    a = build.BuildResult(pd.DataFrame({"ticker": ["XLE"], "year": [2020]}),
                          pd.DataFrame({"ticker": ["XLE"], "date": [pd.Timestamp("2020-01-03")]}), "XLE")
    build.write_reports(a, q, m)
    fixed = build.BuildResult(a.summary, pd.DataFrame({"ticker": [], "date": []}), "XLE")
    build.write_reports(fixed, q, m)
    assert pd.read_csv(m).empty
