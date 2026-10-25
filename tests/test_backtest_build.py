import numpy as np
import pandas as pd
import pytest

from tests.synthetic import chains_for_path, flat_ohlc
from vrp.backtest import build
from vrp.backtest.costs import CostModel
from vrp.data.calendar import TradingCalendar


def _write(tmp_path, tickers=("XLE", "XLF", "XLK"), n=120):
    ohlc = flat_ohlc(n, start="2019-01-02")
    (tmp_path / "chains").mkdir()
    (tmp_path / "und").mkdir()
    for t in tickers:
        chains_for_path(ohlc, 0.2, ticker=t).to_parquet(tmp_path / "chains" / f"{t}.parquet")
        ohlc.to_parquet(tmp_path / "und" / f"{t}.parquet")
    pd.DataFrame({"rate": 0.0}, index=ohlc.index).to_parquet(tmp_path / "rates.parquet")
    rows = [{"date": d, "ticker": t, "har_forecast": 0.15, "error_band": 0.03,
             "realized_fwd": 0.15, "rv_trailing": 0.15} for t in tickers for d in ohlc.index]
    pd.DataFrame(rows).to_parquet(tmp_path / "forecasts.parquet")
    iv = [{"date": d, "ticker": t, "iv30": 0.20 if i % 2 else 0.17, "spot": 100.0, "n_expiries": 4}
          for t in tickers for i, d in enumerate(ohlc.index)]
    pd.DataFrame(iv).to_parquet(tmp_path / "iv30.parquet")
    return ohlc


def _run(tmp_path, holdout, **kw):
    return build.run(
        tickers=["XLE", "XLF", "XLK"], holdout=holdout, chains_dir=tmp_path / "chains",
        underlying_dir=tmp_path / "und", rates_path=tmp_path / "rates.parquet",
        forecasts_path=tmp_path / "forecasts.parquet", iv30_path=tmp_path / "iv30.parquet",
        calendar=TradingCalendar(set(), {}), out_daily=tmp_path / "out" / "daily.parquet",
        out_positions=tmp_path / "out" / "pos.parquet", out_skips=tmp_path / "out" / "skips.parquet",
        **kw)


def test_run_writes_outputs_before_holdout_with_combined(tmp_path):
    ohlc = _write(tmp_path)
    holdout = ohlc.index[90]
    daily, positions, skips = _run(tmp_path, holdout, strategy_names=("always", "filtered", "random"),
                                   costs=CostModel.bidask(), n_random=2)
    assert daily["date"].max() < holdout and positions["entry_date"].max() < holdout
    assert set(daily["ticker"]) == {"XLE", "XLF", "XLK", "COMBINED"}
    assert set(daily["strategy"]) == {"always", "filtered", "random"}
    assert daily["params"].nunique() == 4  # always, filtered, two random seeds
    for f in ("daily.parquet", "pos.parquet", "skips.parquet"):
        assert (tmp_path / "out" / f).exists()
    one = daily[(daily["strategy"] == "always")]
    comb = one[one["ticker"] == "COMBINED"].set_index("date")["pnl_total"]
    parts = one[one["ticker"] != "COMBINED"].groupby("date")["pnl_total"].sum()
    assert np.allclose(comb, parts.loc[comb.index])
    assert {"pnl_excess", "ret_total", "ret_excess"} <= set(daily.columns)


def test_filtered_enters_only_on_high_signal_days(tmp_path):
    ohlc = _write(tmp_path)
    daily, positions, _ = _run(tmp_path, ohlc.index[100], strategy_names=("filtered",),
                               costs=CostModel.free_mid(), threshold=1.0)
    # band_z = (iv - 0.15) / 0.03 : 0.20 -> 1.67 (sell), 0.17 -> 0.67 (no sell)
    iv_hi = set(ohlc.index[1::2])
    assert set(positions["entry_date"]) <= iv_hi and len(positions) > 0


def test_missing_calendar_cache_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        build.load_cached_calendar(tmp_path)


def test_random_enters_as_often_as_the_filter_really_did(tmp_path):
    ohlc = _write(tmp_path)
    # a flagged quote on some signal days makes the filter skip them: realized entries < signals
    for t in ("XLE", "XLF", "XLK"):
        p = tmp_path / "chains" / f"{t}.parquet"
        ch = pd.read_parquet(p)
        bad = set(ohlc.index[1::4])
        ch.loc[ch["date"].isin(bad) & (ch["strike"] == 100.0), "flag_any"] = True
        ch.to_parquet(p)
    end = ohlc.index[-1] + pd.Timedelta(days=1)  # the signal frame must not outrun the run
    daily, positions, skips = _run(tmp_path, end,
                                   strategy_names=("filtered", "random"),
                                   costs=CostModel.free_mid(), n_random=1)
    f = positions[positions["strategy"] == "filtered"].groupby("ticker").size()
    signals = (daily[daily["strategy"] == "filtered"].groupby("ticker")["n_entries"].sum())
    assert (f == signals.loc[f.index]).all()
    skipped = skips[(skips["strategy"] == "filtered") & (skips["reason"] == "leg_flagged")]
    assert len(skipped) > 0
    r = daily[daily["strategy"] == "random"].groupby("ticker")["n_entries"].sum()
    random_eligible_skips = skips[(skips["strategy"] == "random") & (skips["reason"] == "leg_flagged")]
    # random drew exactly the filter's realized count (some of its own draws may skip on top)
    drawn = r.loc[f.index] + random_eligible_skips.groupby("ticker").size().reindex(f.index).fillna(0)
    assert (drawn == f).all()


def test_random_realized_entries_equal_the_filters_across_a_corporate_action_block(tmp_path):
    ohlc = _write(tmp_path)
    for t in ("XLE", "XLF", "XLK"):
        p = tmp_path / "und" / f"{t}.parquet"
        o = pd.read_parquet(p)
        o.loc[ohlc.index[70], "splits"] = 1.231  # the entry block covers the weeks before this
        o.to_parquet(p)
    end = ohlc.index[-1] + pd.Timedelta(days=1)
    daily, _, skips = _run(tmp_path, end, strategy_names=("filtered", "random"),
                           costs=CostModel.free_mid(), n_random=6)
    assert (skips["reason"] == "corporate_action").any()
    got = daily[daily["ticker"] != "COMBINED"].groupby(["strategy", "params", "ticker"])[
        "n_entries"].sum().reset_index()
    f = got[got["strategy"] == "filtered"].set_index("ticker")["n_entries"]
    assert (f > 0).all()
    for _, g in got[got["strategy"] == "random"].groupby("params"):
        assert g.set_index("ticker")["n_entries"].equals(f)
    assert not ((skips["strategy"] == "random")).any()  # no random draw is ever skipped


def test_random_alone_still_matches_the_filters_realized_entries(tmp_path):
    ohlc = _write(tmp_path)
    end = ohlc.index[-1] + pd.Timedelta(days=1)
    both = _run(tmp_path, end, strategy_names=("filtered", "random"),
                costs=CostModel.free_mid(), n_random=1)[0]
    only = _run(tmp_path, end, strategy_names=("random",),
                costs=CostModel.free_mid(), n_random=1)[0]
    pick = lambda d: d[(d["strategy"] == "random") & (d["ticker"] != "COMBINED")].groupby("ticker")[
        "n_entries"].sum()
    assert pick(both).equals(pick(only))


def test_combined_divides_by_capital_of_tickers_present_each_date():
    d = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-02", "2020-01-03", "2020-01-03",
                                              "2020-01-03"]),
                      "ticker": ["XLE", "XLF", "XLE", "XLF", "XLK"]})
    for c in build.SUM_COLS:
        d[c] = 0.0
    d["pnl_total"] = d["pnl_excess"] = [1000.0, 1000.0, 1000.0, 1000.0, 1000.0]
    out = build.combine(d, ["XLE", "XLF", "XLK"], 1_000_000.0).set_index("date")
    assert out.loc["2020-01-02", "ret_excess"] == pytest.approx(2000 / 2_000_000)  # two tickers
    assert out.loc["2020-01-03", "ret_excess"] == pytest.approx(3000 / 3_000_000)
    assert build.combine(d, ["XLE", "SPY"], 1_000_000.0).empty


def test_combined_rows_carry_per_date_capital_that_metrics_use():
    from vrp.analysis import metrics
    d = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-02", "2020-01-03", "2020-01-03",
                                              "2020-01-03"]),
                      "ticker": ["XLE", "XLF", "XLE", "XLF", "XLK"]})
    for c in build.SUM_COLS:
        d[c] = 0.0
    d["pnl_total"] = d["pnl_excess"] = 1000.0
    d["margin"] = 500_000.0
    d["hedge_notional"] = 100_000.0
    out = build.combine(d, ["XLE", "XLF", "XLK"], 1_000_000.0)
    assert out["capital"].tolist() == [2_000_000.0, 3_000_000.0]
    s = metrics.summarize(out, metrics.capital_for("COMBINED"))
    assert s["peak_margin_share"] == pytest.approx(0.5)  # 1m / 2m on the two-ticker day, not 1m / 3m
    assert s["turnover_annual"] == pytest.approx((200_000 / 2e6 + 300_000 / 3e6) / (2 / 252))


def test_start_simulates_only_from_that_day_so_earlier_positions_never_count(tmp_path):
    ohlc = _write(tmp_path)
    end = ohlc.index[-1] + pd.Timedelta(days=1)
    start = ohlc.index[80]
    full, pos_full, _ = _run(tmp_path, end, strategy_names=("always",), costs=CostModel.free_mid())
    daily, positions, _ = _run(tmp_path, end, strategy_names=("always",), costs=CostModel.free_mid(),
                               start=start)
    assert daily["date"].min() == start and positions["entry_date"].min() >= start
    assert (pos_full["entry_date"] < start).any()  # the full run does hold earlier positions
    # P&L of positions opened before the start is absent: only later entries contribute
    assert daily["pnl_total"].abs().sum() != pytest.approx(full[full["date"] >= start]["pnl_total"].abs().sum())
