import numpy as np
import pandas as pd
import pytest

from tests.synthetic import chains_for_path, flat_ohlc
from vrp.backtest import build, strategies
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


def test_shifted_baselines_replay_the_filters_entries_and_are_never_skipped(tmp_path):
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
                                   strategy_names=("filtered", "random", "random_common"),
                                   costs=CostModel.free_mid(), n_random=3)
    f = positions[positions["strategy"] == "filtered"].groupby("ticker").size()
    signals = (daily[daily["strategy"] == "filtered"].groupby("ticker")["n_entries"].sum())
    assert (f == signals.loc[f.index]).all()
    skipped = skips[(skips["strategy"] == "filtered") & (skips["reason"] == "leg_flagged")]
    assert len(skipped) > 0
    assert set(daily["strategy"]) == {"filtered", "random", "random_common"}
    for name in ("random", "random_common"):
        r = daily[(daily["strategy"] == name) & (daily["ticker"] != "COMBINED")]
        per = r.groupby(["params", "ticker"])["n_entries"].sum()
        assert (per <= f.reindex(per.index.get_level_values("ticker")).to_numpy()).all()  # never above
        assert per.sum() > 0
        assert not (skips["strategy"] == name).any()  # draws sit on days always-sell really entered


def test_shifted_baselines_never_skip_across_a_corporate_action_block(tmp_path):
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
        assert (g.set_index("ticker")["n_entries"] <= f).all()
    assert not ((skips["strategy"] == "random")).any()  # no shifted draw is ever skipped


def test_shifted_baseline_alone_matches_the_run_with_the_filter(tmp_path):
    ohlc = _write(tmp_path)
    end = ohlc.index[-1] + pd.Timedelta(days=1)
    both = _run(tmp_path, end, strategy_names=("filtered", "random"),
                costs=CostModel.free_mid(), n_random=1)[0]
    only = _run(tmp_path, end, strategy_names=("random",),
                costs=CostModel.free_mid(), n_random=1)[0]
    pick = lambda d: d[(d["strategy"] == "random") & (d["ticker"] != "COMBINED")].groupby("ticker")[
        "n_entries"].sum()
    assert pick(both).equals(pick(only))


def test_positions_carry_entry_band_z_and_mid_premium(tmp_path):
    ohlc = _write(tmp_path)
    end = ohlc.index[-1] + pd.Timedelta(days=1)
    _, positions, _ = _run(tmp_path, end, strategy_names=("always",), costs=CostModel.free_mid())
    assert positions["entry_band_z"].notna().all() and len(positions) > 0
    prem = (positions["entry_mid_call"] + positions["entry_mid_put"]) * positions["contracts"] * 100
    assert np.allclose(positions["entry_premium_mid"], prem)


def test_entry_band_z_equals_the_signal_tables_band_z_on_the_entry_date(tmp_path):
    ohlc = _write(tmp_path)
    end = ohlc.index[-1] + pd.Timedelta(days=1)
    _, positions, _ = _run(tmp_path, end, strategy_names=("always",), costs=CostModel.free_mid())
    sig = build.signal_table(pd.read_parquet(tmp_path / "forecasts.parquet"),
                             pd.read_parquet(tmp_path / "iv30.parquet"), TradingCalendar(set(), {}))
    key = sig.assign(date=pd.DatetimeIndex(sig["date"]).normalize()).set_index(["ticker", "date"])["band_z"]
    got = positions.set_index(["ticker", pd.DatetimeIndex(positions["entry_date"]).normalize()])["entry_band_z"]
    assert len(positions) > 0 and np.allclose(got.to_numpy(), key.reindex(got.index).to_numpy())
    # and by hand: band_z = (iv - forecast) / band with iv 0.20 (odd days) or 0.17
    iv = {d: (0.20 if i % 2 else 0.17) for i, d in enumerate(ohlc.index)}
    expected = positions["entry_date"].map(lambda d: (iv[pd.Timestamp(d)] - 0.15) / 0.03)
    assert np.allclose(positions["entry_band_z"], expected)


def test_systematic_common_shifts_run_one_baseline_per_monthly_shift(tmp_path):
    ohlc = _write(tmp_path)
    end = ohlc.index[-1] + pd.Timedelta(days=1)
    daily, _, skips = _run(tmp_path, end, strategy_names=("filtered", "random_common"),
                           costs=CostModel.free_mid(), n_random=99, shift_step=5)
    r = daily[(daily["strategy"] == "random_common") & (daily["ticker"] == "COMBINED")]
    labels = sorted(r["params"].unique())
    sig = build.signal_table(pd.read_parquet(tmp_path / "forecasts.parquet"),
                             pd.read_parquet(tmp_path / "iv30.parquet"), TradingCalendar(set(), {}))
    n_days = strategies.eligible_union_size(strategies.signal_frame(sig.assign(signal=sig["band_z"]), 1.0))
    want = strategies.systematic_shifts(n_days, 5)
    assert len(labels) == len(want) and want  # one draw per shift; n_random is ignored
    assert all("seed=shift" in p for p in labels)
    assert not (skips["strategy"] == "random_common").any()


def _assert_same(a, b):
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x, y, check_exact=True)


def test_parallel_replays_equal_serial_including_shifted_baselines(tmp_path):
    ohlc = _write(tmp_path)
    end = ohlc.index[-1] + pd.Timedelta(days=1)
    kw = dict(strategy_names=("always", "filtered", "random", "random_common"), costs=CostModel.free_mid(),
              n_random=2, shift_step=40)
    try:
        serial = _run(tmp_path, end, workers=0, **kw)
        parallel = _run(tmp_path, end, workers=2, **kw)
        again = _run(tmp_path, end, workers=2, **kw)  # a reused pool gives the same frames
    finally:
        build.shutdown_pool()
    assert (serial[0]["params"].str.contains("seed=shift")).any() and not serial[1].empty
    _assert_same(serial, parallel)
    _assert_same(serial, again)


def test_parallel_runs_baselines_without_their_input_strategies_in_the_output(tmp_path):
    ohlc = _write(tmp_path)
    end = ohlc.index[-1] + pd.Timedelta(days=1)
    kw = dict(strategy_names=("random_common",), costs=CostModel.free_mid(), n_random=2)
    try:
        serial = _run(tmp_path, end, workers=0, **kw)
        parallel = _run(tmp_path, end, workers=2, **kw)
    finally:
        build.shutdown_pool()
    assert set(serial[0]["strategy"]) == {"random_common"}
    _assert_same(serial, parallel)


@pytest.mark.parametrize("workers", [0, 2])
def test_progress_lines_carry_done_and_total_counts(tmp_path, workers):
    ohlc = _write(tmp_path)
    log = tmp_path / "progress.log"
    try:
        _run(tmp_path, ohlc.index[100], strategy_names=("always", "filtered"), costs=CostModel.free_mid(),
             workers=workers, progress_on=True, progress_log=log)
    finally:
        build.shutdown_pool()
    lines = log.read_text().splitlines()
    assert len(lines) == 6  # two strategies x three tickers
    assert sorted(int(l.split("[")[1].split("/")[0]) for l in lines) == [1, 2, 3, 4, 5, 6]
    assert all("/6]" in l and "elapsed" in l and "eta" in l for l in lines)
    assert any(" always " in l and " XLE " in l for l in lines)


def test_progress_is_silent_by_default(tmp_path, capsys):
    ohlc = _write(tmp_path)
    _run(tmp_path, ohlc.index[100], strategy_names=("always",), costs=CostModel.free_mid())
    assert capsys.readouterr().err == ""
