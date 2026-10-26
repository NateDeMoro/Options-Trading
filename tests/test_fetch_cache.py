import datetime as dt
from unittest.mock import MagicMock

import pandas as pd
import pytest

from tests.fixtures.frames import raw_eod, raw_quote_row, raw_quotes, underlying_series
from vrp.data import calendar, fetch_options, fetch_underlying

DAY = dt.date(2020, 1, 3)  # Friday; prior trading day is Thursday 2020-01-02
CAL = calendar.TradingCalendar(set(), {})


def _quotes():
    rows = []
    for k in (30.0, 49.0, 50.0, 51.0, 80.0):  # forward ~50, window +/-15% = 42.5 .. 57.5
        for right, bid, ask in (("CALL", 50 - k + 1.0, 50 - k + 1.1), ("PUT", 1.0, 1.1)):
            rows.append(raw_quote_row(strike=k, right=right, bid=max(bid, 0.0), ask=max(ask, 0.1),
                                      timestamp="2020-01-03 15:44:30-05:00"))
    rows.append(raw_quote_row(expiration="2021-06-18", strike=50.0))  # beyond max dte
    return raw_quotes(rows)


def _client(quotes=None, eod=None):
    c = MagicMock()
    c.option_at_time_quote.return_value = _quotes() if quotes is None else quotes
    c.option_history_eod.return_value = (
        raw_eod([("2020-01-17", 50.0, "CALL", 40)]) if eod is None else eod)
    return c


def _fetch(client, tmp_path, **kw):
    return fetch_options.fetch_day(client, "XLE", DAY, CAL, tmp_path, retries=3, backoff=0,
                                   sleep=lambda s: None, **kw)


def test_missing_day_is_fetched_once_and_written(tmp_path):
    c = _client()
    res = _fetch(c, tmp_path)
    assert res.status == "fetched"
    assert c.option_at_time_quote.call_count == 1
    assert fetch_options.cache_path(tmp_path, "XLE", DAY).exists()


def test_cached_day_is_not_refetched(tmp_path):
    _fetch(_client(), tmp_path)
    c2 = _client()
    res = _fetch(c2, tmp_path)
    assert res.status == "cached"
    assert c2.option_at_time_quote.call_count == 0
    assert c2.option_history_eod.call_count == 0


def test_options_call_uses_minute_boundary_time_and_one_day_range(tmp_path):
    c = _client()
    _fetch(c, tmp_path)
    kw = c.option_at_time_quote.call_args.kwargs
    assert kw["start_date"] == kw["end_date"] == DAY
    assert kw["expiration"] == "*" and kw["max_dte"] == 60
    t = dt.time.fromisoformat(kw["time_of_day"])
    assert t == dt.time(15, 45) and t.second == 0
    eod_kw = c.option_history_eod.call_args.kwargs
    assert eod_kw["start_date"] == eod_kw["end_date"] == dt.date(2020, 1, 2)


def test_early_close_uses_early_snapshot_time(tmp_path):
    cal = calendar.TradingCalendar(set(), {DAY: dt.time(13, 0)})
    c = _client()
    fetch_options.fetch_day(c, "XLE", DAY, cal, tmp_path, retries=1, backoff=0, sleep=lambda s: None)
    assert c.option_at_time_quote.call_args.kwargs["time_of_day"] == "12:45:00"


def test_moneyness_filter_keeps_only_strikes_inside_window(tmp_path):
    _fetch(_client(), tmp_path)
    df = pd.read_parquet(fetch_options.cache_path(tmp_path, "XLE", DAY))
    assert set(df.strike) == {49.0, 50.0, 51.0}
    assert (pd.to_datetime(df.expiration) < pd.Timestamp("2020-03-10")).all()


def test_prior_day_volume_is_attached(tmp_path):
    _fetch(_client(), tmp_path)
    df = pd.read_parquet(fetch_options.cache_path(tmp_path, "XLE", DAY))
    vol = df[(df.strike == 50.0) & (df.right == "CALL")]["prev_day_volume"].iloc[0]
    assert vol == 40


def test_empty_prior_day_eod_records_retryable_failure_and_does_not_cache(tmp_path):
    c = _client(eod=raw_eod([]))
    res = _fetch(c, tmp_path)
    assert res.status == "failed"
    assert not fetch_options.cache_path(tmp_path, "XLE", DAY).exists()
    assert "eod" in fetch_options.read_failures(tmp_path, "XLE").iloc[0]["error"]
    c2 = _client()
    assert _fetch(c2, tmp_path).status == "fetched"


def _cache_empty_prior_day(tmp_path):
    fetch_options._write_atomic(pd.DataFrame(), fetch_options.cache_path(
        tmp_path, "XLE", dt.date(2020, 1, 2)))


@pytest.mark.parametrize("empty_report", ["frame", "no_data"])
def test_empty_prior_report_after_a_no_data_prior_day_is_cached_with_unknown_volume(tmp_path, empty_report):
    from thetadata.errors import NoDataFoundError
    _cache_empty_prior_day(tmp_path)  # the prior day had no data (e.g. XLF 2016-09-19)
    c = _client(eod=raw_eod([]))
    if empty_report == "no_data":
        c.option_history_eod.side_effect = NoDataFoundError("none")
    res = _fetch(c, tmp_path)
    assert res.status == "fetched"
    df = pd.read_parquet(fetch_options.cache_path(tmp_path, "XLE", DAY))
    assert len(df) > 0 and df["prev_day_volume"].isna().all()
    assert fetch_options.read_failures(tmp_path, "XLE").empty
    assert _fetch(_client(), tmp_path).status == "cached"  # no retry needed


def test_transient_eod_failures_stay_retryable_even_when_prior_day_is_cached_with_data(tmp_path):
    fetch_options.fetch_day(_client(), "XLE", dt.date(2020, 1, 2), CAL, tmp_path, retries=1,
                            backoff=0, sleep=lambda s: None)  # prior day cached with quotes
    c = _client()
    c.option_history_eod.side_effect = RuntimeError("deadline")
    assert _fetch(c, tmp_path).status == "failed"
    assert not fetch_options.cache_path(tmp_path, "XLE", DAY).exists()
    assert _fetch(_client(eod=raw_eod([])), tmp_path).status == "failed"  # empty, prior had data
    assert _fetch(_client(), tmp_path).status == "fetched"


def test_transient_eod_error_is_not_cached_as_unknown_even_after_a_no_data_prior_day(tmp_path):
    _cache_empty_prior_day(tmp_path)
    c = _client()
    c.option_history_eod.side_effect = RuntimeError("deadline")  # a real error, not an empty report
    assert _fetch(c, tmp_path).status == "failed"
    assert not fetch_options.cache_path(tmp_path, "XLE", DAY).exists()


def test_prior_day_eod_max_dte_is_widened_by_calendar_gap(tmp_path):
    c = _client()
    _fetch(c, tmp_path)  # Friday 2020-01-03, prior trading day Thursday: gap 1
    assert c.option_history_eod.call_args.kwargs["max_dte"] == 61


def test_retry_gives_up_after_configured_attempts_and_records_failure(tmp_path):
    c = _client()
    c.option_at_time_quote.side_effect = RuntimeError("boom")
    res = _fetch(c, tmp_path)
    assert res.status == "failed"
    assert c.option_at_time_quote.call_count == 3
    assert not fetch_options.cache_path(tmp_path, "XLE", DAY).exists()
    fails = fetch_options.read_failures(tmp_path, "XLE")
    assert len(fails) == 1 and "boom" in fails.iloc[0]["error"]


def test_retry_succeeds_after_transient_error(tmp_path):
    c = _client()
    c.option_at_time_quote.side_effect = [RuntimeError("x"), _quotes()]
    assert _fetch(c, tmp_path).status == "fetched"


def test_no_data_day_is_cached_as_empty(tmp_path):
    from thetadata.errors import NoDataFoundError
    c = _client()
    c.option_at_time_quote.side_effect = NoDataFoundError("none")
    assert _fetch(c, tmp_path).status == "empty"
    c.option_at_time_quote.reset_mock()
    assert _fetch(c, tmp_path).status == "cached"
    assert c.option_at_time_quote.call_count == 0


def test_fetch_range_skips_non_trading_days(tmp_path):
    c = _client()
    out = fetch_options.fetch_range(c, "XLE", dt.date(2020, 1, 3), dt.date(2020, 1, 6), CAL,
                                    tmp_path, workers=1, retries=1, backoff=0)
    assert [r.day for r in out] == [dt.date(2020, 1, 3), dt.date(2020, 1, 6)]


# underlying

def test_underlying_cache_is_reused(tmp_path):
    dl = MagicMock(return_value=underlying_series())
    fetch_underlying.fetch_underlying("XLE", tmp_path, downloader=dl)
    out = fetch_underlying.fetch_underlying("XLE", tmp_path, downloader=dl)
    assert dl.call_count == 1 and len(out) == 10


def test_split_restores_as_traded_close():
    df = underlying_series(6)
    df["close"] = [25.0, 25.0, 25.0, 50.0, 50.0, 50.0]  # yfinance: pre-split adjusted down
    df["splits"] = [0, 0, 0, 2.0, 0, 0]
    out = fetch_underlying.restore_as_traded(df)
    assert out["close_traded"].tolist() == [50.0, 50.0, 50.0, 50.0, 50.0, 50.0]


def test_no_split_leaves_close_unchanged():
    df = underlying_series(4)
    out = fetch_underlying.restore_as_traded(df)
    assert (out["close_traded"] == out["close"]).all()


class _FakeStub:
    def __init__(self):
        self.calls = []
        self.channel_name = "not-callable"

    def GetOptionAtTimeQuote(self, request, **kwargs):
        self.calls.append(kwargs)
        return "stream"


def test_with_deadline_adds_timeout_to_every_stub_call():
    client = MagicMock()
    client.stub = _FakeStub()
    raw = client.stub
    fetch_options.with_deadline(client, seconds=7)
    assert client.stub.GetOptionAtTimeQuote("req") == "stream"
    assert raw.calls == [{"timeout": 7}]


def test_with_deadline_keeps_caller_timeout_and_non_callables():
    client = MagicMock()
    client.stub = _FakeStub()
    raw = client.stub
    fetch_options.with_deadline(client, seconds=7)
    client.stub.GetOptionAtTimeQuote("req", timeout=1)
    assert raw.calls == [{"timeout": 1}]
    assert client.stub.channel_name == "not-callable"


def test_with_deadline_is_idempotent():
    client = MagicMock()
    client.stub = _FakeStub()
    raw = client.stub
    fetch_options.with_deadline(client, seconds=7)
    fetch_options.with_deadline(client, seconds=99)
    client.stub.GetOptionAtTimeQuote("req")
    assert raw.calls == [{"timeout": 7}]


def test_split_restores_as_traded_dividends_and_keeps_adjusted():
    df = underlying_series(6)
    df["close"] = [25.0, 25.0, 25.0, 50.0, 50.0, 50.0]
    df["splits"] = [0, 0, 0, 2.0, 0, 0]
    df["dividends"] = [0.0, 0.5, 0.0, 0.0, 1.0, 0.0]  # yfinance: split-adjusted like close
    out = fetch_underlying.restore_as_traded(df)
    assert out["dividends"].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    assert out["dividends_adj"].tolist() == [0.0, 0.5, 0.0, 0.0, 1.0, 0.0]


def test_old_cache_without_adjusted_dividends_is_migrated_on_read(tmp_path):
    old = underlying_series(6)
    old["close"] = [25.0, 25.0, 25.0, 50.0, 50.0, 50.0]
    old["splits"] = [0, 0, 0, 2.0, 0, 0]
    old["dividends"] = [0.0, 0.5, 0.0, 0.0, 1.0, 0.0]
    old["close_traded"] = [50.0] * 6  # a cache written before dividends were restored
    old.to_parquet(tmp_path / "XLE.parquet")
    dl = MagicMock()
    out = fetch_underlying.fetch_underlying("XLE", tmp_path, downloader=dl)
    assert dl.call_count == 0
    assert out["dividends"].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    assert out["dividends_adj"].tolist() == [0.0, 0.5, 0.0, 0.0, 1.0, 0.0]
    again = fetch_underlying.normalize_cached(out)  # idempotent
    assert again["dividends"].tolist() == out["dividends"].tolist()


def test_corporate_action_dates_come_from_the_splits_column():
    df = underlying_series(6)
    df["splits"] = [0, 0, 2.0, 0, 1.231, 0]
    dates = fetch_underlying.corporate_action_dates(df)
    assert list(dates) == [df.index[2], df.index[4]]
    assert len(fetch_underlying.corporate_action_dates(underlying_series(4))) == 0


def test_moneyness_proxy_ignores_zero_and_crossed_quotes():
    rows = []
    for k in (42.0, 49.0, 50.0, 51.0, 58.0):
        for right, bid, ask in (("CALL", 50 - k + 1.0, 50 - k + 1.1), ("PUT", 1.0, 1.1)):
            rows.append(raw_quote_row(strike=k, right=right, bid=max(bid, 0.0), ask=max(ask, 0.1)))
    # a stale far-out strike with both legs zero-priced would make "call mid == put mid" at 80
    rows += [raw_quote_row(strike=80.0, right="CALL", bid=0.0, ask=0.0),
             raw_quote_row(strike=80.0, right="PUT", bid=0.0, ask=0.0),
             raw_quote_row(strike=30.0, right="CALL", bid=5.0, ask=4.0),   # crossed, mids line up
             raw_quote_row(strike=30.0, right="PUT", bid=4.5, ask=4.0)]
    kept = fetch_options.moneyness_filter(raw_quotes(rows))
    assert {49.0, 50.0, 51.0} <= set(kept.strike)  # the at-the-money strikes survive
    assert 80.0 not in set(kept.strike) and 30.0 not in set(kept.strike)


def test_moneyness_filter_drops_an_expiry_with_no_valid_pair():
    rows = [raw_quote_row(strike=50.0, right="CALL", bid=0.0, ask=0.0),
            raw_quote_row(strike=50.0, right="PUT", bid=1.0, ask=1.1)]
    assert fetch_options.moneyness_filter(raw_quotes(rows)).empty


def test_occ_adjusted_actions_are_corporate_actions_and_leave_the_spot_dividends(monkeypatch):
    import datetime as dt
    ex = pd.Timestamp("2020-01-08")
    monkeypatch.setattr(fetch_underlying.config, "OCC_ADJUSTED_ACTIONS", {"XLE": [
        {"ex_date": dt.date(2020, 1, 8), "strike_adjustment": 1.79, "distribution": 1.791}]})
    df = underlying_series(10)
    assert list(fetch_underlying.corporate_action_dates(df, "XLE")) == [ex]
    assert len(fetch_underlying.corporate_action_dates(df, "XLF")) == 0
    assert len(fetch_underlying.corporate_action_dates(df)) == 0
    divs = pd.Series([0.5, 1.791], index=pd.DatetimeIndex(["2019-12-20", ex]))
    assert list(fetch_underlying.spot_dividends(divs, "XLE").index) == [pd.Timestamp("2019-12-20")]
    assert len(fetch_underlying.spot_dividends(divs, "XLF")) == 2  # other tickers keep every dividend


def test_config_lists_the_xle_2019_special_distribution():
    from vrp import config
    (a,) = config.OCC_ADJUSTED_ACTIONS["XLE"]
    assert a["ex_date"].isoformat() == "2019-12-30" and a["strike_adjustment"] == 1.79
