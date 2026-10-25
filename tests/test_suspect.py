import datetime as dt

import pandas as pd
import pytest

from tests.fixtures.frames import raw_quote_row, raw_quotes
from vrp.data import calendar, fetch_options, suspect

CAL = calendar.TradingCalendar(set(), {})
DAY = dt.date(2020, 1, 6)
EXPIRY = "2020-02-07"  # 32 days out


def _day_frame(strikes, forward=50.0):
    rows = []
    for k in strikes:
        put = 1.0 + max(k - forward, 0.0)
        call = put + forward - k
        for right, mid in (("CALL", call), ("PUT", put)):
            rows.append(raw_quote_row(expiration=EXPIRY, strike=k, right=right, bid=max(mid - 0.05, 0.01),
                                      ask=mid + 0.05, timestamp="2020-01-06 15:44:30-05:00"))
    return raw_quotes(rows)


def _write(tmp_path, strikes, day=DAY):
    p = fetch_options.cache_path(tmp_path, "XLE", day)
    p.parent.mkdir(parents=True, exist_ok=True)
    _day_frame(strikes).to_parquet(p)
    return p


def test_flags_a_day_whose_atm_strikes_were_trimmed(tmp_path):
    _write(tmp_path, [40.0, 42.0, 44.0, 46.0, 56.0, 58.0, 60.0])  # nothing within 2% of 50
    out = suspect.find_suspect_days(tmp_path, "XLE", DAY, DAY, CAL)
    assert len(out) == 1 and out.iloc[0]["reason"] == "no_strike_near_forward"
    assert out.iloc[0]["forward"] == pytest.approx(50.0, abs=0.5) and out.iloc[0]["rel_gap"] > 0.02


def test_does_not_flag_a_day_with_strikes_at_the_money(tmp_path):
    _write(tmp_path, [46.0, 48.0, 50.0, 52.0, 54.0])
    assert suspect.find_suspect_days(tmp_path, "XLE", DAY, DAY, CAL).empty


def test_find_is_read_only(tmp_path):
    p = _write(tmp_path, [40.0, 42.0, 44.0, 46.0, 56.0, 58.0, 60.0])
    before = p.read_bytes()
    suspect.find_suspect_days(tmp_path, "XLE", DAY, DAY, CAL)
    assert p.read_bytes() == before and [x.name for x in p.parent.iterdir()] == [p.name]


def test_refetch_replaces_only_the_listed_days(tmp_path):
    from unittest.mock import MagicMock
    bad = _write(tmp_path, [40.0, 44.0, 56.0, 60.0])
    other_day = dt.date(2020, 1, 7)
    other = _write(tmp_path, [46.0, 50.0, 54.0], day=other_day)
    other_bytes = other.read_bytes()
    client = MagicMock()
    client.option_at_time_quote.return_value = _day_frame([48.0, 50.0, 52.0])
    client.option_history_eod.return_value = pd.DataFrame(
        [(EXPIRY, 50.0, "CALL", 10)], columns=["expiration", "strike", "right", "volume"])
    res = suspect.refetch_suspect_days(client, "XLE", [DAY], CAL, tmp_path)
    assert [r.status for r in res] == ["fetched"] and client.option_at_time_quote.call_count == 1
    assert set(pd.read_parquet(bad).strike) == {48.0, 50.0, 52.0}  # replaced
    assert other.read_bytes() == other_bytes  # untouched
    assert suspect.find_suspect_days(tmp_path, "XLE", DAY, DAY, CAL).empty


def test_failed_refetch_keeps_the_old_cached_day_and_leaves_no_temp_files(tmp_path):
    from unittest.mock import MagicMock
    bad = _write(tmp_path, [40.0, 44.0, 56.0, 60.0])
    before = bad.read_bytes()
    client = MagicMock()
    client.option_at_time_quote.side_effect = RuntimeError("vendor down")
    res = suspect.refetch_suspect_days(client, "XLE", [DAY], CAL, tmp_path, retries=2, backoff=0.0)
    assert [r.status for r in res] == ["failed"]
    assert bad.read_bytes() == before  # the old file is still there
    assert not any(p.name.startswith(".refetch-") for p in tmp_path.iterdir())


def test_refetch_finds_an_empty_prior_day_in_the_real_cache(tmp_path):
    from unittest.mock import MagicMock
    from thetadata.errors import NoDataFoundError
    prev = CAL.previous_trading_day(DAY)
    p = fetch_options.cache_path(tmp_path, "XLE", prev)
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame().to_parquet(p)  # the prior day had no vendor data
    old = _write(tmp_path, [40.0, 44.0, 56.0, 60.0])
    client = MagicMock()
    client.option_at_time_quote.return_value = _day_frame([48.0, 50.0, 52.0])
    client.option_history_eod.side_effect = NoDataFoundError("none")
    res = suspect.refetch_suspect_days(client, "XLE", [DAY], CAL, tmp_path, retries=1, backoff=0.0)
    assert [r.status for r in res] == ["fetched"]
    assert pd.read_parquet(old)["prev_day_volume"].isna().all()


def test_cli_flag_runs_the_read_only_diagnostic_without_the_download(monkeypatch):
    from vrp.data import build
    seen = {}
    monkeypatch.setattr(build, "_suspect_days", lambda a: seen.update(find=a.find_suspect_days,
                                                                      refetch=a.refetch_suspect_days))
    build.main(["--find-suspect-days", "--tickers", "XLE"])
    assert seen == {"find": True, "refetch": False}


def _chain_days(day_strikes, expiry="2020-02-07"):
    rows = [{"date": pd.Timestamp(d), "expiration": pd.Timestamp(expiry), "strike": k}
            for d, ks in day_strikes.items() for k in ks]
    return pd.DataFrame(rows)


def test_strike_adjustment_detector_flags_an_expiry_whose_strikes_all_moved():
    chain = _chain_days({"2019-12-27": [51.0, 52.0, 53.0, 54.0], "2019-12-30": [49.21, 50.21, 51.21, 52.21]})
    out = suspect.strike_adjustment_dates(chain)
    assert list(out["date"]) == [pd.Timestamp("2019-12-30")]


def test_strike_adjustment_detector_ignores_normal_strike_churn():
    chain = _chain_days({"2019-12-27": [51.0, 52.0, 53.0, 54.0], "2019-12-30": [52.0, 53.0, 54.0, 55.0]})
    assert suspect.strike_adjustment_dates(chain).empty


def test_unexplained_adjustments_exclude_known_actions(monkeypatch):
    import datetime as dt
    from tests.fixtures.frames import underlying_series
    chain = _chain_days({"2020-01-02": [51.0, 52.0, 53.0], "2020-01-03": [49.0, 50.0, 48.5]})
    ohlc = underlying_series(5)
    assert len(suspect.unexplained_strike_adjustments(chain, "XLE", ohlc)) == 1
    monkeypatch.setattr(suspect.config, "OCC_ADJUSTED_ACTIONS", {"XLE": [
        {"ex_date": dt.date(2020, 1, 3), "strike_adjustment": 2.0, "distribution": 2.0}]})
    assert suspect.unexplained_strike_adjustments(chain, "XLE", ohlc).empty
