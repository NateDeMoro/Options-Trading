import datetime as dt
from unittest.mock import MagicMock

import pandas as pd

from vrp.data import calendar

CAL_2019 = pd.DataFrame({
    "date": ["2019-11-28", "2019-11-29", "2019-12-24", "2019-12-25"],
    "type": ["full_close", "early_close", "early_close", "full_close"],
    "open": [None, "09:30:00", "09:30:00", None],
    "close": [None, "13:00:00", "13:00:00", None],
})


def _cal():
    return calendar.TradingCalendar.from_frames([CAL_2019])


def test_early_close_day_snapshot_is_15_minutes_before_close():
    assert _cal().snapshot_time(dt.date(2019, 11, 29)) == dt.time(12, 45)


def test_normal_day_snapshot_is_1545():
    assert _cal().snapshot_time(dt.date(2019, 11, 27)) == dt.time(15, 45)


def test_holiday_is_not_a_trading_day():
    cal = _cal()
    assert not cal.is_trading_day(dt.date(2019, 11, 28))
    assert not cal.is_trading_day(dt.date(2019, 12, 25))
    assert cal.is_trading_day(dt.date(2019, 11, 29))


def test_weekend_is_not_a_trading_day():
    assert not _cal().is_trading_day(dt.date(2019, 11, 30))


def test_trading_days_range_and_previous_day():
    cal = _cal()
    days = cal.trading_days(dt.date(2019, 11, 26), dt.date(2019, 12, 2))
    assert days == [dt.date(2019, 11, 26), dt.date(2019, 11, 27), dt.date(2019, 11, 29),
                    dt.date(2019, 12, 2)]
    assert cal.previous_trading_day(dt.date(2019, 11, 29)) == dt.date(2019, 11, 27)


def test_year_is_cached_after_first_load(tmp_path):
    client = MagicMock()
    client.calendar_year.return_value = CAL_2019
    calendar.load_year(client, 2019, tmp_path)
    calendar.load_year(client, 2019, tmp_path)
    assert client.calendar_year.call_count == 1


def test_default_unscheduled_closures_come_from_config():
    import datetime as dt
    from vrp import config
    cal = calendar.TradingCalendar({dt.date(2018, 12, 5), dt.date(2025, 1, 9), dt.date(2019, 7, 4)}, {})
    assert cal.unscheduled == config.UNSCHEDULED_CLOSURES
    assert dt.date(2018, 12, 5) in cal.known_closes("2018-12-03")
    assert dt.date(2018, 12, 5) not in cal.known_closes("2018-11-30")
    assert dt.date(2019, 7, 4) in cal.known_closes("2019-01-02")  # scheduled holidays are always known
    assert config.UNSCHEDULED_CLOSURES[dt.date(2018, 12, 5)] == dt.date(2018, 12, 1)
