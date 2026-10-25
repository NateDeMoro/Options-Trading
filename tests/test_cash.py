import math

import pandas as pd
import pytest

from vrp.backtest import cash


def test_positive_balance_earns_continuous_rate():
    assert cash.accrue_interest(1_000_000, 0.05, 1) == pytest.approx(
        1_000_000 * (math.exp(0.05 / 365) - 1))


def test_negative_balance_pays_the_same_rate():
    pos = cash.accrue_interest(250_000, 0.04, 3)
    neg = cash.accrue_interest(-250_000, 0.04, 3)
    assert pos > 0 and neg < 0
    assert neg == pytest.approx(-250_000 * (math.exp(0.04 * 3 / 365) - 1))


def test_zero_rate_or_zero_days_accrues_nothing():
    assert cash.accrue_interest(1e6, 0.0, 5) == 0.0
    assert cash.accrue_interest(1e6, 0.05, 0) == 0.0


def test_daily_compounding_matches_continuous_over_a_year():
    bal = 1_000_000.0
    for _ in range(365):
        bal += cash.accrue_interest(bal, 0.03, 1)
    assert bal == pytest.approx(1_000_000 * math.exp(0.03), rel=1e-12)


def test_rate_on_uses_last_known_rate_and_raises_when_missing():
    rates = pd.Series([0.01, 0.02], index=pd.to_datetime(["2020-01-02", "2020-01-06"]))
    assert cash.rate_on(rates, pd.Timestamp("2020-01-02")) == 0.01
    assert cash.rate_on(rates, pd.Timestamp("2020-01-04")) == 0.01  # weekend: forward-fill
    assert cash.rate_on(rates, pd.Timestamp("2020-01-07")) == 0.02
    with pytest.raises(ValueError):
        cash.rate_on(rates, pd.Timestamp("2019-12-31"))
    with pytest.raises(ValueError):
        cash.rate_on(pd.Series(dtype=float), pd.Timestamp("2020-01-02"))
    with pytest.raises(ValueError):
        cash.rate_on(pd.Series([float("nan")], index=pd.to_datetime(["2020-01-02"])),
                     pd.Timestamp("2020-01-03"))
