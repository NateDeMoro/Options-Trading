"""Cash-account interest: the balance earns (or pays) the continuous T-bill rate daily.

Open when changing how idle capital, negative cash or the excess-return baseline accrue interest.
Interest on day t covers the calendar days since the previous trading day at the previous day's
rate (weekends and holidays accrue). Missing rates raise, as in phase 2.
"""
import math

import pandas as pd

from vrp import config


def accrue_interest(balance: float, rate: float, days: float) -> float:
    """Use when you need the interest on a cash balance over `days` calendar days.

    Continuous compounding: balance * (exp(rate * days / 365) - 1). Negative balances pay.
    """
    return balance * math.expm1(rate * days / config.DAYS_PER_YEAR)


def rate_on(rates: pd.Series, date) -> float:
    """Use when you need the continuous rate for a date (last observation on or before it).

    Raises ValueError when the series is empty, starts after the date, or the value is NaN.
    """
    r = rates.asof(pd.Timestamp(date)) if len(rates) else float("nan")
    if pd.isna(r):
        raise ValueError(f"no risk-free rate on or before {pd.Timestamp(date).date()}; "
                         "run phase 1 (fetch_rates) so the rates file covers the backtest dates")
    return float(r)
