"""Daily variance estimators and forward/trailing realized vol from daily OHLC.

Open when changing realized-vol definitions. The HAR target and the vol compared against IV is
close-to-close (what a daily-hedged straddle earns against); range estimators are inputs and
robustness variants only because they sit at a different level.
"""
import numpy as np
import pandas as pd

from vrp import config


def log_returns(close: pd.Series, dividends: pd.Series | None = None) -> pd.Series:
    """Use when you need close-to-close log returns (first row is NaN).

    With `dividends` (same price scale as `close`, indexed alike) the return is dividend-adjusted,
    log((close + dividend) / previous close), so an ex-dividend drop is not counted as volatility.
    """
    num = close if dividends is None else close + dividends.reindex(close.index).fillna(0.0)
    return np.log(num / close.shift(1))


def close_to_close_var(close: pd.Series, dividends: pd.Series | None = None) -> pd.Series:
    """Use when you need the daily close-to-close variance proxy (squared log return)."""
    return log_returns(close, dividends) ** 2


def parkinson_var(high: pd.Series, low: pd.Series) -> pd.Series:
    """Use when you need the Parkinson high-low daily variance."""
    return np.log(high / low) ** 2 / (4 * np.log(2))


def garman_klass_var(open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series
                     ) -> pd.Series:
    """Use when you need Garman-Klass daily variance plus the squared overnight gap."""
    overnight = np.log(open_ / close.shift(1)) ** 2
    gk = 0.5 * np.log(high / low) ** 2 - (2 * np.log(2) - 1) * np.log(close / open_) ** 2
    return overnight + gk


def yang_zhang_var(open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series,
                   window: int = 21) -> pd.Series:
    """Use when you need the rolling Yang-Zhang daily variance over `window` days."""
    o = np.log(open_ / close.shift(1))
    c = np.log(close / open_)
    rs = np.log(high / close) * np.log(high / open_) + np.log(low / close) * np.log(low / open_)
    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    return (o.rolling(window).var() + k * c.rolling(window).var()
            + (1 - k) * rs.rolling(window).mean())


def annualize(daily_var: pd.Series, periods: int = config.TRADING_DAYS) -> pd.Series:
    """Use when converting a daily variance into an annualized volatility."""
    return np.sqrt(daily_var * periods)


def forward_realized_vol(close: pd.Series, h: int = config.HAR_HORIZON,
                         dividends: pd.Series | None = None) -> pd.Series:
    """Use when you need the realized vol of the h returns AFTER row t (rows t+1..t+h).

    Row t holds close-to-close vol over exactly the next h trading days; NaN near the end.
    """
    return annualize(close_to_close_var(close, dividends).rolling(h).mean().shift(-h))


def trailing_realized_vol(close: pd.Series, window: int = config.HAR_HORIZON,
                          dividends: pd.Series | None = None) -> pd.Series:
    """Use when you need realized vol of the `window` returns ending at row t (inclusive)."""
    return annualize(close_to_close_var(close, dividends).rolling(window).mean())
