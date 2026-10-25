"""HAR-RV on log close-to-close realized vol: features, target, OLS fit, bias-corrected forecast.

Open when changing the HAR specification. Features at row t use closes through t only; the
walk-forward module applies the one-day lag for the 15:45 decision.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vrp import config
from vrp.vol import realized

FEATURES = ["lag_d", "lag_w", "lag_m"]


def log_vol(daily_var: pd.Series, floor: float = config.HAR_VOL_FLOOR) -> pd.Series:
    """Use when taking logs of vol: variance is floored so zero-variance days stay finite."""
    ann = daily_var * config.TRADING_DAYS
    return 0.5 * np.log(np.maximum(ann, floor ** 2))


def har_features(close: pd.Series, floor: float = config.HAR_VOL_FLOOR) -> pd.DataFrame:
    """Use when you need daily, weekly (5) and monthly (22) log-vol terms as of the close of t."""
    r2 = realized.close_to_close_var(close)
    return pd.DataFrame({
        "lag_d": log_vol(r2, floor),
        "lag_w": log_vol(r2.rolling(5).mean(), floor),
        "lag_m": log_vol(r2.rolling(22).mean(), floor),
    })


def har_target(close: pd.Series, h: int = config.HAR_HORIZON,
               floor: float = config.HAR_VOL_FLOOR) -> pd.Series:
    """Use when you need the log of the realized vol over the h returns after row t."""
    fwd = realized.forward_realized_vol(close, h)
    return np.log(np.maximum(fwd, floor))


@dataclass
class HarModel:
    """Use when you need the fitted HAR coefficients and residual variance."""
    intercept: float
    coefs: np.ndarray
    sigma2: float  # residual variance of the log model
    n: int


def fit_har(X: pd.DataFrame, y: pd.Series) -> HarModel:
    """Use when fitting HAR by OLS on rows where features and target are all present."""
    ok = X[FEATURES].notna().all(axis=1) & y.notna()
    A = np.column_stack([np.ones(ok.sum()), X.loc[ok, FEATURES].to_numpy()])
    beta, *_ = np.linalg.lstsq(A, y[ok].to_numpy(), rcond=None)
    resid = y[ok].to_numpy() - A @ beta
    dof = max(len(resid) - A.shape[1], 1)
    return HarModel(float(beta[0]), beta[1:], float(resid @ resid / dof), int(ok.sum()))


def predict_log(model: HarModel, X: pd.DataFrame) -> pd.Series:
    """Use when you need the fitted log-vol (no bias correction)."""
    return pd.Series(model.intercept + X[FEATURES].to_numpy() @ model.coefs, index=X.index)


def predict(model: HarModel, X: pd.DataFrame) -> pd.Series:
    """Use when you need an annualized vol forecast: exp(mean + sigma2/2), the log-normal mean."""
    return np.exp(predict_log(model, X) + 0.5 * model.sigma2)
