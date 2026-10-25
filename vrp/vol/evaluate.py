"""Forecast scoring: RMSE, MAE (vol), QLIKE (variance) and Mincer-Zarnowitz with Newey-West SEs.

Open when changing how HAR, trailing RV and IV forecasts are compared. Pre-holdout dates only.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from vrp import config

MODELS = ["har", "rv21", "iv30"]


def rmse(realized, forecast) -> float:
    """Use when scoring a vol forecast by root mean squared error (vol units)."""
    return float(np.sqrt(np.mean((np.asarray(realized) - np.asarray(forecast)) ** 2)))


def mae(realized, forecast) -> float:
    """Use when scoring a vol forecast by mean absolute error (vol units)."""
    return float(np.mean(np.abs(np.asarray(realized) - np.asarray(forecast))))


def qlike(realized, forecast) -> float:
    """Use when scoring on variance: mean(r/f - ln(r/f) - 1) with r, f the squared vols.

    Under-forecasts (f < r) are penalized more than equal-sized over-forecasts.
    """
    floor = config.HAR_VOL_FLOOR
    ratio = (np.maximum(np.asarray(realized, dtype=float), floor) ** 2
             / np.maximum(np.asarray(forecast, dtype=float), floor) ** 2)
    return float(np.mean(ratio - np.log(ratio) - 1))


def mincer_zarnowitz(realized, forecast, lags: int = config.MZ_LAGS) -> dict:
    """Use when regressing realized on forecast; Newey-West (HAC) standard errors at `lags`.

    A forecast is efficient when alpha = 0 and beta = 1.
    """
    X = sm.add_constant(np.asarray(forecast, dtype=float))
    fit = sm.OLS(np.asarray(realized, dtype=float), X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"mz_alpha": float(fit.params[0]), "mz_beta": float(fit.params[1]),
            "mz_alpha_se": float(fit.bse[0]), "mz_beta_se": float(fit.bse[1])}


def evaluate_forecasts(df: pd.DataFrame, holdout=config.HOLDOUT_START) -> pd.DataFrame:
    """Use when scoring every model per ticker on their common pre-holdout sample.

    df columns: date, ticker, realized (forward 21-day close-to-close vol) and any of har, rv21,
    iv30. Rows on or after `holdout` are dropped; models that are entirely missing are skipped.
    """
    d = df[pd.to_datetime(df["date"]) < pd.Timestamp(holdout)]
    cols = [m for m in MODELS if m in d.columns and d[m].notna().any()]
    rows = []
    for ticker, g in d.groupby("ticker"):
        g = g.dropna(subset=["realized"] + cols)
        if g.empty:
            continue
        for m in cols:
            rows.append({"ticker": ticker, "model": m, "n": len(g),
                         "rmse": rmse(g["realized"], g[m]), "mae": mae(g["realized"], g[m]),
                         "qlike": qlike(g["realized"], g[m]),
                         **mincer_zarnowitz(g["realized"], g[m])})
    return pd.DataFrame(rows, columns=["ticker", "model", "n", "rmse", "mae", "qlike", "mz_alpha",
                                       "mz_beta", "mz_alpha_se", "mz_beta_se"])
