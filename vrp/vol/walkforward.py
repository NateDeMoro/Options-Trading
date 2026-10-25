"""Expanding-window monthly HAR refits giving one out-of-sample forecast per day plus an error band.

Open when changing refit cadence, the gap rule, or the forecast-error band. The forecast for the
decision on day t uses OHLC through t-1 only (the day-t close comes after the 15:45 decision).
The forecast on day t targets the vol of returns t .. t+h-1.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vrp import config
from vrp.vol import har, realized


@dataclass
class WalkForwardResult:
    """Use when you need the walk-forward forecasts together with the per-refit fit log."""
    forecasts: pd.DataFrame  # index: decision date; har_forecast, error_band, realized_fwd, rv_trailing
    fits: pd.DataFrame  # one row per refit: refit_date, n_train, last_target_end, sigma2


def walk_forward(ohlc: pd.DataFrame, horizon: int = config.HAR_HORIZON,
                 min_train: int = config.HAR_MIN_TRAIN_ROWS,
                 band_window: int = config.BAND_WINDOW,
                 band_min: int = config.BAND_MIN_ERRORS) -> WalkForwardResult:
    """Use when you need out-of-sample HAR forecasts for every day of one ticker's OHLC frame.

    Refits on the first trading day of each month using rows whose target window closed by the
    previous day (drops the last `horizon` rows, the gap); no forecast until `min_train` usable
    rows. error_band is the std of the trailing `band_window` errors whose outcome windows closed
    before the forecast date, NaN below `band_min` errors.
    """
    close = ohlc["close"]
    idx = close.index
    n = len(idx)
    X = har.har_features(close)
    y = har.har_target(close, horizon)
    rv_fwd = realized.forward_realized_vol(close, horizon)
    rv_trail = realized.trailing_realized_vol(close, horizon)

    month = idx.to_period("M")
    refit_pos = [j for j in range(1, n) if j == 1 or month[j] != month[j - 1]]
    forecast = np.full(n, np.nan)
    fits = []
    for k, j in enumerate(refit_pos):
        p = j - 1  # last row whose close is known at the refit
        last_train = p - horizon  # rows after this have incomplete targets (the gap)
        if last_train < 0:
            continue
        Xt, yt = X.iloc[: last_train + 1], y.iloc[: last_train + 1]
        if (Xt.notna().all(axis=1) & yt.notna()).sum() < min_train:
            continue
        model = har.fit_har(Xt, yt)
        fits.append({"refit_date": idx[j], "n_train": model.n,
                     "last_target_end": idx[last_train + horizon], "sigma2": model.sigma2})
        end = refit_pos[k + 1] if k + 1 < len(refit_pos) else n
        rows = np.arange(j, end)
        forecast[rows] = har.predict(model, X.iloc[rows - 1]).to_numpy()

    out = pd.DataFrame(index=idx)
    out["har_forecast"] = forecast
    # features/outcomes are as of the previous close (decision at 15:45 on t)
    out["realized_fwd"] = rv_fwd.shift(1)
    out["rv_trailing"] = rv_trail.shift(1)
    err = out["realized_fwd"] - out["har_forecast"]
    # error i is usable for a forecast on day j only if its outcome closed before j: i <= j-h
    out["error_band"] = err.shift(horizon).rolling(band_window, min_periods=band_min).std()
    fit_df = pd.DataFrame(fits, columns=["refit_date", "n_train", "last_target_end", "sigma2"])
    return WalkForwardResult(out, fit_df)
