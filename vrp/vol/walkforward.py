"""Expanding-window monthly HAR refits giving one out-of-sample forecast per day plus an error band.

Open when changing refit cadence, the gap rule, the forecast-error band or the 15:45 timing. The
forecast for the decision on day t is made at 15:45: features run through day t with day t's close
replaced by the 15:45 snapshot spot (`spot`, from iv30.parquet), so it sees the day's move so far
just as implied vol does; training uses official closes only. The forecast on day t targets the vol
of returns t+1 .. t+h (what the straddle earns against). Days without a snapshot spot get no
forecast (and so no trade). Returns are dividend-adjusted when the frame carries dividends.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vrp import config
from vrp.vol import har, realized


@dataclass
class WalkForwardResult:
    """Use when you need the walk-forward forecasts together with the per-refit fit log."""
    forecasts: pd.DataFrame  # index: decision date; har_forecast, har_var, error_band, realized_fwd, rv_trailing
    fits: pd.DataFrame  # one row per refit: refit_date, n_train, last_target_end, sigma2


def _split_adjusted(ohlc: pd.DataFrame, spot: pd.Series) -> pd.Series:
    """Use to put the as-traded 15:45 spot on the split-adjusted scale of `close`."""
    s = spot.reindex(ohlc.index).astype(float)
    if "close_traded" in ohlc:
        s = s * (ohlc["close"] / ohlc["close_traded"])
    return s


def walk_forward(ohlc: pd.DataFrame, spot: pd.Series, horizon: int = config.HAR_HORIZON,
                 min_train: int = config.HAR_MIN_TRAIN_ROWS,
                 band_window: int = config.BAND_WINDOW,
                 band_min: int = config.BAND_MIN_ERRORS) -> WalkForwardResult:
    """Use when you need out-of-sample HAR forecasts for every day of one ticker's OHLC frame.

    `spot`: the as-traded 15:45 snapshot spot indexed by date. Refits on the first trading day of
    each month using rows whose target window closed by the previous day (drops the last
    `horizon` rows, the gap), so no training target extends past the refit date; no forecast until
    `min_train` usable rows. error_band is the std of the trailing `band_window` errors whose
    outcome windows closed before the forecast date (error i is known on day j when
    i + horizon < j), NaN below `band_min` errors.
    """
    close = ohlc["close"]
    idx = close.index
    n = len(idx)
    div = (ohlc["dividends_adj"] if "dividends_adj" in ohlc
           else ohlc["dividends"] if "dividends" in ohlc else None)
    live_close = _split_adjusted(ohlc, spot)
    X = har.har_features(close, dividends=div)  # training: official closes
    X_live = har.har_live_features(close, live_close, dividends=div)  # prediction: 15:45 on day t
    y = har.har_target(close, horizon, dividends=div)
    rv_fwd = realized.forward_realized_vol(close, horizon, div)
    r2 = realized.close_to_close_var(close, div)
    live_r2 = np.log((live_close + (div.reindex(idx).fillna(0.0) if div is not None else 0.0))
                     / close.shift(1)) ** 2
    rv_trail = realized.annualize((r2.shift(1).rolling(horizon - 1).sum() + live_r2) / horizon)

    month = idx.to_period("M")
    refit_pos = [j for j in range(1, n) if j == 1 or month[j] != month[j - 1]]
    forecast = np.full(n, np.nan)
    variance = np.full(n, np.nan)
    fits = []
    for k, j in enumerate(refit_pos):
        p = j - 1  # last row whose official close is known at the refit
        last_train = p - horizon  # rows after this have targets running past the refit (the gap)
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
        forecast[rows] = har.predict(model, X_live.iloc[rows]).to_numpy()
        variance[rows] = har.predict_var(model, X_live.iloc[rows]).to_numpy()

    out = pd.DataFrame(index=idx)
    out["har_forecast"] = forecast
    out["har_var"] = variance
    # day t's decision: outcome is the vol of returns t+1..t+h; the trailing vol includes the
    # 15:45 return on day t
    out["realized_fwd"] = rv_fwd
    out["rv_trailing"] = rv_trail
    err = out["realized_fwd"] - out["har_forecast"]
    # error i is known at 15:45 on day j only if its last return (day i+h) closed before j
    out["error_band"] = err.shift(horizon + 1).rolling(band_window, min_periods=band_min).std()
    fit_df = pd.DataFrame(fits, columns=["refit_date", "n_train", "last_target_end", "sigma2"])
    return WalkForwardResult(out, fit_df)
