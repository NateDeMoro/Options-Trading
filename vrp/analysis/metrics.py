"""Performance metrics on a daily return-on-capital series (fixed capital base).

Open when changing how strategies are scored: Sharpe, drawdown, tail risk, turnover, margin use.
Returns are daily fractions of the fixed capital base, so equity is the running sum (arithmetic,
no compounding). Sharpe and comparisons use `ret_excess` (return over the T-bill account).
"""
import numpy as np
import pandas as pd

from vrp import config

ANN = config.TRADING_DAYS


def capital_for(ticker: str) -> float:
    """Use to get the fixed capital base behind a daily row set (COMBINED = equal-capital sum)."""
    if ticker == "COMBINED":
        return config.CAPITAL_PER_TICKER * len(config.COMBINED_TICKERS)
    return config.CAPITAL_PER_TICKER


def sharpe(ret: pd.Series, periods: int = ANN) -> float:
    """Use for the annualized Sharpe ratio of daily excess returns; NaN if the series is constant."""
    r = pd.Series(ret).dropna()
    if len(r) < 2:
        return float("nan")
    sd = r.std(ddof=1)
    if not np.isfinite(sd) or sd < 1e-15:
        return float("nan")
    return float(r.mean() / sd * np.sqrt(periods))


def max_drawdown(ret: pd.Series) -> tuple[float, int]:
    """Use for (max drawdown in capital fractions, longest time below a prior peak in observations)."""
    eq = np.concatenate([[0.0], pd.Series(ret).fillna(0.0).cumsum().to_numpy()])
    peak = np.maximum.accumulate(eq)
    dd = eq - peak
    longest = run = 0
    for below in dd[1:] < -1e-15:
        run = run + 1 if below else 0
        longest = max(longest, run)
    return float(dd.min()), int(longest)


def cvar(ret: pd.Series, alpha: float = 0.05) -> float:
    """Use for expected shortfall: the mean of the worst `alpha` share of daily returns."""
    r = np.sort(pd.Series(ret).dropna().to_numpy())
    if len(r) == 0:
        return float("nan")
    k = max(1, int(np.ceil(alpha * len(r) - 1e-12)))
    return float(r[:k].mean())


def worst_periods(ret: pd.Series) -> dict:
    """Use for the worst day, calendar week and calendar month (sums of daily returns)."""
    r = pd.Series(ret).dropna()
    r.index = pd.DatetimeIndex(r.index)
    return {"worst_day": float(r.min()),
            "worst_week": float(r.resample("W").sum().min()),
            "worst_month": float(r.resample("ME").sum().min())}


def ann_vol(ret: pd.Series) -> float:
    """Use for the annualized volatility of a daily return series (NaN with fewer than two points)."""
    r = pd.Series(ret).dropna()
    return float(r.std(ddof=1) * np.sqrt(ANN)) if len(r) > 1 else float("nan")


def vol_matched_tail(ret: pd.Series, target_vol: float) -> dict:
    """Use to compare tail risk at equal volatility: the series scaled so its annualized volatility
    equals `target_vol` (e.g. always-sell's), then its drawdown, CVaR and worst day/week/month.

    A part-time strategy looks safer than a full-time one at actual exposure only because it holds
    fewer positions; at matched volatility the comparison is about the shape of the losses.
    Keys carry the prefix `vm_`; `vm_scale` is the leverage applied.
    """
    r = pd.Series(ret).dropna()
    vol = ann_vol(r)
    nan = {"vm_scale": float("nan"), "vm_max_drawdown": float("nan"), "vm_cvar_5": float("nan"),
           "vm_worst_day": float("nan"), "vm_worst_week": float("nan"), "vm_worst_month": float("nan")}
    if not (np.isfinite(vol) and vol > 1e-15 and np.isfinite(target_vol)):
        return nan
    scale = target_vol / vol
    x = r * scale
    dd, _ = max_drawdown(x)
    w = worst_periods(x)
    return {"vm_scale": float(scale), "vm_max_drawdown": dd, "vm_cvar_5": cvar(x, 0.05),
            "vm_worst_day": w["worst_day"], "vm_worst_week": w["worst_week"],
            "vm_worst_month": w["worst_month"]}


def summarize(df: pd.DataFrame, capital: float, ret_col: str = "ret_excess",
              target_vol: float | None = None) -> dict:
    """Use for the metric row of one strategy/ticker/parameter set.

    df: its daily rows (date, ret_col, n_open, hedge_notional, option_notional, margin).
    turnover_annual is traded hedge plus option notional per year as a multiple of capital;
    peak_margin_share is the maximum margin in use over capital (flagged when above 100%).
    If df has a `capital` column (COMBINED rows: the capital of the tickers present that date) the
    capital-based metrics divide by it per date, matching the returns; rows without one (per-ticker rows in a mixed frame) use the scalar `capital`.
    Level metrics are "at actual exposure"; `mean_open` (average open positions) says how much
    exposure that was. With `target_vol` the tail metrics are also reported volatility-matched
    (vm_* keys, see vol_matched_tail).
    """
    d = df.sort_values("date")
    r = d[ret_col].astype(float)
    n = len(d)
    dd, dur = max_drawdown(r)
    years = n / ANN
    cap = d["capital"].astype(float).fillna(capital) if "capital" in d else capital
    traded = ((d["hedge_notional"] + d["option_notional"]) / cap).sum()
    peak = float((d["margin"] / cap).max()) if n else float("nan")
    return {
        "n_days": n,
        "total_return": float(r.sum()),
        "ann_return": float(r.mean() * ANN) if n else float("nan"),
        "ann_vol": float(r.std(ddof=1) * np.sqrt(ANN)) if n > 1 else float("nan"),
        "sharpe": sharpe(r),
        "max_drawdown": dd,
        "max_dd_days": dur,
        **worst_periods(d.set_index("date")[ret_col].astype(float)),
        "cvar_5": cvar(r, 0.05),
        "skew": float(r.skew()) if n > 2 else float("nan"),
        "turnover_annual": float(traded / years) if years else float("nan"),
        "share_days_open": float((d["n_open"] > 0).mean()) if n else float("nan"),
        "mean_open": float(d["n_open"].mean()) if n else float("nan"),
        "peak_margin_share": peak,
        "margin_over_capital": bool(peak > 1.0),
        **({} if target_vol is None else vol_matched_tail(r.set_axis(pd.DatetimeIndex(d["date"])), target_vol)),
    }


LEVEL_COLUMNS = ("total_return", "ann_return", "ann_vol", "max_drawdown", "worst_day", "worst_week",
                 "worst_month", "cvar_5")  # raw level metrics: they scale with how much is held
ACTUAL_EXPOSURE = "_at_actual_exposure"


def label_actual_exposure(df: pd.DataFrame) -> pd.DataFrame:
    """Use when writing a metrics table: suffix the raw level columns (LEVEL_COLUMNS) with
    `_at_actual_exposure`, so no reader mistakes a part-time strategy's smaller drawdown for safety.
    Ratios, counts, `mean_open` and the vm_* (volatility-matched) columns keep their names."""
    return df.rename(columns={c: c + ACTUAL_EXPOSURE for c in LEVEL_COLUMNS if c in df.columns})
