"""Does the signal pick better trades? Return on premium regressed on the entry-day signal.

Open when changing the primary hypothesis test (answer 3 in the README), its bootstrap, or the
quintile sort. The sample is always-sell's own positions (bid/ask fills, base costs), so it is
free of the filter's time-in-market: each position's return on premium is its P&L (options,
hedge and costs, no interest) over its entry straddle mid premium, regressed on the entry-day
band_z with ticker fixed effects, pooled across tickers. Inference is a moving-block bootstrap
over entry dates: blocks of `BLOCK` (63) consecutive entry dates, and every position entered on a
drawn date moves with it, so same-day trades across tickers stay paired. The one-sided p-value
tests a positive slope; the bootstrap SE gives the effective number of independent
observations (N x (iid SE / bootstrap SE)^2) and the minimum detectable slope.
"""
import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from vrp import config

BLOCK = config.SKILL_BLOCK  # pre-registered pass/fail block (entry dates); 21 and 126 are sensitivity only
MULTIPLIER = config.CONTRACT_MULTIPLIER


def position_table(positions: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Use to turn a positions frame into the regression sample: ticker, entry_date, ret, band_z.

    Keeps always-sell rows (when a `strategy` column exists) that were settled or closed (not
    still open), entered on or after `start` and before `end` when given, with a defined entry
    band_z and a positive entry premium. ret is pnl_total / entry mid premium (interest excluded).
    With `end` given (the pre-holdout test) every kept position must have an `exit_date` before
    `end`: a position entered before `end` that settled or closed on or after it would carry post-`end` P&L, so the
    function raises ValueError rather than use it.
    """
    p = positions
    if "strategy" in p:
        p = p[p["strategy"] == "always"]
    p = p[p["status"] != "open"]
    if end is not None:
        if "exit_date" not in p:
            raise ValueError("positions need an exit_date to be checked against the end of the sample")
        closed = ~p["status"].eq("open").to_numpy()
        if bool((pd.isna(p["exit_date"]).to_numpy() & closed).any()):
            raise ValueError("settled or closed positions need an exit_date")
        late = pd.DatetimeIndex(p["exit_date"]).normalize() >= pd.Timestamp(end)
        early = pd.DatetimeIndex(p["entry_date"]).normalize() < pd.Timestamp(end)
        if bool((late & early & closed).any()):
            raise ValueError(f"positions settled or closed on or after {pd.Timestamp(end).date()} "
                             "cannot enter the pre-holdout skill test")
    premium = (p["entry_premium_mid"] if "entry_premium_mid" in p else
               (p["entry_mid_call"] + p["entry_mid_put"]) * p["contracts"] * MULTIPLIER)
    out = pd.DataFrame({"ticker": p["ticker"].to_numpy(),
                        "entry_date": pd.DatetimeIndex(p["entry_date"]).normalize(),
                        "premium": premium.to_numpy(dtype=float),
                        "ret": (p["pnl_total"] / premium).to_numpy(dtype=float),
                        "band_z": p["entry_band_z"].to_numpy(dtype=float)})
    if start is not None:
        out = out[out["entry_date"] >= pd.Timestamp(start)]
    if end is not None:
        out = out[out["entry_date"] < pd.Timestamp(end)]
    out = out[(out["premium"] > 0) & np.isfinite(out["ret"]) & np.isfinite(out["band_z"])]
    return out.drop(columns="premium").sort_values(["entry_date", "ticker"]).reset_index(drop=True)


def fe_slope(df: pd.DataFrame) -> float:
    """Use for the pooled slope of ret on band_z with ticker fixed effects (within-ticker demeaning)."""
    x, y = df["band_z"], df["ret"]
    xt = x - x.groupby(df["ticker"]).transform("mean")
    yt = y - y.groupby(df["ticker"]).transform("mean")
    den = float((xt ** 2).sum())
    return float((xt * yt).sum() / den) if den > 0 else float("nan")


def _iid_se(df: pd.DataFrame, slope: float) -> float:
    """Classical OLS standard error of the fixed-effects slope (independent, equal-variance errors)."""
    x, y = df["band_z"], df["ret"]
    xt = x - x.groupby(df["ticker"]).transform("mean")
    yt = y - y.groupby(df["ticker"]).transform("mean")
    dof = len(df) - df["ticker"].nunique() - 1
    den = float((xt ** 2).sum())
    if dof <= 0 or den <= 0:
        return float("nan")
    return math.sqrt(float(((yt - slope * xt) ** 2).sum()) / dof / den)


def draw_date_indices(n_dates: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Use to draw one resample of date positions: circular blocks of `block` consecutive dates,
    ceil(n / block) of them, cut to n_dates."""
    starts = rng.integers(0, n_dates, size=math.ceil(n_dates / block))
    return ((starts[:, None] + np.arange(block)[None, :]) % n_dates).ravel()[:n_dates]


def resample_positions(df: pd.DataFrame, block: int, rng: np.random.Generator) -> pd.DataFrame:
    """Use to resample whole entry dates: each drawn date brings every position entered that day.

    Returns the resampled positions with a `draw` column (the slot of the drawn date).
    """
    dates = np.sort(df["entry_date"].unique())
    groups = {d: g for d, g in df.groupby("entry_date")}
    idx = draw_date_indices(len(dates), block, rng)
    return pd.concat([groups[dates[i]].assign(draw=k) for k, i in enumerate(idx)], ignore_index=True)


def _date_stats(df: pd.DataFrame):
    """Per (entry date, ticker) sums of 1, x, y, x^2, xy: the regression needs nothing else, so a
    resample is a weighted sum of these rows."""
    d = df.assign(xx=df["band_z"] ** 2, xy=df["band_z"] * df["ret"], one=1.0)
    cols = ["one", "band_z", "ret", "xx", "xy"]
    g = d.groupby(["entry_date", "ticker"])[cols].sum()
    dates = np.sort(df["entry_date"].unique())
    tickers = sorted(df["ticker"].unique())
    mats = [g[c].unstack("ticker").reindex(index=dates, columns=tickers).fillna(0.0).to_numpy() for c in cols]
    return mats  # each (dates, tickers)


def _slopes_from_stats(weights: np.ndarray, mats) -> np.ndarray:
    n, sx, sy, sxx, sxy = (weights @ m for m in mats)  # each (draws, tickers)
    with np.errstate(divide="ignore", invalid="ignore"):
        keep = n > 0
        num = np.where(keep, sxy - sx * sy / np.where(keep, n, 1), 0.0).sum(axis=1)
        den = np.where(keep, sxx - sx ** 2 / np.where(keep, n, 1), 0.0).sum(axis=1)
        return num / den


def bootstrap_slopes(df: pd.DataFrame, n_boot: int = 2000, block: int = BLOCK, seed: int = 0) -> np.ndarray:
    """Use for the fixed-effects slope on `n_boot` date-block resamples (positions move with their date)."""
    mats = _date_stats(df)
    n_dates = mats[0].shape[0]
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    chunk = 250
    for lo in range(0, n_boot, chunk):
        hi = min(lo + chunk, n_boot)
        w = np.zeros((hi - lo, n_dates))
        for r in range(hi - lo):
            w[r] = np.bincount(draw_date_indices(n_dates, block, rng), minlength=n_dates)
        out[lo:hi] = _slopes_from_stats(w, mats)
    return out


def skill_test(df: pd.DataFrame, n_boot: int = 2000, block: int = BLOCK, seed: int = 0,
               alpha: float = 0.05, power: float = 0.8) -> dict:
    """Use for the answer-3 statistics on one regression sample (columns ticker, entry_date, ret, band_z).

    p_value is one-sided (H1: slope above zero): (1 + the number of bootstrap slopes, recentred on
    zero, at or above the observed slope) / (1 + draws). mde_slope is the smallest true slope this
    sample detects with probability `power` at one-sided level `alpha` (given the bootstrap SE).
    """
    nan = float("nan")
    if len(df) < 10 or df["entry_date"].nunique() < 3:
        return {"slope": nan, "se": nan, "p_value": nan, "n_positions": int(len(df)),
                "n_dates": int(df["entry_date"].nunique()), "n_eff": nan, "mde_slope": nan,
                "block": block, "n_boot": 0}
    slope = fe_slope(df)
    draws = bootstrap_slopes(df, n_boot, block, seed)
    draws = draws[np.isfinite(draws)]
    if not np.isfinite(slope) or len(draws) < 2:
        return {"slope": nan, "se": nan, "p_value": nan, "n_positions": int(len(df)),
                "n_dates": int(df["entry_date"].nunique()), "n_eff": nan, "mde_slope": nan,
                "block": block, "n_boot": 0}
    se = float(draws.std(ddof=1))
    p = float((1 + np.sum(draws - draws.mean() >= slope - 1e-12)) / (1 + len(draws)))
    se_iid = _iid_se(df, slope)
    n_eff = float(len(df) * (se_iid / se) ** 2) if se > 0 and np.isfinite(se_iid) else nan
    return {"slope": float(slope), "se": se, "p_value": p, "n_positions": int(len(df)),
            "n_dates": int(df["entry_date"].nunique()), "n_eff": n_eff,
            "mde_slope": float((norm.ppf(1 - alpha) + norm.ppf(power)) * se),
            "block": int(block), "n_boot": int(len(draws))}


def quintile_table(df: pd.DataFrame, q: int = 5) -> pd.DataFrame:
    """Use for the descriptive sort: mean return on premium by quintile of entry band_z (pooled)."""
    if len(df) < q:
        return pd.DataFrame(columns=["quintile", "n", "band_z_mean", "ret_mean"])
    bins = pd.qcut(df["band_z"].rank(method="first"), q, labels=False) + 1
    g = df.groupby(bins)
    return pd.DataFrame({"quintile": g.size().index.astype(int), "n": g.size().to_numpy(),
                         "band_z_mean": g["band_z"].mean().to_numpy(),
                         "ret_mean": g["ret"].mean().to_numpy()})


def _samples(positions: pd.DataFrame, start, end, tickers):
    sample = position_table(positions, start, end)
    return (("pooled", sample[sample["ticker"].isin(tickers)]), ("SPY", sample[sample["ticker"] == "SPY"]))


def quintile_tables(positions: pd.DataFrame, start=None, end=None, tickers=config.COMBINED_TICKERS
                    ) -> pd.DataFrame:
    """Use for the descriptive quintile sorts (pooled over `tickers`, and SPY alone), stacked."""
    return pd.concat([quintile_table(sub).assign(sample=label)
                      for label, sub in _samples(positions, start, end, tickers)], ignore_index=True)


def skill_tables(positions: pd.DataFrame, start=None, end=None, n_boot: int = 2000, seed: int = 0,
                 block: int = BLOCK, tickers=config.COMBINED_TICKERS):
    """Use for the full answer-3 output: (rows, quintiles) for the pooled sample and SPY alone.

    rows has one line per sample ("pooled" over `tickers` with ticker fixed effects, "SPY"
    secondary) with the skill_test fields plus `p_block_<n>` (the p-value at the sensitivity block
    lengths of config.SKILL_SENSITIVITY_BLOCKS); quintiles stacks each sample's quintile sort.
    """
    rows = []
    for label, sub in _samples(positions, start, end, tickers):
        row = {"sample": label, **skill_test(sub, n_boot, block, seed)}
        for b in config.SKILL_SENSITIVITY_BLOCKS:  # sensitivity only; the pass/fail block is `block`
            row[f"p_block_{b}"] = skill_test(sub, n_boot, b, seed)["p_value"]
        rows.append(row)
    return pd.DataFrame(rows), quintile_tables(positions, start, end, tickers)
