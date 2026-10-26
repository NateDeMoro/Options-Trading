"""Does the signal pick better trades? Return on premium regressed on the entry-day signal.

Open when changing the primary hypothesis test (answer 3 in the README), its bootstrap, or the
quintile sort. The sample is always-sell's own positions (bid/ask fills, base costs), so it is
free of the filter's time-in-market: each position's return on premium is its P&L (options,
hedge and costs, no interest) over its entry straddle mid premium, regressed on the entry-day
band_z with ticker fixed effects, pooled across tickers. The primary slope is weighted: each ticker's
positions get weight 1 / (variance of that ticker's return on premium in the sample), so a noisy
ticker does not dominate the pooled slope (dispersion only, never the signal-return relationship;
the unweighted slope is reported as `slope_unweighted`). The weights are recomputed inside every
bootstrap resample, so the estimation of the weights is part of the sampling variation. Inference is a moving-block bootstrap
over entry dates: blocks of `BLOCK` (63) consecutive entry dates, and every position entered on a
drawn date moves with it, so same-day trades across tickers stay paired. The one-sided p-value
tests a positive slope (pass rule: p < 0.05 at both the 63- and 126-date blocks, see `passes`); the bootstrap SE gives the effective number of independent
observations (N x (iid SE / bootstrap SE)^2) and the minimum detectable slope. The SE, effective n
and minimum detectable slope are approximate (the bootstrap SE runs about 6-16% small in heavy
tails); the p-value is the quantity pre-registered.
"""
import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from vrp import config

BLOCK = config.SKILL_BLOCK  # pre-registered block (entry dates); pass needs it and 126, 21 is sensitivity only
MULTIPLIER = config.CONTRACT_MULTIPLIER
MIN_DATES = 3  # a ticker needs this many distinct drawn dates in a resample to carry weight
REL_FLOOR = 1e-10  # variance (and x-variation) below this share of the mean square is roundoff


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


def ticker_weights(df: pd.DataFrame) -> pd.Series:
    """Use for the inverse-variance weight of each ticker: 1 / sample variance of its return on
    premium (ddof 1), estimated from that ticker's own positions in `df`. Uses dispersion only;
    a ticker with fewer than two positions or zero variance gets weight 0 (dropped)."""
    var = df.groupby("ticker")["ret"].var(ddof=1)
    w = 1.0 / var.where(var > 0)
    return w.fillna(0.0)


def _within(df: pd.DataFrame):
    """Use to demean band_z and ret within each ticker (the fixed-effects transform); returns (x, y)."""
    x, y = df["band_z"], df["ret"]
    return (x - x.groupby(df["ticker"]).transform("mean"), y - y.groupby(df["ticker"]).transform("mean"))


def fe_slope(df: pd.DataFrame, weighted: bool = False) -> float:
    """Use for the pooled slope of ret on band_z with ticker fixed effects (within-ticker demeaning).

    weighted=True is the pre-registered weighted fixed-effects slope: each position carries its
    ticker's inverse-variance weight (ticker_weights of `df` itself). Weights are constant within a
    ticker, so this equals dummy-variable weighted least squares."""
    xt, yt = _within(df)
    w = df["ticker"].map(ticker_weights(df)).to_numpy() if weighted else np.ones(len(df))
    den = float((w * xt.to_numpy() ** 2).sum())
    return float((w * xt.to_numpy() * yt.to_numpy()).sum() / den) if den > 0 else float("nan")


def _iid_se(df: pd.DataFrame, slope: float, weighted: bool = False) -> float:
    """Classical (weighted) least-squares standard error of the fixed-effects slope (independent errors)."""
    xt, yt = _within(df)
    w = df["ticker"].map(ticker_weights(df)).to_numpy() if weighted else np.ones(len(df))
    keep = w > 0
    dof = int(keep.sum()) - df.loc[keep, "ticker"].nunique() - 1
    den = float((w * xt.to_numpy() ** 2).sum())
    if dof <= 0 or den <= 0:
        return float("nan")
    resid = yt.to_numpy() - slope * xt.to_numpy()
    return math.sqrt(float((w * resid ** 2).sum()) / dof / den)


def passes(p_value: float, p_block_126: float, alpha: float = config.SKILL_ALPHA):
    """Use for the pre-registered pass rule: one-sided p below `alpha` at BOTH the 63-date block
    (`p_value`) and the 126-date block. None when either p-value is undefined (the 21-date block
    is a sensitivity and never enters)."""
    if not (np.isfinite(p_value) and np.isfinite(p_block_126)):
        return None
    return bool(p_value < alpha and p_block_126 < alpha)


def passes_row(row, alpha: float = config.SKILL_ALPHA):
    """Use for the pass rule on a skill_tables row, with the blocks taken from config.SKILL_PASS_BLOCKS
    (the primary block's p-value is `p_value`, the others `p_block_<n>`). None if any is undefined,
    including a block as long as the sample."""
    ps = [row["p_value"] if b == BLOCK else row[f"p_block_{b}"] for b in config.SKILL_PASS_BLOCKS]
    if not all(np.isfinite(p) for p in ps):
        return None
    return bool(all(p < alpha for p in ps))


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
    resample is a weighted sum of these rows (yy gives each resample's ticker variances)."""
    d = df.assign(xx=df["band_z"] ** 2, xy=df["band_z"] * df["ret"], yy=df["ret"] ** 2, one=1.0)
    cols = ["one", "band_z", "ret", "xx", "xy", "yy"]
    g = d.groupby(["entry_date", "ticker"])[cols].sum()
    dates = np.sort(df["entry_date"].unique())
    tickers = sorted(df["ticker"].unique())
    mats = [g[c].unstack("ticker").reindex(index=dates, columns=tickers).fillna(0.0).to_numpy() for c in cols]
    return mats  # each (dates, tickers)


def _slopes_from_stats(weights: np.ndarray, mats, weighted: bool = True) -> np.ndarray:
    """Use for the fixed-effects slope of each resample (rows of `weights`: how often each date is
    drawn). Variances and x-variation below REL_FLOOR of the mean square are treated as zero (roundoff
    on repeated or identical draws would otherwise become a weight near 1e16), and a ticker with fewer
    than MIN_DATES distinct drawn dates carries no weight."""
    n, sx, sy, sxx, sxy, syy = (weights @ m for m in mats)  # each (draws, tickers)
    distinct = (weights > 0).astype(float) @ (mats[0] > 0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        keep = (n > 0) & (distinct >= MIN_DATES)
        nn = np.where(keep, n, 1)
        num = np.where(keep, sxy - sx * sy / nn, 0.0)
        den = np.where(keep, sxx - sx ** 2 / nn, 0.0)
        den_ok = den > REL_FLOOR * np.where(keep, sxx, 0.0)
        num, den = np.where(den_ok, num, 0.0), np.where(den_ok, den, 0.0)
        if weighted:  # inverse variance of each ticker's returns in THIS resample
            var = (syy - sy ** 2 / nn) / np.where(n > 1, n - 1, 1)
            var_ok = keep & (n > 1) & (var > REL_FLOOR * syy / nn) & (var > 0)
            w = np.where(var_ok, 1.0 / np.where(var_ok, var, 1), 0.0)
            num, den = num * w, den * w
        return num.sum(axis=1) / den.sum(axis=1)


def bootstrap_slopes(df: pd.DataFrame, n_boot: int = 2000, block: int = BLOCK, seed: int = 0,
                     weighted: bool = True) -> np.ndarray:
    """Use for the fixed-effects slope on `n_boot` date-block resamples (positions move with their
    date). With weighted=True the ticker weights are recomputed inside each resample."""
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
        out[lo:hi] = _slopes_from_stats(w, mats, weighted)
    return out


def skill_test(df: pd.DataFrame, n_boot: int = 2000, block: int = BLOCK, seed: int = 0,
               alpha: float = 0.05, power: float = 0.8, weighted: bool = True) -> dict:
    """Use for the answer-3 statistics on one regression sample (columns ticker, entry_date, ret, band_z).

    p_value is one-sided (H1: slope above zero): (1 + the number of bootstrap slopes, recentred on
    zero, at or above the observed slope) / (1 + draws). mde_slope is the smallest true slope this
    sample detects with probability `power` at one-sided level `alpha` (given the bootstrap SE;
    approximate, as are se and n_eff). The slope is the inverse-variance weighted fixed-effects
    slope (weighted=True, pre-registered; weights re-estimated in each resample); slope_unweighted
    is the plain fixed-effects slope, for reference.
    """
    nan = float("nan")

    def undefined(too_long=False):
        return {"slope": nan, "se": nan, "p_value": nan, "n_positions": int(len(df)),
                "n_dates": int(df["entry_date"].nunique()), "n_eff": nan, "mde_slope": nan,
                "slope_unweighted": nan, "block": block, "n_boot": 0, "block_too_long": too_long}

    if len(df) < 10 or df["entry_date"].nunique() < 3:
        return undefined()
    if block >= df["entry_date"].nunique():  # every resample would be a rotation: se 0, p 1
        return undefined(True)
    slope = fe_slope(df, weighted)
    draws = bootstrap_slopes(df, n_boot, block, seed, weighted)
    draws = draws[np.isfinite(draws)]
    if not np.isfinite(slope) or len(draws) < 2:
        return undefined()
    se = float(draws.std(ddof=1))
    p = float((1 + np.sum(draws - draws.mean() >= slope - 1e-12)) / (1 + len(draws)))
    se_iid = _iid_se(df, slope, weighted)
    n_eff = float(len(df) * (se_iid / se) ** 2) if se > 0 and np.isfinite(se_iid) else nan
    return {"slope": float(slope), "se": se, "p_value": p, "n_positions": int(len(df)),
            "n_dates": int(df["entry_date"].nunique()), "n_eff": n_eff,
            "mde_slope": float((norm.ppf(1 - alpha) + norm.ppf(power)) * se),
            "slope_unweighted": float(fe_slope(df)), "block": int(block), "n_boot": int(len(draws)),
            "block_too_long": False}


def quintile_table(df: pd.DataFrame, q: int = 5) -> pd.DataFrame:
    """Use for the descriptive sort: mean return on premium by quintile of entry band_z, ranked
    within each ticker (so ticker level differences in band_z cannot look like a slope) and then
    pooled. band_z_mean is the mean raw band_z in the quintile."""
    if len(df) < q:
        return pd.DataFrame(columns=["quintile", "n", "band_z_mean", "ret_mean"])
    ranks = df.groupby("ticker")["band_z"].rank(method="first")
    size = df.groupby("ticker")["band_z"].transform("size")
    quint = np.minimum(np.floor((ranks - 1) * q / size).astype(int) + 1, q)
    g = df.groupby(quint)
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

    rows has one line per sample ("pooled" over `tickers` with the weighted ticker fixed effects, "SPY"
    secondary) with the skill_test fields plus `p_block_<n>` (the p-value at the sensitivity block
    lengths of config.SKILL_SENSITIVITY_BLOCKS); quintiles stacks each sample's quintile sort.
    """
    rows = []
    for label, sub in _samples(positions, start, end, tickers):
        row = {"sample": label, **skill_test(sub, n_boot, block, seed)}
        for b in config.SKILL_SENSITIVITY_BLOCKS:  # sensitivity only; the pass/fail block is `block`
            other = skill_test(sub, n_boot, b, seed)
            row[f"p_block_{b}"] = other["p_value"]
            row["block_too_long"] = bool(row["block_too_long"] or other["block_too_long"])
        rows.append(row)
    return pd.DataFrame(rows), quintile_tables(positions, start, end, tickers)
