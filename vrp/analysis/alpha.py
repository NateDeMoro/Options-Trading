"""Does the filter add value beyond being short volatility? Alpha of the filtered strategy over always-sell.

Open when changing the primary filter test (README "Hypothesis"), its bootstrap, or the alpha
ranks. The filtered strategy's daily excess returns r_f are regressed on always-sell's daily excess
returns r_a over the same dates: r_f = alpha + beta * r_a + e. Beta absorbs the filter's time in the
market (it holds far fewer positions than always-sell), so alpha measures what the filter adds
beyond selling volatility part-time. Inference is a circular fixed-block bootstrap that resamples
(r_f, r_a) day PAIRS jointly, recentred on zero, one-sided for alpha > 0 with the +1 correction.
Pass rule (pre-registered, same as the skill test): p < 0.05 at BOTH the 63- and 126-day blocks
(`config.ALPHA_PASS_BLOCKS`); 21 days is a reported sensitivity only. A block as long as the sample
makes every resample a rotation (se 0, p 1), so it returns NaN and a `block_too_long` flag instead.
Also reported: annualized alpha (x252), beta, the bootstrap SE and a Newey-West HAC SE as a
cross-check (both approximate), the residual information ratio, and the alpha's rank among the
common-shift baseline draws (each regressed on always-sell the same way).
"""
import math

import numpy as np
import pandas as pd

from vrp import config
from vrp.analysis import robustness, skill

ANN = config.TRADING_DAYS


def ols(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Use for (alpha, beta) of y = alpha + beta * x by least squares (daily units)."""
    xc = x - x.mean()
    den = float((xc ** 2).sum())
    beta = float((xc * (y - y.mean())).sum() / den) if den > 0 else float("nan")
    return float(y.mean() - beta * x.mean()), beta


def hac_se_alpha(y: np.ndarray, x: np.ndarray, lags: int | None = None) -> float:
    """Use for the Newey-West (Bartlett kernel) standard error of alpha, daily units; `lags` defaults
    to floor(4 (n/100)^(2/9))."""
    n = len(y)
    a, b = ols(y, x)
    e = y - a - b * x
    X = np.column_stack([np.ones(n), x])
    L = int(4 * (n / 100) ** (2 / 9)) if lags is None else lags
    s = X * e[:, None]
    S = s.T @ s / n
    for l in range(1, L + 1):
        g = s[l:].T @ s[:-l] / n
        S += (1 - l / (L + 1)) * (g + g.T)
    bread = np.linalg.inv(X.T @ X / n)
    return float(math.sqrt((bread @ S @ bread)[0, 0] / n))


def bootstrap_alphas(y: np.ndarray, x: np.ndarray, n_boot: int = 2000, block: int = config.ALPHA_BLOCK,
                     seed: int = 0) -> np.ndarray:
    """Use for alpha on `n_boot` resamples of (y, x) day pairs in circular fixed blocks of `block`
    days (pairs stay together; the same indices draw both series)."""
    n = len(y)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    chunk = 250
    for lo in range(0, n_boot, chunk):
        hi = min(lo + chunk, n_boot)
        idx = np.stack([skill.draw_date_indices(n, block, rng) for _ in range(hi - lo)])
        yy, xx = y[idx], x[idx]
        xc = xx - xx.mean(axis=1, keepdims=True)
        den = (xc ** 2).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            beta = (xc * (yy - yy.mean(axis=1, keepdims=True))).sum(axis=1) / den
        out[lo:hi] = yy.mean(axis=1) - beta * xx.mean(axis=1)
    return out


def _aligned(f: pd.Series, a: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Use for two date-indexed series as (y, x) arrays over their common dates, sorted, NaNs dropped."""
    d = pd.concat([f.rename("f"), a.rename("a")], axis=1).dropna().sort_index()
    return d["f"].to_numpy(dtype=float), d["a"].to_numpy(dtype=float)


def alpha_test(f: pd.Series, a: pd.Series, n_boot: int = 2000, block: int = config.ALPHA_BLOCK,
               seed: int = 0) -> dict:
    """Use for one alpha regression at one block length: dict with alpha_ann, beta, se (bootstrap,
    annualized, approximate), se_hac (annualized), p_value (one-sided, alpha > 0), ir (annualized
    residual information ratio), n_obs, n_boot, block, block_too_long."""
    nan = float("nan")
    y, x = _aligned(f, a)
    n = len(y)
    res = {"alpha_ann": nan, "beta": nan, "se": nan, "se_hac": nan, "p_value": nan, "ir": nan,
           "n_obs": n, "n_boot": 0, "block": int(block), "block_too_long": False}
    if n < 10 or x.std() == 0:
        return res
    a_hat, b_hat = ols(y, x)
    sd = float((y - a_hat - b_hat * x).std(ddof=2))
    res.update(alpha_ann=a_hat * ANN, beta=b_hat, ir=a_hat / sd * math.sqrt(ANN) if sd > 0 else nan,
               se_hac=hac_se_alpha(y, x) * ANN)
    if block >= n:  # every resample is a rotation of the sample
        res["block_too_long"] = True
        return res
    draws = bootstrap_alphas(y, x, n_boot, block, seed)
    draws = draws[np.isfinite(draws)]
    if len(draws) < 2:
        return res
    res.update(se=float(draws.std(ddof=1)) * ANN, n_boot=int(len(draws)),
               p_value=float((1 + np.sum(draws - draws.mean() >= a_hat - 1e-12)) / (1 + len(draws))))
    return res


def passes(p_by_block: dict, alpha: float = config.SKILL_ALPHA):
    """Use for the pre-registered pass rule: one-sided p below `alpha` at EVERY block in
    config.ALPHA_PASS_BLOCKS ({block: p}). None when any is undefined; the sensitivity blocks never
    enter."""
    ps = [p_by_block.get(b, float("nan")) for b in config.ALPHA_PASS_BLOCKS]
    if not all(np.isfinite(p) for p in ps):
        return None
    return bool(all(p < alpha for p in ps))


def alpha_result(f: pd.Series, a: pd.Series, n_boot: int = 2000, seed: int = 0) -> dict:
    """Use for the full alpha output of one pair of series: the ALPHA_BLOCK test plus
    `p_block_<b>` for every other pass or sensitivity block, `passes` (both pass blocks) and
    `block_too_long` (any block as long as the sample)."""
    res = alpha_test(f, a, n_boot, config.ALPHA_BLOCK, seed)
    ps = {config.ALPHA_BLOCK: res["p_value"]}
    for b in sorted(set(config.ALPHA_PASS_BLOCKS) | set(config.ALPHA_SENSITIVITY_BLOCKS)):
        if b != config.ALPHA_BLOCK:
            other = alpha_test(f, a, n_boot, b, seed)
            ps[b] = res[f"p_block_{b}"] = other["p_value"]
            res["block_too_long"] = bool(res["block_too_long"] or other["block_too_long"])
    res["passes"] = passes(ps)
    return res


def alpha_results(daily: pd.DataFrame, n_boot: int = 2000, seed: int = 0,
                  tickers=config.TICKERS) -> dict:
    """Use for everything the alpha test reports from a daily frame: `primary` (COMBINED),
    `tickers` ({ticker: result} for each ticker with filtered and always rows, SPY included) and
    `rank` (share of common-shift baseline draws whose alpha is at or above the filter's, +1
    corrected, with n_random; None without draws)."""
    f, a = robustness.returns(daily, "filtered"), robustness.returns(daily, "always")
    out = {"primary": alpha_result(f, a, n_boot, seed), "tickers": {}, "rank": None}
    for t in tickers:
        ft, at = robustness.returns(daily, "filtered", t), robustness.returns(daily, "always", t)
        if len(ft) and len(at):
            out["tickers"][t] = alpha_result(ft, at, n_boot, seed)
    rnd = daily[(daily["strategy"] == "random_common") & (daily["ticker"] == "COMBINED")]
    fa = out["primary"]["alpha_ann"]
    if len(rnd) and np.isfinite(fa):
        pairs = (_aligned(g.set_index("date")["ret_excess"], a) for _, g in rnd.groupby("params"))
        al = np.array([ols(y, x)[0] * ANN if len(y) >= 10 else float("nan") for y, x in pairs])
        al = al[np.isfinite(al)]
        if len(al):
            out["rank"] = {"rank_share": float((1 + (al >= fa).sum()) / (1 + len(al))), "n_random": int(len(al))}
    return out
