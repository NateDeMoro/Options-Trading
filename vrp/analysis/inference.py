"""Statistical tests: stationary block bootstrap of the Sharpe difference and the deflated Sharpe.

Open when changing the significance tests behind the primary hypothesis. The bootstrap resamples
the same dates for both strategies (paired), so the difference keeps their dependence. The
deflated Sharpe (Bailey and Lopez de Prado) discounts the best of N tried variants and is applied
to the filtered strategy's own daily excess-return Sharpe; it works on per-period (daily) Sharpe
ratios, not annualized ones. The bootstrap, not the deflated Sharpe, tests filtered against always.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from vrp import config
from vrp.analysis import metrics as metrics_mod
from vrp.analysis import robustness
from vrp.analysis.metrics import sharpe

EULER_GAMMA = 0.5772156649015329


def optimal_block_length(x, max_lag: int | None = None) -> float:
    """Use for the mean block length of the stationary bootstrap (Politis-White 2004, with the
    Patton-Politis-White 2009 correction).

    Steps: pick the lag window M = 2 m, where m is the smallest lag after which K_N = max(5,
    ceil(log10 n)) consecutive autocorrelations all stay inside +/- 2 sqrt(log10(n) / n) (m is
    capped at ceil(sqrt n) + K_N); weight autocovariances with the flat-top trapezoid window
    to get G = sum lam(k/M)|k| R(k) and g0 = sum lam(k/M) R(k) over |k| <= M; then
    b = (2 G^2 / D)^(1/3) n^(1/3) with D = 2 g0^2. Floored at 1 and capped at
    ceil(min(3 sqrt n, n / 3)). `max_lag` overrides M.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return 1.0
    x = x - x.mean()
    k_n = max(5, int(math.ceil(math.log10(n))))
    m_cap = min(int(math.ceil(math.sqrt(n))) + k_n, n - 1)
    acov = np.array([np.dot(x[: n - k], x[k:]) / n for k in range(m_cap + 1)])
    if acov[0] <= 0:
        return 1.0
    if max_lag is None:
        rho = np.abs(acov[1:] / acov[0])
        quiet = rho < 2.0 * math.sqrt(math.log10(n) / n)
        m_hat = m_cap  # no quiet stretch found: use the cap
        for m in range(0, m_cap - k_n + 1):
            if quiet[m: m + k_n].all():
                m_hat = m
                break
        big_m = min(2 * max(m_hat, 1), m_cap)
    else:
        big_m = min(int(max_lag), m_cap)
    k = np.arange(1, big_m + 1)
    s = k / big_m
    lam = np.where(s <= 0.5, 1.0, 2.0 * (1.0 - s))  # flat-top (trapezoid) lag window
    g0 = acov[0] + 2.0 * np.sum(lam * acov[1: big_m + 1])
    big_g = 2.0 * np.sum(lam * k * acov[1: big_m + 1])
    d = 2.0 * g0 ** 2
    if d <= 0 or not np.isfinite(d):
        return 1.0
    b = (2.0 * big_g ** 2 / d) ** (1 / 3) * n ** (1 / 3)
    b_max = math.ceil(min(3.0 * math.sqrt(n), n / 3.0))
    return float(min(max(b, 1.0), b_max))


def stationary_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Use to draw one stationary-bootstrap index path of length n (geometric blocks, wrapping)."""
    p = 1.0 / max(mean_block, 1.0)
    restart = rng.random(n) < p
    restart[0] = True
    starts = rng.integers(0, n, size=n)
    idx = np.empty(n, dtype=np.int64)
    cur = 0
    for i in range(n):
        cur = starts[i] if restart[i] else (cur + 1) % n
        idx[i] = cur
    return idx


def bootstrap_sharpe_diff(a: pd.Series, b: pd.Series, n_boot: int = 2000, block: float | None = None,
                          seed: int = 0, alpha: float = 0.05) -> dict:
    """Use to test Sharpe(a) - Sharpe(b) (annualized) with a paired stationary block bootstrap.

    p_value is one-sided (H1: the difference is above zero): (1 + the number of bootstrap
    differences, recentred on zero, at or above the observed difference) / (1 + draws), so it is
    never exactly zero. ci_low / ci_high are the two-sided (1 - alpha) percentile interval;
    ci_low_1s is the one-sided lower (1 - alpha) bound matching the one-sided p-value (p_value
    below alpha roughly when ci_low_1s is above zero). The block length defaults to the automatic
    choice on the return difference.
    """
    df = pd.concat([a, b], axis=1, join="inner").dropna()
    x, y = df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy()
    n = len(x)
    diff = sharpe(pd.Series(x)) - sharpe(pd.Series(y))
    blk = block or optimal_block_length(x - y)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        ix = stationary_indices(n, blk, rng)
        draws[i] = sharpe(pd.Series(x[ix])) - sharpe(pd.Series(y[ix]))
    draws = draws[np.isfinite(draws)]
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    lo_1s = np.quantile(draws, alpha)
    centred = draws - draws.mean()
    p_value = (1 + np.sum(centred >= diff - 1e-12)) / (1 + len(draws))
    return {"diff": float(diff), "ci_low": float(lo), "ci_high": float(hi),
            "ci_low_1s": float(lo_1s),
            "p_value": float(p_value), "block_length": float(blk),
            "n_obs": int(n), "n_boot": int(len(draws))}


def expected_max_sharpe(n_trials: int, var_trials: float) -> float:
    """Use for the Sharpe the best of `n_trials` unskilled variants is expected to show (per period)."""
    if n_trials <= 1 or var_trials <= 0:
        return 0.0
    g = EULER_GAMMA
    return float(math.sqrt(var_trials) * ((1 - g) * norm.ppf(1 - 1 / n_trials)
                                           + g * norm.ppf(1 - 1 / (n_trials * math.e))))


def deflated_sharpe(sr: float, n_trials: int, var_trials: float, n_obs: int, skew: float,
                    kurt: float) -> float:
    """Use for the probability that the true Sharpe exceeds the best-of-N benchmark.

    sr: per-period Sharpe of the selected variant; var_trials: variance of per-period Sharpe
    ratios across the N registry variants; kurt: raw (not excess) kurtosis.
    """
    sr0 = expected_max_sharpe(n_trials, var_trials)
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    if n_obs < 2 or denom <= 0:
        return float("nan")
    z = (sr - sr0) * math.sqrt(n_obs - 1) / math.sqrt(denom)
    return float(norm.cdf(z))


def deflated_from_series(returns: pd.Series, n_trials: int, var_trials: float) -> dict:
    """Use to deflate a selected variant's own Sharpe from its daily excess-return series
    (annualized reported).

    Pass the filtered strategy's returns, with n_trials and var_trials from the registry's filtered
    daily Sharpe ratios. (The filtered-minus-always series is the skipped trades, not the
    strategy; the paired bootstrap tests the difference against always-sell.)
    """
    r = returns.dropna()
    sd = r.std(ddof=1)
    sr = float(r.mean() / sd) if sd > 0 else float("nan")
    dsr = deflated_sharpe(sr, n_trials, var_trials, len(r), float(r.skew()),
                          float(r.kurt()) + 3.0) if np.isfinite(sr) else float("nan")
    return {"sr_daily": sr, "sr_annual": sr * math.sqrt(config.TRADING_DAYS) if np.isfinite(sr) else sr,
            "n_trials": int(n_trials), "sr0_daily": expected_max_sharpe(n_trials, var_trials),
            "dsr": dsr}


def evaluate_holdout(freeze_path, registry_path, run_fn, result_path, n_boot: int = 2000,
                     seed: int = 0) -> dict:
    """Use once, after choices are frozen, to evaluate the frozen spec on dates >= HOLDOUT_START.

    run_fn(spec) must return the daily frame (all strategies, tickers and COMBINED) covering the
    holdout. Refuses without a freeze record, if the registry changed after freezing, or if a
    result already exists. Writes the result JSON and returns it.
    """
    freeze_path, result_path = Path(freeze_path), Path(result_path)
    if not freeze_path.exists():
        raise robustness.HoldoutError(f"no freeze record at {freeze_path}; freeze the choices first")
    if result_path.exists():
        raise robustness.HoldoutError(f"holdout already evaluated ({result_path}); it runs once")
    rec = json.loads(freeze_path.read_text())
    reg = robustness.Registry(registry_path)
    if reg.digest() != rec["registry_digest"]:
        raise robustness.HoldoutError("variant registry changed after freezing; the holdout is void")
    spec = robustness.Spec(**rec["spec"])
    daily = run_fn(spec)
    daily = daily[daily["date"] >= pd.Timestamp(config.HOLDOUT_START)]
    if daily.empty:
        raise robustness.HoldoutError("run_fn returned no rows on or after HOLDOUT_START")
    f = robustness.returns(daily, "filtered")
    a = robustness.returns(daily, "always")
    boot = bootstrap_sharpe_diff(f, a, n_boot=n_boot, seed=seed)
    cap = metrics_mod.capital_for("COMBINED")
    res = {
        "spec": rec["spec"], "n_variants": rec["n_variants"],
        "start": str(daily["date"].min().date()), "end": str(daily["date"].max().date()),
        "sharpe_filtered": sharpe(f), "sharpe_always": sharpe(a), **boot,
        "filtered": metrics_mod.summarize(daily[(daily["strategy"] == "filtered")
                                                & (daily["ticker"] == "COMBINED")], cap),
        "always": metrics_mod.summarize(daily[(daily["strategy"] == "always")
                                              & (daily["ticker"] == "COMBINED")], cap),
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(result_path.with_suffix(".daily.parquet"))  # first: the result file marks "done"
    result_path.write_text(json.dumps(res, indent=1, sort_keys=True, default=float))
    return res
