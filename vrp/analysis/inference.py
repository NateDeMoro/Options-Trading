"""Statistical tests: studentized block bootstrap of Sharpe ratios and the deflated Sharpe.

Open when changing the significance tests behind the pre-registered hypothesis (answers 1-2 and
the filtered-minus-always comparison; the skill regression, answer 3, is in skill.py). The
bootstrap is the studentized stationary block bootstrap of Ledoit and Wolf (2008); the
difference version resamples the same dates for both strategies (paired). The deflated Sharpe
(Bailey and Lopez de Prado) discounts the best of N tried signal x threshold variants and is
applied to the filtered strategy's own daily excess-return Sharpe, with the bootstrap's effective
sample size in place of the day count; it works on per-period (daily) Sharpe ratios.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from vrp import config
from vrp.analysis import metrics as metrics_mod
from vrp.analysis import alpha as alpha_mod
from vrp.analysis import robustness, skill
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


HAC_MAX_LAGS = 25  # cap on the Bartlett lags of the studentizing standard error


def _sharpe_se(x: np.ndarray, y: np.ndarray | None = None, lags: int = 0) -> float:
    """Use for the delta-method standard error of annualized Sharpe(x) - Sharpe(y) (Sharpe(x) alone
    when y is None), from a Bartlett-weighted HAC covariance of the (mean, mean of squares)
    moments (Ledoit and Wolf 2008). lags = 0 gives the independent-observations standard error."""
    cols, grad = [], []
    for z, sign in ((x, 1.0), (y, -1.0)):
        if z is None:
            continue
        mu, g2 = float(z.mean()), float((z * z).mean())
        var = g2 - mu * mu
        if var <= 1e-18:
            return 0.0
        cols += [z, z * z]
        grad += [sign * g2 / var ** 1.5, -sign * mu / (2 * var ** 1.5)]
    u = np.column_stack(cols)
    u = u - u.mean(axis=0)
    n = len(u)
    sigma = u.T @ u / n
    for k in range(1, min(lags, n - 1) + 1):
        g = u[k:].T @ u[:-k] / n
        sigma = sigma + (1 - k / (lags + 1)) * (g + g.T)
    g = np.asarray(grad) * math.sqrt(config.TRADING_DAYS)
    return float(math.sqrt(max(g @ sigma @ g / n, 0.0)))


def bootstrap_sharpe(a: pd.Series, b: pd.Series | None = None, n_boot: int = 2000,
                     block: float | None = None, seed: int = 0, alpha: float = 0.05) -> dict:
    """Use to test annualized Sharpe(a) - Sharpe(b), or Sharpe(a) against zero when b is None, with a
    studentized stationary block bootstrap (Ledoit and Wolf 2008): each draw's statistic is
    centred on the observed one and divided by that draw's own HAC standard error, which keeps the
    test honest on fat-tailed, autocorrelated returns where the plain percentile bootstrap is
    over-confident. Both series are resampled on the same dates (paired).

    p_value is one-sided (H1: the statistic is above zero): (1 + the number of studentized draws at
    or above the observed t) / (1 + draws), never exactly zero. ci_low / ci_high are the two-sided
    (1 - alpha) studentized interval; ci_low_1s is the one-sided lower (1 - alpha) bound matching
    the one-sided p-value. `se` is the bootstrap standard deviation of the statistic, `se_hac` the
    analytic standard error, and `n_eff` the effective sample size, n x (independent-observations
    SE / bootstrap SE)^2. The block length defaults to the automatic choice on the return
    series (or the difference).
    """
    if b is None:
        x, y = pd.Series(a).dropna().to_numpy(), None
        stat = lambda xs, ys: sharpe(pd.Series(xs))
    else:
        df = pd.concat([a, b], axis=1, join="inner").dropna()
        x, y = df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy()
        stat = lambda xs, ys: sharpe(pd.Series(xs)) - sharpe(pd.Series(ys))
    n = len(x)
    stat_obs = stat(x, y)
    blk = block or optimal_block_length(x if y is None else x - y)
    lags = int(min(max(round(blk), 1), HAC_MAX_LAGS, max(n // 10, 1)))
    se_hat = _sharpe_se(x, y, lags)
    t_obs = stat_obs / se_hat if se_hat > 1e-15 and np.isfinite(stat_obs) else 0.0
    rng = np.random.default_rng(seed)
    d_b, t_b = [], []
    for _ in range(n_boot):
        ix = stationary_indices(n, blk, rng)
        d = stat(x[ix], None if y is None else y[ix])
        if not np.isfinite(d):
            continue
        se = _sharpe_se(x[ix], None if y is None else y[ix], lags)
        d_b.append(d)
        t_b.append((d - stat_obs) / se if se > 1e-15 else 0.0)
    d_b, t_b = np.asarray(d_b), np.asarray(t_b)
    q_lo, q_hi = np.quantile(t_b, [alpha / 2, 1 - alpha / 2])
    q_1s = np.quantile(t_b, 1 - alpha)
    boot_se = float(d_b.std(ddof=1)) if len(d_b) > 1 else float("nan")
    se_iid = _sharpe_se(x, y, 0)
    n_eff = float(n * (se_iid / boot_se) ** 2) if boot_se > 1e-15 and se_iid > 0 else float("nan")
    return {"diff": float(stat_obs), "ci_low": float(stat_obs - q_hi * se_hat),
            "ci_high": float(stat_obs - q_lo * se_hat), "ci_low_1s": float(stat_obs - q_1s * se_hat),
            "p_value": float((1 + np.sum(t_b >= t_obs - 1e-12)) / (1 + len(t_b))),
            "se": boot_se, "se_hac": float(se_hat), "n_eff": n_eff,
            "block_length": float(blk), "n_obs": int(n), "n_boot": int(len(d_b))}


def bootstrap_sharpe_diff(a: pd.Series, b: pd.Series, n_boot: int = 2000, block: float | None = None,
                          seed: int = 0, alpha: float = 0.05) -> dict:
    """Use to test Sharpe(a) - Sharpe(b) with the paired studentized block bootstrap (bootstrap_sharpe)."""
    return bootstrap_sharpe(a, b, n_boot, block, seed, alpha)


def bootstrap_sharpe_vs_zero(a: pd.Series, n_boot: int = 2000, block: float | None = None,
                             seed: int = 0, alpha: float = 0.05) -> dict:
    """Use to test annualized Sharpe(a) > 0 (does the strategy beat T-bills): bootstrap_sharpe with
    no comparison series. `diff` is the Sharpe itself."""
    return bootstrap_sharpe(a, None, n_boot, block, seed, alpha)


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


def deflated_from_series(returns: pd.Series, n_trials: int, var_trials: float,
                         n_eff: float | None = None) -> dict:
    """Use to deflate a selected variant's own Sharpe from its daily excess-return series
    (annualized reported).

    Pass the filtered strategy's returns, with n_trials (signal x threshold variants only) and
    var_trials from the registry's filtered daily Sharpe ratios. `n_eff` is the effective sample
    size (from the studentized bootstrap): it replaces the raw day count, which overstates the
    information in autocorrelated returns. (The filtered-minus-always series is the skipped
    trades, not the strategy.)
    """
    r = returns.dropna()
    sd = r.std(ddof=1)
    sr = float(r.mean() / sd) if sd > 0 else float("nan")
    n_obs = float(n_eff) if n_eff is not None and np.isfinite(n_eff) else float(len(r))
    n_obs = min(n_obs, float(len(r)))  # never more information than days
    dsr = deflated_sharpe(sr, n_trials, var_trials, n_obs, float(r.skew()),
                          float(r.kurt()) + 3.0) if np.isfinite(sr) else float("nan")
    return {"sr_daily": sr, "sr_annual": sr * math.sqrt(config.TRADING_DAYS) if np.isfinite(sr) else sr,
            "n_trials": int(n_trials), "sr0_daily": expected_max_sharpe(n_trials, var_trials),
            "dsr_n_obs": n_obs, "dsr": dsr}


STANDALONE_KEYS = ("n_days", "total_return", "ann_return", "sharpe", "max_drawdown", "cvar_5", "mean_open")


def standalone_filtered(daily: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Use for the headline "is the filtered strategy good on its own?": the filtered COMBINED
    portfolio's total P&L (`total_pnl`), annualized excess return (`ann_return`), Sharpe of daily
    excess returns with its one-sided studentized-bootstrap test against zero (`sharpe_test`),
    max drawdown, CVaR and mean open positions. Level metrics are at actual exposure."""
    g = daily[(daily["strategy"] == "filtered") & (daily["ticker"] == "COMBINED")]
    m = metrics_mod.summarize(g, metrics_mod.capital_for("COMBINED"))
    return {"total_pnl": float(g["pnl_total"].sum()) if "pnl_total" in g else float("nan"),
            **{k: m[k] for k in STANDALONE_KEYS},
            "sharpe_test": bootstrap_sharpe_vs_zero(robustness.returns(daily, "filtered"),
                                                    n_boot=n_boot, seed=seed)}


def evaluate_holdout(freeze_path, registry_path, run_fn, result_path, n_boot: int = 2000,
                     seed: int = 0, positions_fn=None) -> dict:
    """Use once, after choices are frozen, to evaluate the frozen spec on dates >= HOLDOUT_START.

    run_fn(spec) must return the daily frame (all strategies, tickers and COMBINED) covering the
    holdout. Refuses without a freeze record, if the registry changed after freezing, if the
    working tree is dirty or git is unavailable, if the vrp/config.py hash, the source
    fingerprint or the processed-inputs hash differs from the frozen one (a new commit that only
    touches docs, notes or tests is fine), or if a result already exists. Writes the result JSON
    (the daily frame goes beside it, first, so the result file marks "done") and returns it.

    Reported descriptively (sign and size; the holdout is too short for a pass/fail test), the
    standalone filtered metrics (`standalone_filtered`) and the alpha regression of the filtered
    on always-sell daily excess returns (`primary_alpha`, with per-ticker and SPY rows under
    `alpha_secondary` and the common-shift rank when draws exist) first; the skill test (the
    pooled return-on-premium regression row, when `positions_fn(spec)` gives always-sell's
    positions; `skill` holds the pooled and SPY rows) sits under `supporting`. Then `answer1_always` and `answer2_filtered` (Sharpe of
    daily excess returns against zero) and the relabelled filtered-minus-always comparison under
    `filtered_minus_always` (a joint test of skill and exposure, uninformative when always-sell's
    Sharpe is near zero). SEs, effective n and Sharpe intervals are approximate.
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
    robustness.check_provenance(rec)
    spec = robustness.Spec(**rec["spec"])
    daily = run_fn(spec)
    daily = daily[daily["date"] >= pd.Timestamp(config.HOLDOUT_START)]
    if daily.empty:
        raise robustness.HoldoutError("run_fn returned no rows on or after HOLDOUT_START")
    f = robustness.returns(daily, "filtered")
    a = robustness.returns(daily, "always")
    boot = bootstrap_sharpe_diff(f, a, n_boot=n_boot, seed=seed)
    cap = metrics_mod.capital_for("COMBINED")
    positions = positions_fn(spec) if positions_fn is not None else None
    skill_rows = skill_quints = primary = None
    if positions is not None:
        rows, quints = skill.skill_tables(positions, start=config.HOLDOUT_START, n_boot=n_boot, seed=seed)
        skill_rows, skill_quints = rows.to_dict("records"), quints.to_dict("records")
        pooled = [r for r in skill_rows if r["sample"] == "pooled"]
        primary = pooled[0] if pooled else None
    alpha_res = alpha_mod.alpha_results(daily, n_boot=n_boot, seed=seed)
    headline = ("PRIMARY: does the filter add value beyond being short volatility? Alpha of the filtered "
                "on always-sell daily excess returns (see primary_alpha), with the standalone filtered "
                "metrics (standalone_filtered); descriptive only on the holdout (low power)")
    res = {
        "headline": headline, "standalone_filtered": standalone_filtered(daily, n_boot, seed),
        "primary_alpha": alpha_res["primary"],
        "alpha_secondary": {"tickers": alpha_res["tickers"], "rank_common_shift": alpha_res["rank"]},
        "supporting": {"skill_pooled": primary},
        "spec": rec["spec"], "n_variants": rec["n_variants"], "provenance": rec["provenance"],
        "start": str(daily["date"].min().date()), "end": str(daily["date"].max().date()),
        "descriptive_only": "holdout reported as sign and size with low power, not pass/fail",
        "answer1_always": bootstrap_sharpe_vs_zero(a, n_boot=n_boot, seed=seed),
        "answer2_filtered": bootstrap_sharpe_vs_zero(f, n_boot=n_boot, seed=seed),
        "filtered_minus_always": {"sharpe_filtered": sharpe(f), "sharpe_always": sharpe(a), **boot,
                                  "note": "joint test of skill and exposure; secondary"},
        "sharpe_filtered": sharpe(f), "sharpe_always": sharpe(a),
        "filtered": metrics_mod.summarize(daily[(daily["strategy"] == "filtered")
                                                & (daily["ticker"] == "COMBINED")], cap),
        "always": metrics_mod.summarize(daily[(daily["strategy"] == "always")
                                              & (daily["ticker"] == "COMBINED")], cap),
    }
    if positions is not None:
        res["skill"], res["skill_quintiles"] = skill_rows, skill_quints
    result_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(result_path.with_suffix(".daily.parquet"))  # first: the result file marks "done"
    result_path.write_text(json.dumps(res, indent=1, sort_keys=False, default=float))
    return res
