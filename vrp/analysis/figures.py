"""Figures: vol surface, forecast vs realized vol, equity curves, drawdowns, threshold heatmap.

Open when changing a figure or its inputs. Every function takes data frames and an output path and
returns the path; nothing reads data/ here (run_all does). Cumulative curves are running sums of
daily excess return on the fixed capital base. Output PNGs are derived, not vendor data.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"filtered": "#0072B2", "always": "#D55E00", "random": "#7f7f7f"}


def _save(fig, path, tight: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _series(daily: pd.DataFrame, strategy: str, ticker: str = "COMBINED") -> pd.Series:
    d = daily[(daily["strategy"] == strategy) & (daily["ticker"] == ticker)]
    return d.groupby("date")["ret_excess"].sum().sort_index()


def random_band(daily: pd.DataFrame, ticker: str = "COMBINED", q=(0.05, 0.95)):
    """Use for the (low, median, high) cumulative-return band across the random-sell draws."""
    d = daily[(daily["strategy"] == "random") & (daily["ticker"] == ticker)]
    wide = d.pivot_table(index="date", columns="params", values="ret_excess", aggfunc="sum").sort_index()
    cum = wide.cumsum()
    return cum.quantile(q[0], axis=1), cum.median(axis=1), cum.quantile(q[1], axis=1)


def plot_equity(daily: pd.DataFrame, path, ticker: str = "COMBINED") -> Path:
    """Use for cumulative excess return of filtered vs always-sell with the random-sell 5-95% band."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if (daily["strategy"] == "random").any():
        lo, med, hi = random_band(daily, ticker)
        ax.fill_between(lo.index, lo, hi, color=COLORS["random"], alpha=0.25, label="random-sell 5-95%")
        ax.plot(med.index, med, color=COLORS["random"], lw=1, label="random-sell median")
    for name in ("always", "filtered"):
        s = _series(daily, name, ticker).cumsum()
        ax.plot(s.index, s, color=COLORS[name], lw=1.6, label=f"{name}-sell" if name == "always" else name)
    ax.set_ylabel("cumulative excess return (share of capital)")
    ax.set_title(f"Equity curves, {ticker}")
    ax.legend(frameon=False)
    return _save(fig, path)


def plot_drawdowns(daily: pd.DataFrame, path, ticker: str = "COMBINED") -> Path:
    """Use for underwater curves (distance from the running peak) of filtered vs always-sell."""
    fig, ax = plt.subplots(figsize=(9, 3.5))
    for name in ("always", "filtered"):
        eq = _series(daily, name, ticker).cumsum()
        dd = eq - np.maximum.accumulate(np.maximum(eq.to_numpy(), 0.0))
        ax.plot(eq.index, dd, color=COLORS[name], lw=1.4, label=name)
    ax.set_ylabel("drawdown (share of capital)")
    ax.set_title(f"Drawdowns, {ticker}")
    ax.legend(frameon=False)
    return _save(fig, path)


def plot_forecast_vs_realized(fc: pd.DataFrame, path) -> Path:
    """Use for HAR forecast, 30-day IV and the realized vol that followed, one panel per ticker.

    fc columns: date, ticker, har_forecast, realized_fwd, and optionally iv30.
    """
    tickers = sorted(fc["ticker"].unique())
    fig, axes = plt.subplots(len(tickers), 1, figsize=(9, 2.6 * len(tickers)), sharex=True, squeeze=False)
    for ax, t in zip(axes[:, 0], tickers):
        g = fc[fc["ticker"] == t].sort_values("date")
        ax.plot(g["date"], g["realized_fwd"], color="#000000", lw=0.9, label="realized (next 21d)")
        ax.plot(g["date"], g["har_forecast"], color=COLORS["filtered"], lw=0.9, label="HAR forecast")
        if "iv30" in g and g["iv30"].notna().any():
            ax.plot(g["date"], g["iv30"], color=COLORS["always"], lw=0.9, label="30d implied")
        ax.set_ylabel(t)
    axes[0, 0].legend(frameon=False, ncol=3, loc="upper left")
    axes[0, 0].set_title("Forecast vs realized volatility (annualized)")
    return _save(fig, path)


def plot_threshold_heatmap(grid: pd.DataFrame, path) -> Path:
    """Use for the Sharpe-difference (filtered minus always) heatmap over signal variant x threshold.

    grid columns: variant, threshold, sharpe_diff, and optionally level (the threshold's rank within
    its variant's own grid, so variants with different units share an axis; y labels then list each
    variant's thresholds).
    """
    col = "level" if "level" in grid and grid["level"].notna().any() else "threshold"
    g = grid.dropna(subset=[col])
    pv = g.pivot_table(index="variant", columns=col, values="sharpe_diff")
    ylabels = []
    for v in pv.index:
        if col == "level":
            ts = sorted(g[g["variant"] == v]["threshold"].unique())
            ylabels.append(f"{v}\n" + " ".join(f"{t:g}" for t in ts))
        else:
            ylabels.append(str(v))
    fig, ax = plt.subplots(figsize=(7, 1.0 + 0.8 * len(pv)))
    lim = max(float(np.nanmax(np.abs(pv.to_numpy()))), 1e-9)
    im = ax.imshow(pv.to_numpy(), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(pv.shape[1]), [f"{c:g}" for c in pv.columns])
    ax.set_yticks(range(pv.shape[0]), ylabels, fontsize=8)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
    ax.set_xlabel("threshold level (rank within the variant's grid)" if col == "level" else "threshold")
    ax.set_title("Sharpe difference, filtered minus always-sell")
    fig.colorbar(im, ax=ax)
    return _save(fig, path)


def plot_surface(grids: dict, path) -> Path:
    """Use for implied-vol surfaces side by side (e.g. one calm and one stressed date).

    grids: label -> frame from vrp.vol.surface.iv_grid (rows dte, columns log-moneyness).
    """
    vmax = max(float(np.nanmax(g.to_numpy())) for g in grids.values())
    vmin = min(float(np.nanmin(g.to_numpy())) for g in grids.values())
    fig, axes = plt.subplots(1, len(grids), figsize=(5.5 * len(grids), 3.8), squeeze=False)
    for ax, (label, g) in zip(axes[0], grids.items()):
        im = ax.imshow(g.to_numpy(), aspect="auto", origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(g.shape[1]), [f"{c:.2f}" for c in g.columns], fontsize=7)
        ax.set_yticks(range(g.shape[0]), [str(i) for i in g.index], fontsize=7)
        ax.set_xlabel("log(K / forward)")
        ax.set_ylabel("days to expiry")
        ax.set_title(label)
    fig.colorbar(im, ax=axes[0].tolist(), label="implied vol")
    return _save(fig, path, tight=False)
