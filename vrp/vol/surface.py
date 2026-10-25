"""Per-date implied-vol grid by moneyness and expiry for the surface figure.

Open when changing the surface figure inputs. Raw linear interpolation in log-moneyness of
out-of-the-money IVs (SVI deferred); no extrapolation, so cells outside the quoted range are NaN.
"""
import numpy as np
import pandas as pd

from vrp import config
from vrp.vol import implied

DEFAULT_MONEYNESS = np.linspace(-0.10, 0.10, 9)  # log(K / forward)


def iv_grid(day: pd.DataFrame, r: float, moneyness=DEFAULT_MONEYNESS) -> pd.DataFrame:
    """Use when you need an expiry (rows, by dte) by log-moneyness (columns) IV grid for one date."""
    moneyness = np.asarray(moneyness, dtype=float)
    q = implied.usable_quotes(day)
    out = {}
    for _, g in q.groupby("expiration"):
        dte = int(g["dte"].iloc[0])
        T = dte / config.DAYS_PER_YEAR
        F = implied.implied_forward(g, r, T) if T > 0 else float("nan")
        if not np.isfinite(F):
            continue
        pts = []
        for _, row in g.iterrows():
            otm = (row["right"] == "P") == (row["strike"] < F)
            if not otm:
                continue
            iv = implied.implied_vol(row["mid"], F, row["strike"], T, r, row["right"])
            if np.isfinite(iv):
                pts.append((np.log(row["strike"] / F), iv))
        if len(pts) < 2:
            continue
        pts.sort()
        k, v = zip(*pts)
        out[dte] = np.interp(moneyness, k, v, left=np.nan, right=np.nan)
    grid = pd.DataFrame(out, index=moneyness).T.sort_index()
    grid.index.name = "dte"
    return grid
