"""Daily straddle selection: expiry closest to 30 calendar days within 21-45, strike nearest the forward.

Open when changing which contract the ladder sells each day or when a day should be skipped.
Both legs must pass quality (no flag, positive bid, uncrossed) or the day is skipped with a reason.
"""
from dataclasses import dataclass

import pandas as pd

from vrp import config


@dataclass(frozen=True)
class Selection:
    expiration: pd.Timestamp
    dte: int
    strike: float
    forward: float
    call: dict  # bid, ask, mid
    put: dict


def leg_usable(row) -> bool:
    """Use when checking one quote: not flagged, positive bid, ask not below bid."""
    if bool(row.get("flag_any", False)):
        return False
    return bool(row["bid"] > 0 and row["ask"] >= row["bid"])


def select_straddle(day: pd.DataFrame, term: pd.DataFrame, target_dte: int = config.TARGET_DTE,
                    min_dte: int = config.MIN_ENTRY_DTE, max_dte: int = config.MAX_ENTRY_DTE):
    """Use when choosing today's straddle; returns (Selection, None) or (None, skip_reason).

    `term` is vrp.vol.implied.atm_iv_by_expiry for the day (it carries each expiry's implied
    forward). Skip reasons: no_expiry (none in the window or no parity forward), no_strike (no
    strike with both a call and a put), leg_flagged (the nearest strike fails quality).
    """
    cand = term[(term["dte"] >= min_dte) & (term["dte"] <= max_dte) & term["forward"].notna()]
    if cand.empty or day.empty:
        return None, "no_expiry"
    cand = cand.assign(dist=(cand["dte"] - target_dte).abs()).sort_values(["dist", "dte"])
    row = cand.iloc[0]
    g = day[day["expiration"] == row["expiration"]]
    calls = g[g["right"] == "C"].drop_duplicates("strike").set_index("strike")
    puts = g[g["right"] == "P"].drop_duplicates("strike").set_index("strike")
    both = calls.index.intersection(puts.index)
    if len(both) == 0:
        return None, "no_strike"
    F = float(row["forward"])
    strike = float(sorted(both, key=lambda k: (abs(k - F), k))[0])
    c, p = calls.loc[strike], puts.loc[strike]
    if not (leg_usable(c) and leg_usable(p)):
        return None, "leg_flagged"
    quote = lambda x: {"bid": float(x["bid"]), "ask": float(x["ask"]), "mid": float(x["mid"])}
    return Selection(pd.Timestamp(row["expiration"]), int(row["dte"]), strike, F,
                     quote(c), quote(p)), None
