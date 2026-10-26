"""CBOE-style naked short straddle margin, recomputed daily.

Open when changing the margin rule. Requirement per share for a naked leg is
max(20% of spot (15% for SPY, a broad-based ETF) - out-of-the-money amount + premium, 10% of spot (call) or strike (put) + premium);
the straddle is the larger side's requirement plus the other side's premium. Reported only; it does
not move cash (collateral is assumed held in T-bills).
"""
from vrp import config


def margin_pct(ticker: str) -> float:
    """Use for a ticker's share-of-underlying margin: 15% for SPY (broad-based), 20% for sector ETFs."""
    return config.MARGIN_PCT_BY_TICKER.get(ticker, config.MARGIN_PCT)


def naked_requirement(spot: float, strike: float, premium: float, right: str,
                      pct: float = config.MARGIN_PCT, min_pct: float = config.MARGIN_MIN_PCT
                      ) -> float:
    """Use when you need one naked short option's per-share requirement."""
    if right == "C":
        otm = max(strike - spot, 0.0)
        floor = min_pct * spot
    else:
        otm = max(spot - strike, 0.0)
        floor = min_pct * strike
    return max(pct * spot - otm + premium, floor + premium)


def straddle_requirement(spot: float, strike: float, call_premium, put_premium, contracts: float,
                         multiplier: int = config.CONTRACT_MULTIPLIER, **kw) -> float:
    """Use when you need a short straddle's dollar requirement; a None premium means that leg is closed."""
    c = None if call_premium is None else naked_requirement(spot, strike, call_premium, "C", **kw)
    p = None if put_premium is None else naked_requirement(spot, strike, put_premium, "P", **kw)
    if c is not None and p is not None:
        per_share = max(c + put_premium, p + call_premium)
    else:
        per_share = c if c is not None else (p if p is not None else 0.0)
    return per_share * contracts * multiplier
