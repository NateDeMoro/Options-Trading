"""Fill model and transaction costs.

Open when changing how option fills are priced or what commissions and hedge trades cost.
Fills: "bidask" (sell at bid, buy at ask), "mid", or "fraction" (that share of the half-spread).
"""
from dataclasses import dataclass

from vrp import config


def fill_price(bid: float, ask: float, side: str, mode: str,
               fraction: float = config.FILL_FRACTION) -> float:
    """Use when you need the price an option order fills at; side is "sell" or "buy"."""
    if side not in ("sell", "buy"):
        raise ValueError(f"unknown side {side!r}")
    mid, half = (bid + ask) / 2, (ask - bid) / 2
    if mode == "bidask":
        f = 1.0
    elif mode == "mid":
        f = 0.0
    elif mode == "fraction":
        f = fraction
    else:
        raise ValueError(f"unknown fill mode {mode!r}")
    return mid - f * half if side == "sell" else mid + f * half


@dataclass(frozen=True)
class CostModel:
    """Use when configuring a backtest run: fill mode, per-contract commission, hedge bps."""
    fill_mode: str = "bidask"
    fill_fraction: float = config.FILL_FRACTION
    commission_per_contract: float = config.COMMISSION_PER_CONTRACT
    hedge_bps: float = config.HEDGE_COST_BPS

    @classmethod
    def bidask(cls) -> "CostModel":
        """Main case: bid/ask fills with default commission and hedge cost."""
        return cls()

    @classmethod
    def free_mid(cls) -> "CostModel":
        """Optimistic bound: midpoint fills, no commissions, no hedge cost."""
        return cls("mid", 0.0, 0.0, 0.0)

    def fill(self, bid: float, ask: float, side: str) -> float:
        """Use when filling one option leg under this model."""
        return fill_price(bid, ask, side, self.fill_mode, self.fill_fraction)

    def option_commission(self, contracts: float) -> float:
        """Use when charging one leg's commission (fractional contracts scale linearly)."""
        return self.commission_per_contract * contracts

    def hedge_cost(self, notional: float) -> float:
        """Use when charging a hedge trade: bps of the absolute traded notional."""
        return self.hedge_bps / 1e4 * abs(notional)
