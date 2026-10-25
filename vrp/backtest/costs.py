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
    """Use when configuring a backtest run: fill mode, option commission and fees, hedge trading cost.

    Hedge cost per share traded is half the share spread plus a per-share commission, so in basis
    points of traded notional it falls with the price (hedge_bps_at). Option commission is charged
    on entry only; the exchange/OCC/ORF fee is charged on entry and on any buy-back.
    """
    fill_mode: str = "bidask"
    fill_fraction: float = config.FILL_FRACTION
    commission_per_contract: float = config.COMMISSION_PER_CONTRACT
    hedge_spread_per_share: float = config.HEDGE_SPREAD_PER_SHARE
    hedge_commission_per_share: float = config.HEDGE_COMMISSION_PER_SHARE
    option_fee_per_contract: float = config.OPTION_FEE_PER_CONTRACT

    @classmethod
    def bidask(cls) -> "CostModel":
        """Main case: bid/ask fills with default commission, fees and hedge cost."""
        return cls()

    @classmethod
    def free_mid(cls) -> "CostModel":
        """Optimistic bound: midpoint fills, no commissions, fees or hedge cost."""
        return cls("mid", 0.0, 0.0, 0.0, 0.0, 0.0)

    def scaled(self, m: float) -> "CostModel":
        """Use for the cost-level sweep: every cost component times m (fill mode unchanged)."""
        return CostModel(self.fill_mode, self.fill_fraction, self.commission_per_contract * m,
                         self.hedge_spread_per_share * m, self.hedge_commission_per_share * m,
                         self.option_fee_per_contract * m)

    def fill(self, bid: float, ask: float, side: str) -> float:
        """Use when filling one option leg under this model."""
        return fill_price(bid, ask, side, self.fill_mode, self.fill_fraction)

    def option_commission(self, contracts: float) -> float:
        """Use when charging one leg's entry commission and fee (fractional contracts scale linearly)."""
        return (self.commission_per_contract + self.option_fee_per_contract) * contracts

    def option_buyback_fee(self, contracts: float) -> float:
        """Use when charging one bought-back leg's exchange/OCC/ORF fee (no broker commission)."""
        return self.option_fee_per_contract * contracts

    def hedge_bps_at(self, price: float) -> float:
        """Use for the hedge trading cost in basis points of traded notional at a share price."""
        return (self.hedge_spread_per_share / 2 + self.hedge_commission_per_share) / price * 1e4

    def hedge_cost(self, notional: float, price: float) -> float:
        """Use when charging a hedge trade: bps of the absolute traded notional at that price."""
        return self.hedge_bps_at(price) / 1e4 * abs(notional)
