"""One short straddle: entry fills, daily marks, delta hedge, dividends, settlement, assignment.

Open when changing position accounting. Every action returns a Flow (cash and P&L components) and
adds it to `totals`; the engine only sums flows. Marks are at the 15:45 mid and the hedge trades
and marks use the same 15:45 spot (vrp.vol.implied.snapshot_spot), so options and hedge are valued
at one instant. Options settle at intrinsic against the as-traded close, and the hedge is unwound
at that close (an approximation of physical settlement). Contracts may be fractional. `close` exits early at the 15:45 quotes (used before corporate
actions) and pays the per-contract exchange fee on each bought-back leg.
"""
import math
from dataclasses import dataclass, field

import pandas as pd

from vrp import config


@dataclass
class Flow:
    """Cash and P&L produced by one action. pnl_total = pnl_option + pnl_hedge - cost."""
    cash: float = 0.0
    pnl_option: float = 0.0
    pnl_hedge: float = 0.0
    cost: float = 0.0
    hedge_notional: float = 0.0  # absolute value of shares traded

    def __add__(self, other: "Flow") -> "Flow":
        return Flow(self.cash + other.cash, self.pnl_option + other.pnl_option,
                    self.pnl_hedge + other.pnl_hedge, self.cost + other.cost,
                    self.hedge_notional + other.hedge_notional)

    @property
    def pnl_total(self) -> float:
        return self.pnl_option + self.pnl_hedge - self.cost


def leg_delta(F: float, K: float, T: float, iv: float, right: str) -> float:
    """Use when you need a long option's delta per unit of spot (calls N(d1), puts N(d1) - 1).

    Forward F moves one-for-one with spot discounted/compounded, so delta is the same as on spot.
    """
    sd = iv * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sd * sd) / sd
    n = 0.5 * math.erfc(-d1 / math.sqrt(2.0))
    return n if right == "C" else n - 1.0


@dataclass
class Leg:
    right: str
    strike: float
    open: bool = True
    entry_fill: float = float("nan")
    mark: float = float("nan")
    iv: float = float("nan")


class Straddle:
    """Use when tracking one short straddle (same strike and expiry, one call and one put)."""

    def __init__(self, ticker: str, entry_date, expiration, strike: float, contracts: float,
                 multiplier: int = config.CONTRACT_MULTIPLIER):
        self.ticker = ticker
        self.entry_date = pd.Timestamp(entry_date)
        self.expiration = pd.Timestamp(expiration)
        self.strike = float(strike)
        self.contracts = float(contracts)
        self.size = self.contracts * multiplier  # shares per leg
        self.legs = {"C": Leg("C", self.strike), "P": Leg("P", self.strike)}
        self.hedge_shares = 0.0
        self.spot = float("nan")  # last 15:45 spot the hedge was marked at
        self.totals = Flow()
        self.closed = False
        self.close_reason = None

    def _book(self, flow: Flow) -> Flow:
        self.totals = self.totals + flow
        return flow

    def open_legs(self):
        return [l for l in self.legs.values() if l.open]

    def is_closed(self) -> bool:
        return self.closed

    def liability(self) -> float:
        """Use when you need the dollar value owed on the open short legs at their last mark."""
        return sum(l.mark for l in self.open_legs()) * self.size

    def equity_value(self) -> float:
        """Use when summing portfolio equity: hedge shares at the last spot minus option liability."""
        return (self.hedge_shares * self.spot if not self.closed else 0.0) - self.liability()

    def enter(self, fills: dict, mids: dict, ivs: dict, spot: float, commission: float) -> Flow:
        """Use when selling the straddle: cash is premium received minus commission.

        Cost is the gap between mid and the fill on each leg plus commission; the legs are then
        carried at mid, so entry P&L is exactly minus the cost.
        """
        cash = cost = 0.0
        for r, leg in self.legs.items():
            leg.entry_fill, leg.mark, leg.iv = fills[r], mids[r], ivs[r]
            cash += fills[r] * self.size
            cost += (mids[r] - fills[r]) * self.size
        self.spot = spot
        return self._book(Flow(cash=cash - commission, cost=cost + commission))

    def dividend(self, amount: float) -> Flow:
        """Use on an ex-dividend date: long hedge shares receive (short pay) the dividend in cash."""
        d = self.hedge_shares * amount
        return self._book(Flow(cash=d, pnl_hedge=d))

    def mark(self, prices: dict, ivs: dict, spot: float) -> Flow:
        """Use for the daily mark: option P&L from the leg price change, hedge P&L from the spot change."""
        opt = 0.0
        for r, leg in self.legs.items():
            if leg.open:
                opt += (leg.mark - prices[r]) * self.size
                leg.mark, leg.iv = prices[r], ivs[r]
        hedge = self.hedge_shares * (spot - self.spot)
        self.spot = spot
        return self._book(Flow(pnl_option=opt, pnl_hedge=hedge))

    def position_delta(self, deltas: dict) -> float:
        """Use when you need the short position's delta in shares from per-leg long deltas."""
        return -self.size * sum(deltas[l.right] for l in self.open_legs())

    def rehedge(self, deltas: dict, spot: float, hedge_bps: float) -> Flow:
        """Use to trade the hedge to the negative position delta at the 15:45 spot."""
        target = -self.position_delta(deltas)
        trade = target - self.hedge_shares
        notional = abs(trade) * spot
        cost = hedge_bps / 1e4 * notional
        self.hedge_shares = target
        self.spot = spot
        return self._book(Flow(cash=-trade * spot - cost, cost=cost, hedge_notional=notional))

    @staticmethod
    def call_assigned(spot: float, strike: float, call_price: float, dividend: float) -> bool:
        """Use for the early-assignment rule: ITM short call with time value below the dividend."""
        intrinsic = spot - strike
        return dividend > 0 and intrinsic > 0 and (call_price - intrinsic) < dividend

    def assign_call(self, spot: float) -> Flow:
        """Use when the call is assigned: bought back at intrinsic (no spread); the put stays open."""
        leg = self.legs["C"]
        intrinsic = max(spot - self.strike, 0.0)
        flow = Flow(cash=-intrinsic * self.size, pnl_option=(leg.mark - intrinsic) * self.size)
        leg.open = False
        leg.mark = 0.0
        return self._book(flow)

    def close(self, fills: dict, spot: float, hedge_bps: float, reason: str,
              fee_per_contract: float = 0.0) -> Flow:
        """Use to exit early (e.g. before a corporate action): buy back open legs, unwind the hedge.

        fills: right -> buy-back price for each open leg (the position was just marked at mid, so
        the cost is the fill minus that mark, plus `fee_per_contract` on each bought-back leg); the
        hedge is sold at the 15:45 `spot` with bps cost.
        """
        cash = cost = 0.0
        for leg in self.open_legs():
            fee = fee_per_contract * self.contracts
            cash -= fills[leg.right] * self.size + fee
            cost += (fills[leg.right] - leg.mark) * self.size + fee
            leg.open, leg.mark = False, 0.0
        h = self.hedge_shares
        hedge_pnl = h * (spot - self.spot)
        notional = abs(h) * spot
        hedge_cost = hedge_bps / 1e4 * notional
        cash += h * spot - hedge_cost
        self.hedge_shares, self.spot, self.closed, self.close_reason = 0.0, spot, True, reason
        return self._book(Flow(cash=cash, pnl_hedge=hedge_pnl, cost=cost + hedge_cost,
                               hedge_notional=notional))

    def settle(self, close: float, hedge_bps: float) -> Flow:
        """Use at expiry: legs pay intrinsic against the as-traded close; the hedge unwinds at it."""
        cash = opt = 0.0
        for leg in self.open_legs():
            intrinsic = max(close - self.strike, 0.0) if leg.right == "C" else max(
                self.strike - close, 0.0)
            cash -= intrinsic * self.size
            opt += (leg.mark - intrinsic) * self.size
            leg.open, leg.mark = False, 0.0
        h = self.hedge_shares
        hedge_pnl = h * (close - self.spot)
        notional = abs(h) * close
        cost = hedge_bps / 1e4 * notional
        cash += h * close - cost
        self.hedge_shares, self.spot, self.closed, self.close_reason = 0.0, close, True, "settled"
        return self._book(Flow(cash=cash, pnl_option=opt, pnl_hedge=hedge_pnl, cost=cost,
                               hedge_notional=notional))
