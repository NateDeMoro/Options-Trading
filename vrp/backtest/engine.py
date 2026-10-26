"""Day loop over a ladder of short straddles with a cash account, plus the dated data view.

Open when changing the simulation order, cash accounting, hedging schedule, data-access rules or
the daily output columns.

Per ticker, per day t: accrue interest on cash (previous day's T-bill rate over the calendar-day
gap), pay hedge dividends, settle expiries (as-traded close), mark open positions at the 15:45
mid (when a quote is unusable: Black-Scholes at that day's ATM IV for the expiry, else the last IV), apply the early-assignment rule,
re-hedge at the 15:45 spot, then open today's straddle if the strategy says sell. On the last run
day before a corporate action (a split or distribution, from the underlying's `splits` column, or an
OCC-adjusted distribution from config.OCC_ADJUSTED_ACTIONS) every
open straddle is instead closed at that day's 15:45 quotes (buy back per the fill model, hedge
unwound at the 15:45 spot) and no straddle expiring on or after the action date is opened, because
the old contracts and as-traded prices do not continue across it. Equity is cash
plus hedge shares at the last spot minus option liability; daily P&L is the change in equity and
splits into option, hedge, cost and interest components. Excess P&L removes the daily change of a
benchmark account holding the capital base in T-bills (so an idle account has zero excess). Positions that fail to mark (no snapshot or spot) are carried unchanged. An expiry on a day with no
trading settles at the close of the last trading day before it. Hedge cost per trade is half a
share spread plus a per-share commission at that day's price; entry and buy-back also pay the
per-contract exchange fee. Notional per entry is fixed, or scaled by reference IV / entry IV
(`EngineParams.sizing`). Each daily row also carries `n_open_legs`, and each position row its
entry mid premium (the skill test's denominator).
"""
import math
from dataclasses import dataclass, field

import pandas as pd

from vrp import config
from vrp.backtest import cash as cash_mod
from vrp.backtest import margin as margin_mod
from vrp.backtest.costs import CostModel
from vrp.backtest.position import Straddle, leg_delta
from vrp.backtest.selection import leg_usable, select_straddle
from vrp.data.fetch_underlying import corporate_action_dates, spot_dividends
from vrp.vol import implied


def check_chain_dates(ticker: str, dates: pd.Series) -> None:
    """Use to fail loudly when chain `date` is not tz-naive midnight (a format mismatch would
    otherwise make every day look like it has no snapshot and silently skip the whole run)."""
    if not pd.api.types.is_datetime64_any_dtype(dates):
        raise ValueError(f"{ticker}: chain date column must be datetime64, got {dates.dtype}")
    if getattr(dates.dt, "tz", None) is not None:
        raise ValueError(f"{ticker}: chain date column must be tz-naive, got {dates.dtype}")
    if (dates != dates.dt.normalize()).any():
        raise ValueError(f"{ticker}: chain date column must be midnight-normalized")


class LookaheadError(ValueError):
    """Raised when a read would expose data not yet known on the simulated day or the holdout."""


class DayView:
    """Use for everything the engine may read on day t: snapshot t, OHLC through t-1 only."""

    def __init__(self, view: "DatedView", date: pd.Timestamp):
        self._v, self.date = view, date

    def snapshot(self, ticker: str, date=None) -> pd.DataFrame:
        """Use for the day's 15:45 option snapshot; a later date raises, no data gives an empty frame."""
        d = self.date if date is None else pd.Timestamp(date)
        if d > self.date:
            raise LookaheadError(f"snapshot for {d.date()} requested on {self.date.date()}")
        g = self._v._chains[ticker].get(d)
        return g if g is not None else self._v._empty[ticker]

    def ohlc(self, ticker: str, through=None) -> pd.DataFrame:
        """Use for underlying history; rows through t-1 only, asking for day t or later raises."""
        o = self._v._ohlc[ticker]
        if through is None:
            return o[o.index < self.date]
        through = pd.Timestamp(through)
        if through >= self.date:
            raise LookaheadError(f"OHLC through {through.date()} requested on {self.date.date()}")
        return o[o.index <= through]

    def close(self, ticker: str, date) -> float:
        """Use for an earlier as-traded close; day t's own close raises."""
        d = pd.Timestamp(date)
        if d >= self.date:
            raise LookaheadError(f"close of {d.date()} is not known on {self.date.date()}")
        return float(self._v._ohlc[ticker].loc[d, "close_traded"])

    def settlement_close(self, ticker: str, expiry) -> float:
        """Use only to settle an option whose expiry has arrived (expiry <= today).

        An expiry that is not a trading day (an unscheduled closure, a Saturday expiry) settles at
        the close of the last trading day on or before it.
        """
        d = pd.Timestamp(expiry)
        if d > self.date:
            raise LookaheadError(f"settlement at {d.date()} requested on {self.date.date()}")
        o = self._v._ohlc[ticker]
        return float(o.loc[o.index[o.index <= d][-1], "close_traded"])

    def next_action(self, ticker: str):
        """Use for the first corporate-action date after today (a Timestamp), or None."""
        later = [a for a in self._v._actions[ticker] if a > self.date]
        return later[0] if later else None

    def dividends(self, ticker: str) -> pd.Series:
        """Use for the ex-dividend schedule (published in advance; may extend past the holdout)."""
        return self._v._div[ticker]

    def spot_dividends(self, ticker: str) -> pd.Series:
        """Use for the dividends added back to forwards in the spot back-out: the schedule without
        OCC-adjusted distributions (their strikes were cut, so option prices do not embed them)."""
        return spot_dividends(self._v._div[ticker], ticker)


class DatedView:
    """Use as the engine's only data source; refuses dates on or after the holdout unless opened.

    chains: ticker -> flagged chain frame; ohlc: ticker -> OHLC frame with close_traded (and
    dividends). Prices and chains are cut at the holdout on construction; only the dividend
    schedule keeps its full length.
    """

    def __init__(self, chains: dict, ohlc: dict, dividends: dict | None = None,
                 holdout=config.HOLDOUT_START, allow_holdout: bool = False):
        self.holdout = pd.Timestamp(holdout)
        self.allow_holdout = allow_holdout
        self._div, self._actions = {}, {}
        for t, o in ohlc.items():
            # action dates are calendar facts like the dividend schedule: kept past the holdout cut
            self._actions[t] = list(corporate_action_dates(o, t))
            if dividends and t in dividends:
                s = dividends[t]
            else:
                s = o["dividends"] if "dividends" in o else pd.Series(dtype=float)
            self._div[t] = s[s > 0]
        self._ohlc = {t: o if allow_holdout else o[o.index < self.holdout] for t, o in ohlc.items()}
        self._chains, self._empty = {}, {}
        for t, c in chains.items():
            check_chain_dates(t, c["date"])
            if not allow_holdout:
                c = c[c["date"] < self.holdout]
            self._chains[t] = {pd.Timestamp(d): g for d, g in c.groupby("date")}
            self._empty[t] = c.iloc[0:0]

    def for_day(self, date) -> DayView:
        """Use at the top of each simulated day; raises for the holdout unless opened."""
        d = pd.Timestamp(date)
        if d >= self.holdout and not self.allow_holdout:
            raise LookaheadError(f"{d.date()} is on or after HOLDOUT_START {self.holdout.date()}")
        return DayView(self, d)

    def ohlc_all(self, ticker: str) -> pd.DataFrame:
        """Use in tests to inspect the (holdout-cut) price history the view holds."""
        return self._ohlc[ticker]


@dataclass
class EngineParams:
    """Use to configure one run: capital base, costs, ladder depth, hedge schedule, entry window."""
    capital: float = config.CAPITAL_PER_TICKER
    costs: CostModel = field(default_factory=CostModel.bidask)
    entries_per_capital: int = config.ENTRIES_PER_CAPITAL
    multiplier: int = config.CONTRACT_MULTIPLIER
    hedge_every: int = 1  # re-hedge every n-th loop day (1 = daily, 5 = weekly); entries always hedge
    target_dte: int = config.TARGET_DTE
    min_dte: int = config.MIN_ENTRY_DTE
    max_dte: int = config.MAX_ENTRY_DTE
    block_action_crossing: bool = True  # False only in tests, to exercise the pre-action close alone
    sizing: str = "fixed"  # "fixed" notional per entry, or "inv_iv": scaled by IV_SIZING_REFERENCE / entry IV


@dataclass
class Result:
    daily: pd.DataFrame
    positions: pd.DataFrame
    skips: pd.DataFrame


@dataclass
class _DayState:
    term: pd.DataFrame
    spot: float
    fwd: dict
    quotes: dict
    atm: dict  # expiration -> that day's at-the-money IV (finite only)


def _day_state(chain: pd.DataFrame, t: pd.Timestamp, r: float, divs: pd.Series):
    """Use to derive the day's term structure, 15:45 spot, forwards and a quote lookup; None if unusable."""
    if chain.empty:
        return None
    term = implied.atm_iv_by_expiry(chain, r)
    spot = implied.snapshot_spot(term, t, r, divs)
    if not math.isfinite(spot):
        return None
    fwd = {pd.Timestamp(e): f for e, f in zip(term["expiration"], term["forward"]) if math.isfinite(f)}
    cols = ["expiration", "strike", "right", "bid", "ask", "mid"]
    flags = chain["flag_any"] if "flag_any" in chain else [False] * len(chain)
    quotes = {}
    for (e, k, rt, b, a, m), fl in zip(chain[cols].itertuples(index=False, name=None), flags):
        quotes.setdefault((pd.Timestamp(e), float(k), rt), (b, a, m, leg_usable(
            {"bid": b, "ask": a, "flag_any": fl})))  # first duplicate wins, as in selection
    atm = {pd.Timestamp(e): v for e, v in zip(term["expiration"], term["atm_iv"]) if math.isfinite(v)}
    return _DayState(term, float(spot), fwd, quotes, atm)


class Engine:
    """Use to simulate one strategy on one ticker over a list of trading days."""

    def __init__(self, view: DatedView, rates: pd.Series, strategy, params: EngineParams | None = None):
        self.view, self.rates, self.strategy = view, rates, strategy
        self.p = params or EngineParams()

    # -- marking ------------------------------------------------------------------------------
    def _mark(self, pos: Straddle, st: _DayState, t, r: float):
        T = (pos.expiration - t).days / config.DAYS_PER_YEAR
        F = st.fwd.get(pos.expiration, st.spot * math.exp(r * T))
        prices, ivs, deltas, model = {}, {}, {}, 0
        for leg in pos.open_legs():
            q = st.quotes.get((pos.expiration, pos.strike, leg.right))
            if q is not None and q[3]:
                price = q[2]
                iv = implied.implied_vol(price, F, pos.strike, T, r, leg.right)
                if not math.isfinite(iv):
                    iv = leg.iv
            else:  # no usable quote: model price at today's ATM IV for the expiry, else the last IV
                iv = st.atm.get(pos.expiration, leg.iv)
                price = implied.bs_price(F, pos.strike, T, iv, r, leg.right)
                model += 1
            prices[leg.right], ivs[leg.right] = price, iv
            deltas[leg.right] = leg_delta(F, pos.strike, T, iv, leg.right)
        return prices, ivs, deltas, model

    # -- main loop ----------------------------------------------------------------------------
    def run(self, ticker: str, dates) -> Result:
        """Use to run the day loop; returns daily P&L, per-position rows and logged skipped days."""
        p, costs = self.p, self.p.costs
        dates = [pd.Timestamp(d) for d in dates]
        have = self.view._chains.get(ticker, {})
        if have and dates and not any(d in have for d in dates):
            raise ValueError(f"{ticker}: the chain has {len(have)} snapshot days but none match the "
                             f"{len(dates)} run days ({dates[0].date()} .. {dates[-1].date()}); "
                             "check the date format and range")
        cash = bench = p.capital  # bench: the capital base held in T-bills (excess baseline)
        prev_equity, prev = p.capital, None
        open_pos, records, rows, skips = [], [], [], []
        for i, t in enumerate(dates):
            day = self.view.for_day(t)
            divs = day.dividends(ticker)
            sdivs = day.spot_dividends(ticker)  # same series as the spot: no OCC-adjusted specials
            interest = base_interest = 0.0
            if prev is not None:
                days = (t - prev).days
                r_prev = cash_mod.rate_on(self.rates, prev)
                interest = cash_mod.accrue_interest(cash, r_prev, days)
                base_interest = cash_mod.accrue_interest(bench, r_prev, days)
                bench += base_interest
                cash += interest
            r = cash_mod.rate_on(self.rates, t)
            st = _day_state(day.snapshot(ticker), t, r, sdivs)
            nxt = dates[i + 1] if i + 1 < len(dates) else None
            ex_today = [] if prev is None else list(divs[(divs.index > prev) & (divs.index <= t)])
            d_opt = d_hedge = d_cost = hedge_notional = option_notional = 0.0
            model_marks = entries = n_corp = 0
            act = day.next_action(ticker)  # first corporate action after today
            close_today = act is not None and nxt is not None and act <= nxt

            def book(flow):
                nonlocal cash, d_opt, d_hedge, d_cost, hedge_notional
                cash += flow.cash
                d_opt += flow.pnl_option
                d_hedge += flow.pnl_hedge
                d_cost += flow.cost
                hedge_notional += flow.hedge_notional

            for pos in list(open_pos):
                for amt in ex_today:
                    book(pos.dividend(amt))
                # an expiry on a day with no trading (closure) settles today, the last close before it
                if pos.expiration <= t or (nxt is not None and pos.expiration < nxt):
                    close = day.settlement_close(ticker, min(pos.expiration, t))
                    book(pos.settle(close, costs.hedge_bps_at(close)))
                    open_pos.remove(pos)
                    records.append(self._record(pos, "settled", t))
                    continue
                if st is None:
                    if close_today:  # no 15:45 quotes: close at the carried marks, no spread
                        book(pos.close({l.right: l.mark for l in pos.open_legs()}, pos.spot,
                                       costs.hedge_bps_at(pos.spot), "corporate_action",
                                       costs.option_fee_per_contract))
                        open_pos.remove(pos)
                        records.append(self._record(pos, "corporate_action", t))
                        n_corp += 1
                    continue  # no snapshot or spot: carry marks and hedge unchanged
                prices, ivs, deltas, model = self._mark(pos, st, t, r)
                model_marks += model
                book(pos.mark(prices, ivs, st.spot))
                if pos.legs["C"].open and nxt is not None:
                    d_ex = sdivs[(sdivs.index > t) & (sdivs.index <= min(nxt, pos.expiration))]
                    if Straddle.call_assigned(st.spot, pos.strike, prices["C"], float(d_ex.sum())):
                        book(pos.assign_call(st.spot))
                        pos.call_assigned, pos.assigned_date = True, t
                if close_today:
                    book(pos.close(self._buyback_fills(pos, st, prices), st.spot,
                                   costs.hedge_bps_at(st.spot), "corporate_action",
                                   costs.option_fee_per_contract))
                    open_pos.remove(pos)
                    records.append(self._record(pos, "corporate_action", t))
                    n_corp += 1
                    continue
                if i % p.hedge_every == 0:
                    book(pos.rehedge(deltas, st.spot, costs.hedge_bps_at(st.spot)))

            if self.strategy.should_sell(ticker, t):
                if close_today:  # everything was just closed ahead of the action; no new entry
                    skips.append({"date": t, "ticker": ticker, "reason": "corporate_action"})
                elif st is None:
                    skips.append({"date": t, "ticker": ticker, "reason": "no_snapshot"})
                else:
                    opened = self._open(ticker, t, day.snapshot(ticker), st, r, act)
                    if isinstance(opened, str):
                        skips.append({"date": t, "ticker": ticker, "reason": opened})
                    else:
                        pos, entry_flow, hedge_flow = opened
                        book(entry_flow)
                        book(hedge_flow)
                        open_pos.append(pos)
                        entries = 1
                        option_notional = 2 * pos.strike * pos.size

            equity = cash + sum(pp.equity_value() for pp in open_pos)
            req = 0.0
            for pp in open_pos:
                c = pp.legs["C"].mark if pp.legs["C"].open else None
                pu = pp.legs["P"].mark if pp.legs["P"].open else None
                req += margin_mod.straddle_requirement(pp.spot, pp.strike, c, pu, pp.contracts,
                                                       p.multiplier, pct=margin_mod.margin_pct(ticker))
            pnl = equity - prev_equity
            rows.append({
                "date": t, "ticker": ticker, "pnl_total": pnl, "pnl_option": d_opt,
                "pnl_hedge": d_hedge, "pnl_cost": d_cost, "pnl_interest": interest,
                "pnl_excess": pnl - base_interest, "ret_total": pnl / p.capital,
                "ret_excess": (pnl - base_interest) / p.capital, "cash": cash, "equity": equity,
                "margin": req, "n_open": len(open_pos), "n_entries": entries,
                "n_open_legs": sum(len(pp.open_legs()) for pp in open_pos),
                "hedge_notional": hedge_notional, "option_notional": option_notional,
                "n_model_marks": model_marks, "n_corp_closed": n_corp,
            })
            prev_equity, prev = equity, t
        records += [self._record(pp, "open") for pp in open_pos]
        return Result(pd.DataFrame(rows), pd.DataFrame(records),
                      pd.DataFrame(skips, columns=["date", "ticker", "reason"]))

    # -- entry --------------------------------------------------------------------------------
    def _buyback_fills(self, pos: Straddle, st: _DayState, prices: dict) -> dict:
        """Use for early-close fills: the fill model's buy side on a usable quote, else the model mark."""
        fills = {}
        for leg in pos.open_legs():
            q = st.quotes.get((pos.expiration, pos.strike, leg.right))
            fills[leg.right] = (self.p.costs.fill(q[0], q[1], "buy") if q is not None and q[3]
                                else prices[leg.right])
        return fills

    def _open(self, ticker, t, chain, st: _DayState, r: float, action=None):
        """Use to open the day's straddle, or record why none was opened (action = corporate-action date)."""
        p, costs = self.p, self.p.costs
        sel, reason = select_straddle(chain, st.term, p.target_dte, p.min_dte, p.max_dte)
        if sel is None:
            return reason
        if action is not None and self.p.block_action_crossing and sel.expiration >= action:
            return "corporate_action"  # the contract would cross the next split/distribution
        T = sel.dte / config.DAYS_PER_YEAR
        ivs = {rt: implied.implied_vol(q["mid"], sel.forward, sel.strike, T, r, rt)
               for rt, q in (("C", sel.call), ("P", sel.put))}
        if not all(math.isfinite(v) for v in ivs.values()):
            return "iv_failed"
        contracts = p.capital / p.entries_per_capital / (p.multiplier * st.spot)
        if p.sizing == "inv_iv":  # constant vol risk per entry: notional proportional to 1 / IV
            contracts *= config.IV_SIZING_REFERENCE / (sum(ivs.values()) / 2)
        elif p.sizing != "fixed":
            raise ValueError(f"unknown sizing {p.sizing!r}")
        pos = Straddle(ticker, t, sel.expiration, sel.strike, contracts, p.multiplier)
        fills = {"C": costs.fill(sel.call["bid"], sel.call["ask"], "sell"),
                 "P": costs.fill(sel.put["bid"], sel.put["ask"], "sell")}
        mids = {"C": sel.call["mid"], "P": sel.put["mid"]}
        commission = 2 * costs.option_commission(contracts)
        entry = pos.enter(fills, mids, ivs, st.spot, commission)
        pos.entry_fills, pos.entry_mids, pos.entry_cost = fills, mids, entry.cost
        pos.entry_premium_mid = (mids["C"] + mids["P"]) * pos.size
        pos.call_assigned, pos.assigned_date = False, pd.NaT
        deltas = {rt: leg_delta(sel.forward, sel.strike, T, ivs[rt], rt) for rt in ("C", "P")}
        return pos, entry, pos.rehedge(deltas, st.spot, costs.hedge_bps_at(st.spot))

    @staticmethod
    def _record(pos: Straddle, status: str, exit_date=pd.NaT) -> dict:
        return {
            "ticker": pos.ticker, "entry_date": pos.entry_date, "expiration": pos.expiration,
            "strike": pos.strike, "contracts": pos.contracts,
            "entry_fill_call": pos.entry_fills["C"], "entry_fill_put": pos.entry_fills["P"],
            "entry_mid_call": pos.entry_mids["C"], "entry_mid_put": pos.entry_mids["P"],
            "entry_cost": pos.entry_cost, "entry_premium_mid": pos.entry_premium_mid,
            "pnl_option": pos.totals.pnl_option,
            "pnl_hedge": pos.totals.pnl_hedge, "pnl_cost": pos.totals.cost,
            "pnl_total": pos.totals.pnl_total, "status": status, "exit_date": exit_date,
            "call_assigned": pos.call_assigned, "assigned_date": pos.assigned_date,
        }
