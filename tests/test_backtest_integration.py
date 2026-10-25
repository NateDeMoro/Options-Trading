"""End-to-end known-answer tests on seeded GBM paths with Black-Scholes chains.

Zero rates and dividends make the stock a martingale, so a delta-hedged short straddle's expected P&L
is exactly the premium received minus the expected payoff (hedge gains have zero mean). Expected
payoff uses the realized total variance over the straddle's trading days.
"""
import math

import numpy as np
import pandas as pd
import pytest

from tests.synthetic import bs_price, chains_for_path, gbm_ohlc
from vrp import config
from vrp.backtest import strategies
from vrp.backtest.costs import CostModel
from vrp.backtest.engine import DatedView, Engine, EngineParams

TRUE_VOL = 0.15
N_DAYS = 220
SEEDS = range(10)  # contiguous seeds from 0 (deterministic, not selected for passing)


class Always(strategies.Strategy):
    def should_sell(self, ticker, date):
        return True


def _world(seed, iv, r=0.0, half_spread=0.0, matched=False):
    ohlc = gbm_ohlc(N_DAYS, vol=TRUE_VOL, seed=seed, start="2018-01-02")
    ohlc = ohlc.assign(dividends=0.0, splits=0.0, close_traded=ohlc["close"])
    factory = None
    if matched:  # IV whose total variance equals the realized-variance expectation per expiry
        def factory(date):
            def fn(K, F, T):
                exp = date + pd.Timedelta(days=round(T * 365))
                n_bd = np.busday_count(date.date(), exp.date())
                return TRUE_VOL * math.sqrt(n_bd / 252 / T)
            return fn
    return ohlc, chains_for_path(ohlc, iv, r=r, half_spread=half_spread, iv_fn_factory=factory)


def _run(ohlc, chain, costs, r=0.0):
    view = DatedView({"XLE": chain}, {"XLE": ohlc}, holdout=pd.Timestamp("2100-01-01"))
    rates = pd.Series(r, index=ohlc.index)
    return Engine(view, rates, Always(), EngineParams(costs=costs)).run("XLE", list(ohlc.index))


def _theory(pos, ohlc, iv_total_var_fn):
    """Expected P&L per position: sold premium (mid) minus expected payoff under realized variance."""
    out = []
    for _, p in pos.iterrows():
        n_bd = np.busday_count(p["entry_date"].date(), p["expiration"].date())
        tot = TRUE_VOL ** 2 * n_bd / 252
        s0 = float(ohlc.loc[p["entry_date"], "close"])
        payoff = bs_price(s0, p["strike"], 1.0, math.sqrt(tot), 0.0, "C") + bs_price(
            s0, p["strike"], 1.0, math.sqrt(tot), 0.0, "P")
        out.append((p["entry_mid_call"] + p["entry_mid_put"] - payoff) * p["contracts"] * 100)
    return np.array(out)


def _path_means(iv, matched=False):
    got, want = [], []
    for seed in SEEDS:
        ohlc, chain = _world(seed, iv, matched=matched)
        res = _run(ohlc, chain, CostModel.free_mid())
        pos = res.positions[res.positions["status"] == "settled"]
        got.append(pos["pnl_total"].mean())
        want.append(_theory(pos, ohlc, None).mean())
    return np.array(got), np.array(want)


def test_variance_premium_matches_theory_when_iv_exceeds_true_vol():
    got, want = _path_means(0.20)
    assert (want > 0).all() and got.mean() > 0
    se = got.std(ddof=1) / math.sqrt(len(got))
    assert abs(got.mean() - want.mean()) < 3 * se + 0.1 * want.mean()


def test_no_premium_when_iv_matches_true_variance():
    got, want = _path_means(0.15, matched=True)
    assert abs(want.mean()) < 0.02 * np.abs(got).mean() + 50  # theory is ~0 by construction
    se = got.std(ddof=1) / math.sqrt(len(got))
    # Zero mean is exact in theory (martingale hedge gains, matched variance). Per-path means are
    # heavy-tailed and their sd estimate from few paths is noisy (a 60-path run showed t = -0.2;
    # seeds 0-13 alone gave t = -2.1), so the band is 4 SE; the 0.20-IV case shows a premium ~25 SE wide.
    assert abs(got.mean()) < 4 * se


def test_bidask_costs_lower_pnl_by_half_spreads_and_commissions():
    hs = 0.02
    ohlc, chain0 = _world(1, 0.2)
    _, chain1 = _world(1, 0.2, half_spread=hs)
    free = _run(ohlc, chain0, CostModel.free_mid())
    cost = CostModel("bidask", commission_per_contract=0.65, hedge_spread_per_share=0.0,
                     hedge_commission_per_share=0.0, option_fee_per_contract=0.0)
    paid = _run(ohlc, chain1, cost)
    a = free.positions.set_index("entry_date")
    b = paid.positions.set_index("entry_date")
    assert len(a) == len(b)
    expected = (2 * hs * a["contracts"] * 100) + 2 * 0.65 * a["contracts"]
    assert np.allclose(a["pnl_total"] - b["pnl_total"], expected, rtol=1e-9, atol=1e-6)


def test_zero_rates_leave_results_unchanged_by_cash_accounting():
    ohlc, chain = _world(2, 0.2)
    res = _run(ohlc, chain, CostModel.bidask(), r=0.0)
    d = res.daily
    comp = d["pnl_option"] + d["pnl_hedge"] - d["pnl_cost"]
    assert (d["pnl_interest"] == 0).all()
    assert np.allclose(d["pnl_total"], comp, atol=1e-6)
    assert np.allclose(d["pnl_excess"], d["pnl_total"], atol=1e-9)
    # every dollar of portfolio P&L belongs to a position (settled or still marked)
    assert d["pnl_total"].sum() == pytest.approx(res.positions["pnl_total"].sum(), abs=1e-3)
