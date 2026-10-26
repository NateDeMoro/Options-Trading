"""Black-Scholes pricing, implied vol, implied forward, 15:45 spot and constant-maturity ATM IV.

Open when changing how IV, the forward or the hedge spot are derived from a day's chain.
Everything prices off the implied forward (dividends only enter the 15:45 spot back-out, estimated
from the median of the last four paid dividends); time is calendar
days / 365 and rates are continuous, matching vrp/data/quality.py. The 30-day IV interpolates
total variance in trading-day time (holiday-aware when a calendar is given), so a weekend does not
count as variance-bearing time.
"""
import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from vrp import config
from vrp.data.calendar import TradingCalendar

_SIGMA_LO, _SIGMA_HI = 1e-4, 5.0
_SQRT2 = math.sqrt(2.0)


def _ncdf(x: float) -> float:
    """Scalar normal CDF via erfc (about 20x faster than scipy's norm.cdf in the IV root finder)."""
    return 0.5 * math.erfc(-x / _SQRT2)


def bs_price(F: float, K: float, T: float, sigma: float, r: float, right: str) -> float:
    """Use when pricing a European option on forward F with discounting at continuous rate r."""
    disc = math.exp(-r * T)
    if T <= 0 or sigma <= 0:
        intrinsic = max(F - K, 0.0) if right == "C" else max(K - F, 0.0)
        return disc * intrinsic
    sd = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    if right == "C":
        return disc * (F * _ncdf(d1) - K * _ncdf(d2))
    return disc * (K * _ncdf(-d2) - F * _ncdf(-d1))


def bs_vega(F: float, K: float, T: float, sigma: float, r: float) -> float:
    """Use when you need price sensitivity to vol (same for calls and puts)."""
    sd = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sd * sd) / sd
    return math.exp(-r * T) * F * norm.pdf(d1) * math.sqrt(T)


def implied_vol(price: float, F: float, K: float, T: float, r: float, right: str) -> float:
    """Use when inverting a price to vol; NaN if below intrinsic, above the bound or T <= 0."""
    if not (T > 0 and price > 0 and F > 0 and K > 0):
        return float("nan")
    disc = math.exp(-r * T)
    intrinsic = disc * (max(F - K, 0.0) if right == "C" else max(K - F, 0.0))
    upper = disc * (F if right == "C" else K)
    if price <= intrinsic + 1e-12 or price >= upper:
        return float("nan")

    def f(s):
        return bs_price(F, K, T, s, r, right) - price

    if f(_SIGMA_LO) > 0 or f(_SIGMA_HI) < 0:
        return float("nan")
    return brentq(f, _SIGMA_LO, _SIGMA_HI, xtol=1e-10)


def usable_quotes(chain: pd.DataFrame) -> pd.DataFrame:
    """Use when dropping quotes that cannot be priced: flagged, non-positive bid or crossed."""
    ok = (chain["bid"] > 0) & (chain["ask"] >= chain["bid"])
    if "flag_any" in chain.columns:
        ok &= ~chain["flag_any"].astype(bool)
    return chain[ok]


def implied_forward(expiry_quotes: pd.DataFrame, r: float, T: float, n_strikes: int = 3
                    ) -> float:
    """Use when you need an expiry's forward from put-call parity at the strikes nearest the money.

    The money strikes are those with the smallest |call - put| mid; the forward is the median of
    K + (C - P) / discount over them. NaN when no strike has both legs.
    """
    q = expiry_quotes.drop_duplicates(["strike", "right"])
    c = q[q["right"] == "C"].set_index("strike")["mid"]
    p = q[q["right"] == "P"].set_index("strike")["mid"]
    both = c.index.intersection(p.index)
    if len(both) == 0:
        return float("nan")
    diff = c[both] - p[both]
    near = diff.abs().nsmallest(n_strikes).index
    disc = math.exp(-r * T)
    return float(np.median([k + diff[k] / disc for k in near]))


def spot_from_forward(forward: float, r: float, T: float, dividends=()) -> float:
    """Use when backing the spot out of a forward: S = F*exp(-rT) + PV(dividends before expiry).

    dividends: iterable of (years_to_ex_date, amount) for ex-dates before the expiry.
    """
    pv = sum(a * math.exp(-r * t) for t, a in dividends)
    return forward * math.exp(-r * T) + pv


def _estimated_dividends(dividends: pd.Series | None, start: pd.Timestamp, end: pd.Timestamp):
    """Use when listing dividends to add back to spot: the schedule's ex-dates in (start, end].

    The ex-date morning is already past at the 15:45 snapshot. Ex-dates are published in advance
    but the amount is not known, so each is estimated by the median of the last four regular
    dividends already paid as of `start` (ex-date on or before it; fewer when fewer exist), which
    keeps one irregular payment from carrying into the next quarter; with none paid yet the
    dividend is ignored. Pass the series without OCC-adjusted specials (spot_dividends). The
    realized future amount is never used.
    """
    if dividends is None or len(dividends) == 0:
        return []
    past = dividends[dividends.index <= start]
    if past.empty:
        return []
    est = float(past.iloc[-4:].median())
    d = dividends[(dividends.index > start) & (dividends.index <= end)]
    return [((i - start).days / config.DAYS_PER_YEAR, est) for i in d.index]


def trading_days_after(start, end, calendar: TradingCalendar | None = None) -> int:
    """Use for the number of trading days in (start, end]; weekdays only without a calendar.

    Closures count only if known on `start` (calendar.known_closes): an unscheduled closure is not
    a holiday for snapshot dates before it was announced."""
    holidays = [] if calendar is None else sorted(
        np.datetime64(pd.Timestamp(d).date()) for d in calendar.known_closes(start))
    s = np.datetime64((pd.Timestamp(start) + pd.Timedelta(days=1)).date())
    e = np.datetime64((pd.Timestamp(end) + pd.Timedelta(days=1)).date())
    return int(np.busday_count(s, e, holidays=holidays))


def atm_iv_by_expiry(day: pd.DataFrame, r: float, calendar: TradingCalendar | None = None
                     ) -> pd.DataFrame:
    """Use when you need each expiry's implied forward and ATM IV for one date's chain.

    ATM IV interpolates (linear in strike) between the nearest out-of-the-money put below the
    forward and the nearest out-of-the-money call at or above it; NaN if either side is missing.
    Returns columns expiration, dte, T, forward, atm_iv, tdays sorted by dte; tdays counts the
    trading days after the date through the expiry (see trading_days_after).
    """
    rows = []
    q = usable_quotes(day)
    for exp, g in q.groupby("expiration"):
        dte = int(g["dte"].iloc[0])
        T = dte / config.DAYS_PER_YEAR
        if T <= 0:
            continue
        F = implied_forward(g, r, T)
        iv = float("nan")
        if np.isfinite(F):
            puts = g[(g["right"] == "P") & (g["strike"] < F)]
            calls = g[(g["right"] == "C") & (g["strike"] >= F)]
            if len(puts) and len(calls):
                pk = puts.loc[puts["strike"].idxmax()]
                ck = calls.loc[calls["strike"].idxmin()]
                ivp = implied_vol(pk["mid"], F, pk["strike"], T, r, "P")
                ivc = implied_vol(ck["mid"], F, ck["strike"], T, r, "C")
                if np.isfinite(ivp) and np.isfinite(ivc):
                    w = (F - pk["strike"]) / (ck["strike"] - pk["strike"])
                    iv = ivp + w * (ivc - ivp)
        rows.append({"expiration": exp, "dte": dte, "T": T, "forward": F, "atm_iv": iv,
                     "tdays": trading_days_after(g["date"].iloc[0], exp, calendar)})
    return pd.DataFrame(rows, columns=["expiration", "dte", "T", "forward", "atm_iv", "tdays"]
                        ).sort_values("dte").reset_index(drop=True)


def snapshot_spot(term: pd.DataFrame, date, r: float, dividends: pd.Series | None = None,
                  min_dte: int = config.SPOT_MIN_DTE, n_expiries: int = config.SPOT_N_EXPIRIES) -> float:
    """Use when you need the 15:45 spot used for hedging and marking.

    The median, over up to `n_expiries` nearest expiries with at least `min_dte` calendar days to
    expiry, of the spot backed out of each implied forward (discounted forward plus the present
    value of ex-dividend payments before that expiry, each estimated from the median of the last four
    dividends already paid; see _estimated_dividends). Expiries closer than `min_dte` days carry the noisy
    early-exercise premium of near-the-money American options, so they are skipped; if none is
    far enough, the nearest expiry with any days left is used.
    """
    date = pd.Timestamp(date)
    t = term[term["forward"].notna()]
    far = t[t["dte"] >= min_dte].head(n_expiries)
    if far.empty:
        far = t[t["dte"] >= 1].head(1)
    spots = [spot_from_forward(row["forward"], r, row["T"],
                               _estimated_dividends(dividends, date, pd.Timestamp(row["expiration"])))
             for _, row in far.iterrows()]
    return float(np.median(spots)) if spots else float("nan")


def constant_maturity_iv(term: pd.DataFrame, target_days: int = config.IV_TARGET_DAYS,
                         target_tdays: int | None = None) -> float:
    """Use when you need constant-maturity ATM IV: linear in total variance between expiries.

    Needs one expiry at or below and one at or above target_days (no extrapolation), else NaN.
    Total variance (IV^2 x calendar-year time) is interpolated linearly in trading-day time when
    `target_tdays` and the term's `tdays` are given and annualized as w * 252 / target_tdays (the
    HAR forecast's units, so a constant true vol gives the same IV30 on every weekday); otherwise
    it is interpolated and annualized in calendar days.
    """
    t = term.dropna(subset=["atm_iv"])
    if t.empty:
        return float("nan")
    use_td = target_tdays is not None and "tdays" in t
    exact = t[t["dte"] == target_days]
    if len(exact):
        a = exact.iloc[0]
        if not use_td:
            return float(a["atm_iv"])
        return float(math.sqrt(a["atm_iv"] ** 2 * a["T"] * config.TRADING_DAYS / target_tdays))
    lo, hi = t[t["dte"] < target_days], t[t["dte"] > target_days]
    if lo.empty or hi.empty:
        return float("nan")
    a, b = lo.iloc[-1], hi.iloc[0]
    wa, wb = a["atm_iv"] ** 2 * a["T"], b["atm_iv"] ** 2 * b["T"]
    if use_td:
        frac = (target_tdays - a["tdays"]) / (b["tdays"] - a["tdays"])
        w = wa + (wb - wa) * frac
        return float(math.sqrt(w * config.TRADING_DAYS / target_tdays))  # trading-day units, as HAR
    Tt = target_days / config.DAYS_PER_YEAR
    frac = (Tt - a["T"]) / (b["T"] - a["T"])
    w = wa + (wb - wa) * frac
    return float(math.sqrt(w / Tt))


def iv30_for_day(day: pd.DataFrame, date, r: float, dividends: pd.Series | None = None,
                 calendar: TradingCalendar | None = None) -> dict:
    """Use when you need one date's 30-day ATM IV and 15:45 spot from its chain."""
    term = atm_iv_by_expiry(day, r, calendar)
    target = trading_days_after(date, pd.Timestamp(date) + pd.Timedelta(days=config.IV_TARGET_DAYS),
                                calendar)
    return {"iv30": constant_maturity_iv(term, target_tdays=target), "spot": snapshot_spot(term, date, r, dividends),
            "n_expiries": int(term["atm_iv"].notna().sum())}
