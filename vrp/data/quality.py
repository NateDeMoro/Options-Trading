"""Per-quote quality flags, a per-day coverage check and the summary table.

Open when changing what counts as a bad quote or reading the quality report. Flags use only
data available at the 15:45 snapshot (including the prior day's volume, never the same day's).
"""
import numpy as np
import pandas as pd

from vrp import config

FLAG_COLUMNS = ["flag_zero", "flag_crossed", "flag_wide", "flag_stale", "flag_parity",
                "flag_nonstandard", "flag_any"]
_CONTRACT = ["ticker", "expiration", "strike", "right"]


def _rate_for(chain: pd.DataFrame, rate) -> pd.Series:
    if np.isscalar(rate):
        return pd.Series(float(rate), index=chain.index)
    r = rate.copy()
    r.index = pd.to_datetime(r.index)
    r = r.sort_index()
    return pd.Series(r.reindex(chain["date"], method="ffill").to_numpy(), index=chain.index
                     ).fillna(0.0)


def _stale(chain: pd.DataFrame) -> pd.Series:
    ordered = chain.sort_values("date")
    g = ordered.groupby(_CONTRACT, sort=False)
    same = ((ordered["bid"] == g["bid"].shift()) & (ordered["ask"] == g["ask"].shift())
            & (ordered["prev_day_volume"] == 0))
    # run length of consecutive unchanged days within each contract (first day counts as 1)
    reset = (~same).astype(int)
    grp = reset.groupby([ordered[c] for c in _CONTRACT], sort=False).cumsum()
    run = same.groupby([ordered[c] for c in _CONTRACT] + [grp], sort=False).cumsum() + 1
    return (run >= config.STALE_DAYS).reindex(chain.index)


def _parity(chain: pd.DataFrame, rate) -> pd.Series:
    r = _rate_for(chain, rate)
    d = chain.assign(_disc=np.exp(-r * chain["dte"] / 365))
    calls = d[d["right"] == "C"].set_index(["date", "ticker", "expiration", "strike"])
    puts = d[d["right"] == "P"].set_index(["date", "ticker", "expiration", "strike"])
    pair = calls.join(puts, suffixes=("_c", "_p"), how="inner")
    out = pd.Series(False, index=chain.index)
    if pair.empty:
        return out
    disc = pair["_disc_c"]
    k = pair.index.get_level_values("strike").to_numpy()
    pair["fwd"] = k + (pair["mid_c"] - pair["mid_p"]) / disc
    pair["width"] = ((pair["ask_c"] - pair["bid_c"]) + (pair["ask_p"] - pair["bid_p"])) / disc
    grp = pair.groupby(level=["date", "ticker", "expiration"])
    pair["med"] = grp["fwd"].transform("median")
    pair["n"] = grp["fwd"].transform("size")
    tol = np.maximum(config.PARITY_WIDTH_MULT * pair["width"], config.PARITY_FORWARD_FLOOR * pair["med"])
    bad = pair[(pair["n"] >= config.MIN_PARITY_STRIKES) & ((pair["fwd"] - pair["med"]).abs() > tol)]
    if bad.empty:
        return out
    bad_keys = set(bad.index)
    keys = pd.MultiIndex.from_frame(chain[["date", "ticker", "expiration", "strike"]])
    return pd.Series(keys.isin(bad_keys), index=chain.index)


def flag_quotes(chain: pd.DataFrame, rate=0.0) -> pd.DataFrame:
    """Use when you need quality flags on a canonical chain (one or many days, one or many tickers).

    rate is a scalar or a Series of continuous rates indexed by date (for the parity discount).
    Returns the chain with boolean flag_* columns and flag_any.
    """
    out = chain.copy()
    if out.empty:
        for c in FLAG_COLUMNS:
            out[c] = pd.Series(dtype=bool)
        return out
    out = out.reset_index(drop=True)
    out["flag_zero"] = (out["bid"] <= 0) | (out["ask"] <= 0)
    out["flag_crossed"] = out["bid"] > out["ask"]
    mid = out["mid"].where(out["mid"] > 0)
    out["flag_wide"] = ((out["ask"] - out["bid"]) / mid > config.MAX_REL_SPREAD).fillna(False)
    out["flag_stale"] = _stale(out)
    out["flag_parity"] = _parity(out, rate)
    if "symbol" in out.columns:
        out["flag_nonstandard"] = out["symbol"] != out["ticker"]
    else:
        out["flag_nonstandard"] = False
    out["flag_any"] = out[FLAG_COLUMNS[:-1]].any(axis=1)
    return out


def coverage_check(chain: pd.DataFrame, trading_days, ticker: str) -> pd.DataFrame:
    """Use when listing trading days with no quotes at all for a ticker."""
    have = set(pd.to_datetime(chain["date"]).dt.normalize()) if not chain.empty else set()
    missing = sorted(pd.Timestamp(d) for d in trading_days if pd.Timestamp(d) not in have)
    return pd.DataFrame({"ticker": ticker, "date": missing})


def summarize(flagged: pd.DataFrame) -> pd.DataFrame:
    """Use when producing the per ticker per year quality_report table."""
    if flagged.empty:
        return pd.DataFrame(columns=["ticker", "year", "n_quotes", "n_days", "median_rel_spread"]
                            + ["share_" + c for c in FLAG_COLUMNS])
    f = flagged.assign(year=pd.to_datetime(flagged["date"]).dt.year,
                       rel_spread=(flagged["ask"] - flagged["bid"]) / flagged["mid"].where(flagged["mid"] > 0))
    agg = {"n_quotes": ("bid", "size"), "n_days": ("date", "nunique"),
           "median_rel_spread": ("rel_spread", "median")}
    for c in FLAG_COLUMNS:
        agg["share_" + c] = (c, "mean")
    return f.groupby(["ticker", "year"]).agg(**agg).reset_index()
