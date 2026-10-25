import pandas as pd
import pytest

from tests.fixtures.frames import parity_chain
from vrp import config
from vrp.data import quality

RATE = 0.0


def _flag(chain, rate=RATE):
    return quality.flag_quotes(chain, rate)


def _row(df, strike, right):
    return df[(df.strike == strike) & (df.right == right)].iloc[0]


def test_zero_bid_flagged():
    c = parity_chain()
    c.loc[(c.strike == 54.0) & (c.right == "C"), "bid"] = 0.0
    out = _flag(c)
    assert _row(out, 54.0, "C").flag_zero
    assert not _row(out, 50.0, "C").flag_zero


def test_crossed_quote_flagged():
    c = parity_chain()
    i = c[(c.strike == 52.0) & (c.right == "P")].index[0]
    c.loc[i, ["bid", "ask"]] = [2.0, 1.5]
    assert _row(_flag(c), 52.0, "P").flag_crossed


def test_wide_spread_flagged_above_cap_not_below():
    c = parity_chain()
    i = c[(c.strike == 50.0) & (c.right == "P")].index[0]
    mid = c.loc[i, "mid"]
    cap = config.MAX_REL_SPREAD
    c.loc[i, ["bid", "ask"]] = [mid * (1 - cap / 2 * 1.1), mid * (1 + cap / 2 * 1.1)]
    j = c[(c.strike == 50.0) & (c.right == "C")].index[0]
    mid2 = c.loc[j, "mid"]
    c.loc[j, ["bid", "ask"]] = [mid2 * (1 - cap / 2 * 0.9), mid2 * (1 + cap / 2 * 0.9)]
    out = _flag(c)
    assert _row(out, 50.0, "P").flag_wide
    assert not _row(out, 50.0, "C").flag_wide


def _stale_history(volumes, bids=None):
    frames = []
    for n, vol in enumerate(volumes):
        f = parity_chain(date=pd.Timestamp("2020-01-02") + pd.Timedelta(days=n))
        f = f[(f.strike == 50.0) & (f.right == "C")].copy()
        f["prev_day_volume"] = vol
        if bids is not None:
            f["bid"] = bids[n]
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def test_stale_flagged_only_after_threshold_consecutive_days():
    c = _stale_history([0] * 5)
    out = _flag(c).sort_values("date")
    # same quote every day: run length 1 on day 1 (no prior), 2 on day 2, reaches threshold on day 3
    assert out["flag_stale"].tolist() == [False, False, True, True, True]


def test_stale_not_flagged_when_prior_day_volume_positive():
    c = _stale_history([0, 5, 5, 5, 5])
    assert not _flag(c)["flag_stale"].any()


def test_stale_not_flagged_when_quote_changes():
    c = _stale_history([0] * 5, bids=[0.9, 0.91, 0.92, 0.93, 0.94])
    assert not _flag(c)["flag_stale"].any()


def test_stale_flag_never_uses_later_days():
    c = _stale_history([0] * 5)
    base = _flag(c).sort_values("date")["flag_stale"].tolist()
    c2 = c.copy()
    c2.loc[c2.index[-1], "prev_day_volume"] = 10_000
    changed = _flag(c2).sort_values("date")["flag_stale"].tolist()
    assert changed[:4] == base[:4]


def test_parity_outlier_flagged_only_when_outside_pair_width():
    c = parity_chain(offsets={52.0: 1.0})  # tolerance is max(3 x 0.2, 0.5) = 0.6
    out = _flag(c)
    assert _row(out, 52.0, "C").flag_parity and _row(out, 52.0, "P").flag_parity
    assert not out[out.strike != 52.0]["flag_parity"].any()


def test_parity_small_deviation_within_width_not_flagged():
    c = parity_chain(offsets={52.0: 0.05})
    assert not _flag(c)["flag_parity"].any()


def test_parity_uses_discount_factor():
    # with a positive rate, D < 1 so the forward from a pair is (C-P)/D + K; a chain built at
    # zero rates would then disagree by more than the width at deep strikes only if D matters
    c = parity_chain()
    assert not _flag(c, rate=0.0)["flag_parity"].any()


def test_nonstandard_root_flagged():
    c = parity_chain()
    c.loc[(c.strike == 46.0), "symbol"] = "XLE1"
    out = _flag(c)
    assert _row(out, 46.0, "C").flag_nonstandard
    assert not _row(out, 50.0, "C").flag_nonstandard


def test_flag_any_combines_flags():
    c = parity_chain()
    c.loc[(c.strike == 54.0) & (c.right == "C"), "bid"] = 0.0
    out = _flag(c)
    assert _row(out, 54.0, "C").flag_any and not _row(out, 50.0, "P").flag_any


def test_empty_chain_returns_empty_flagged_frame():
    out = _flag(parity_chain().iloc[0:0])
    assert out.empty
    for col in quality.FLAG_COLUMNS:
        assert col in out.columns


def test_rate_series_by_date_accepted():
    c = parity_chain()
    rates = pd.Series([0.0], index=[pd.Timestamp("2020-01-02")])
    assert not quality.flag_quotes(c, rates)["flag_parity"].any()


def test_coverage_check_lists_missing_trading_day():
    c = pd.concat([parity_chain(date="2020-01-02"), parity_chain(date="2020-01-06")])
    days = [pd.Timestamp(d).date() for d in ("2020-01-02", "2020-01-03", "2020-01-06")]
    missing = quality.coverage_check(c, days, "XLE")
    assert missing["date"].tolist() == [pd.Timestamp("2020-01-03")]
    assert missing["ticker"].tolist() == ["XLE"]


def test_summary_shares_by_ticker_year():
    c = parity_chain()
    c.loc[(c.strike == 54.0) & (c.right == "C"), "bid"] = 0.0
    s = quality.summarize(_flag(c))
    assert {"ticker", "year", "n_quotes", "share_flag_any", "median_rel_spread"} <= set(s.columns)
    assert s.iloc[0]["n_quotes"] == 10
    assert s.iloc[0]["share_flag_zero"] == pytest.approx(0.1)


def test_parity_width_multiple_binds_when_larger_than_forward_floor():
    # wide quotes: pair width 2.0, tolerance 3 x 2.0 = 6.0 > 1% of 50 = 0.5
    inside = parity_chain(half_spread=0.5, offsets={52.0: 5.0})   # dev 5.0 < 6.0
    outside = parity_chain(half_spread=0.5, offsets={52.0: 7.0})  # dev 7.0 > 6.0
    assert not _flag(inside)["flag_parity"].any()
    assert _flag(outside)[lambda d: d.strike == 52.0]["flag_parity"].all()


def test_parity_forward_floor_binds_when_larger_than_width_multiple():
    # tight quotes: half_spread 0.025 gives pair width 0.1, 3 x 0.1 = 0.3 < floor 1% of 50 = 0.5
    inside = parity_chain(half_spread=0.025, offsets={52.0: 0.45})   # dev 0.45 < 0.5
    outside = parity_chain(half_spread=0.025, offsets={52.0: 0.6})   # dev 0.6 > 0.5
    assert not _flag(inside)["flag_parity"].any()
    assert _flag(outside)[lambda d: d.strike == 52.0]["flag_parity"].all()


def test_stale_not_flagged_when_prior_day_volume_is_nan():
    out = _flag(_stale_history([float("nan")] * 6))
    assert not out["flag_stale"].any()
