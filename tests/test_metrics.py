import numpy as np
import pandas as pd
import pytest

from vrp import config
from vrp.analysis import metrics


def _s(values, start="2020-01-06"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_sharpe_annualizes_by_sqrt_252():
    r = _s([0.01, -0.01, 0.02, 0.0])
    expected = r.mean() / r.std(ddof=1) * np.sqrt(252)
    assert metrics.sharpe(r) == pytest.approx(expected)


def test_sharpe_of_constant_series_is_nan():
    assert np.isnan(metrics.sharpe(_s([0.0, 0.0, 0.0])))


def test_max_drawdown_and_duration_hand_values():
    # equity (cumsum): .02 .01 -.01 .02 .03 -> peak .02 then trough -.01 (dd -.03), recovers at 4th day
    r = _s([0.02, -0.01, -0.02, 0.03, 0.01])
    dd, dur = metrics.max_drawdown(r)
    assert dd == pytest.approx(-0.03)
    assert dur == 2  # two observations below the prior peak (days 2 and 3)


def test_drawdown_of_flat_series_is_zero():
    dd, dur = metrics.max_drawdown(_s([0.0] * 5))
    assert dd == 0.0 and dur == 0


def test_drawdown_duration_counts_open_drawdown():
    dd, dur = metrics.max_drawdown(_s([0.01, -0.01, -0.01, -0.01]))
    assert dur == 3


def test_cvar_is_mean_of_worst_tail():
    r = _s(list(range(-9, 11)))  # 20 values; worst 5% is exactly the lowest one
    assert metrics.cvar(r, 0.05) == -9
    assert metrics.cvar(r, 0.10) == pytest.approx(-8.5)


def test_worst_day_week_month():
    idx = pd.to_datetime(["2020-01-06", "2020-01-07", "2020-01-13", "2020-02-03"])
    r = pd.Series([-0.01, -0.02, 0.01, -0.005], index=idx)
    w = metrics.worst_periods(r)
    assert w["worst_day"] == pytest.approx(-0.02)
    assert w["worst_week"] == pytest.approx(-0.03)  # week of 2020-01-06
    assert w["worst_month"] == pytest.approx(-0.02)  # January: -0.01 - 0.02 + 0.01


def test_summarize_turnover_open_share_and_margin_flag():
    n = 10
    idx = pd.bdate_range("2020-01-06", periods=n)
    df = pd.DataFrame({
        "date": idx, "ret_excess": np.linspace(-0.001, 0.002, n), "ret_total": 0.001,
        "n_open": [0, 0, 1, 1, 1, 1, 1, 1, 1, 1], "hedge_notional": 100_000.0,
        "option_notional": 0.0, "margin": [0.0] * 5 + [1_500_000.0] * 5, "n_model_marks": 0,
    })
    s = metrics.summarize(df, capital=1_000_000.0)
    assert s["share_days_open"] == pytest.approx(0.8)
    assert s["peak_margin_share"] == pytest.approx(1.5) and s["margin_over_capital"]
    # 10 days * 100k / 1m capital over 10/252 years
    assert s["turnover_annual"] == pytest.approx(1.0 / (10 / 252))
    assert s["n_days"] == n and s["ann_return"] == pytest.approx(df["ret_excess"].mean() * 252)


def test_summarize_margin_under_capital_not_flagged():
    df = pd.DataFrame({"date": pd.bdate_range("2020-01-06", periods=3), "ret_excess": [0.0, 0.01, -0.01],
                       "ret_total": 0.0, "n_open": 1, "hedge_notional": 0.0, "option_notional": 0.0,
                       "margin": 100_000.0, "n_model_marks": 0})
    assert not metrics.summarize(df, capital=1_000_000.0)["margin_over_capital"]


def test_capital_for_combined_scales_with_tickers():
    assert metrics.capital_for("XLE") == config.CAPITAL_PER_TICKER
    assert metrics.capital_for("COMBINED") == config.CAPITAL_PER_TICKER * len(config.COMBINED_TICKERS)


def test_summarize_worst_week_and_month_use_dates_not_row_positions():
    idx = pd.bdate_range("2020-01-06", periods=60)
    r = np.r_[np.full(10, -0.01), np.full(50, 0.01)]
    df = pd.DataFrame({"date": idx, "ret_excess": r, "n_open": 1, "hedge_notional": 1.0,
                       "option_notional": 1.0, "margin": 1.0}).reset_index(drop=True)
    s = metrics.summarize(df, capital=1e6)
    assert s["worst_week"] == pytest.approx(-0.05) and s["worst_month"] != pytest.approx(s["total_return"])


def test_summarize_uses_per_date_capital_column_for_turnover_and_margin():
    idx = pd.bdate_range("2020-01-06", periods=2)
    df = pd.DataFrame({"date": idx, "ret_excess": [0.001, 0.002], "ret_total": 0.0, "n_open": 1,
                       "hedge_notional": 600_000.0, "option_notional": 0.0,
                       "margin": [1_000_000.0, 1_500_000.0], "capital": [2_000_000.0, 3_000_000.0],
                       "n_model_marks": 0})
    s = metrics.summarize(df, capital=3_000_000.0)
    assert s["turnover_annual"] == pytest.approx((0.3 + 0.2) / (2 / 252))  # not 1.2m / 3m
    assert s["peak_margin_share"] == pytest.approx(0.5)  # max(1/2, 1.5/3)


def test_summarize_rows_with_nan_capital_fall_back_to_scalar_capital():
    idx = pd.bdate_range("2020-01-06", periods=2)
    df = pd.DataFrame({"date": idx, "ret_excess": [0.001, 0.002], "ret_total": 0.0, "n_open": 1,
                       "hedge_notional": 500_000.0, "option_notional": 0.0,
                       "margin": [500_000.0, 250_000.0], "capital": np.nan, "n_model_marks": 0})
    s = metrics.summarize(df, capital=1_000_000.0)  # a per-ticker row in a frame with COMBINED rows
    assert s["peak_margin_share"] == pytest.approx(0.5) and np.isfinite(s["turnover_annual"])


def test_vol_matched_tail_scales_to_the_target_volatility():
    rng = np.random.default_rng(0)
    r = _s(rng.normal(0.0, 0.002, 300))
    target = metrics.ann_vol(r) * 4.7
    vm = metrics.vol_matched_tail(r, target)
    assert vm["vm_scale"] == pytest.approx(4.7)
    assert vm["vm_cvar_5"] == pytest.approx(4.7 * metrics.cvar(r, 0.05))
    assert vm["vm_max_drawdown"] == pytest.approx(4.7 * metrics.max_drawdown(r)[0])
    assert vm["vm_worst_day"] == pytest.approx(4.7 * r.min())
    assert np.isnan(metrics.vol_matched_tail(_s([0.0] * 10), 0.1)["vm_scale"])  # no volatility to scale


def test_part_time_strategy_looks_safer_at_actual_exposure_but_not_at_matched_volatility():
    rng = np.random.default_rng(1)
    full = rng.normal(0.0, 0.004, 500)
    part = np.where(rng.random(500) < 0.2, full, 0.0)  # in the market a fifth of the time
    idx = pd.bdate_range("2020-01-06", periods=500)
    mk = lambda x, n: pd.DataFrame({"date": idx, "ret_excess": x, "n_open": n, "hedge_notional": 1.0,
                                    "option_notional": 1.0, "margin": 1.0})
    always, filt = mk(full, 21), mk(part, 4)
    target = metrics.ann_vol(always["ret_excess"])
    s_f = metrics.summarize(filt, 1e6, target_vol=target)
    s_a = metrics.summarize(always, 1e6, target_vol=target)
    assert s_f["mean_open"] == 4 and s_a["mean_open"] == 21
    assert abs(s_f["cvar_5"]) < abs(s_a["cvar_5"])  # looks safer at actual exposure
    assert s_a["vm_scale"] == pytest.approx(1.0) and s_f["vm_scale"] > 2.0
    assert abs(s_f["vm_cvar_5"]) > abs(s_f["cvar_5"])
    assert "vm_cvar_5" not in metrics.summarize(filt, 1e6)  # only with a target
