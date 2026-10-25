import numpy as np
import pandas as pd
import pytest

from vrp import signal


def frame(iv, fc, band, ticker="SPY"):
    n = len(iv)
    return pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "ticker": ticker,
                         "iv": iv, "forecast": fc, "band": band})


def test_variants_sign_and_scale_on_hand_example():
    s = signal.compute_signals(frame([0.25], [0.20], [0.05]))
    assert s["spread"].iloc[0] == pytest.approx(0.05)
    assert s["ratio"].iloc[0] == pytest.approx(1.25)
    assert s["band_z"].iloc[0] == pytest.approx(1.0)
    under = signal.compute_signals(frame([0.15], [0.20], [0.05]))
    assert under["spread"].iloc[0] < 0 and under["ratio"].iloc[0] < 1 and under["band_z"].iloc[0] < 0


def test_premium_adjusted_uses_trailing_median():
    n = 6
    iv = [0.22, 0.22, 0.22, 0.22, 0.22, 0.30]
    s = signal.compute_signals(frame(iv, [0.20] * n, [0.04] * n), window=5, min_frac=1.0)
    assert s["premium_z"].iloc[:4].isna().all()  # window not yet filled
    assert s["premium_z"].iloc[4] == pytest.approx(0.0)
    # spreads 0.02 x4 then 0.10 -> median of last 5 = 0.02 -> (0.10 - 0.02) / 0.04
    assert s["premium_z"].iloc[5] == pytest.approx(2.0)


def test_threshold_requires_strictly_above():
    v = pd.Series([0.9, 1.0, 1.1])
    assert signal.sell_flag(v, 1.0).tolist() == [False, False, True]


def test_missing_inputs_give_no_trade():
    s = signal.compute_signals(frame([0.25, 0.25, 0.25], [np.nan, 0.2, 0.2], [0.05, np.nan, 0.05]))
    flags = signal.sell_flag(s["band_z"], 0.0)
    assert flags.tolist() == [False, False, True]
    assert not signal.sell_flag(s["premium_z"], -10).any()  # window never reaches 80% coverage


def test_signals_are_computed_per_ticker():
    a = frame([0.3] * 3, [0.2] * 3, [0.05] * 3, "A")
    b = frame([0.2] * 3, [0.2] * 3, [0.05] * 3, "B")
    s = signal.compute_signals(pd.concat([b, a]), window=2)
    assert s.groupby("ticker")["spread"].mean().round(6).to_dict() == {"A": 0.1, "B": 0.0}
    assert s[s.ticker == "A"]["premium_z"].iloc[1] == pytest.approx(0.0)


def test_single_missing_day_does_not_blank_following_rows():
    n = 30
    f = frame([0.22] * n, [0.20] * n, [0.04] * n).drop(index=10)  # one missing trading day
    s = signal.compute_signals(f, window=10)
    assert s["premium_z"].iloc[10:].notna().all()


def test_window_below_min_coverage_is_nan():
    n = 30
    f = frame([0.22] * n, [0.20] * n, [0.04] * n).drop(index=[10, 11, 12])  # 3 of 10 slots empty
    s = signal.compute_signals(f, window=10)  # 7/10 filled < 80%
    gap_rows = s[(s["date"] > f["date"].iloc[9]) & (s["date"] <= f["date"].iloc[9] + pd.offsets.BDay(7))]
    assert gap_rows["premium_z"].isna().any()
    assert s["premium_z"].iloc[-1] == pytest.approx(0.0)


def test_tz_aware_dates_work_and_duplicates_raise():
    f = frame([0.22] * 20, [0.20] * 20, [0.04] * 20)
    f["date"] = f["date"].dt.tz_localize("UTC")
    assert signal.compute_signals(f, window=5)["premium_z"].notna().any()
    with pytest.raises(ValueError, match="one row per"):
        signal.compute_signals(pd.concat([f, f]), window=5)
