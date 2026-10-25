import math

import pandas as pd
import pytest

from vrp.data import fetch_rates


def test_discount_quote_converts_to_continuous_rate():
    # 5% discount basis on a 91-day bill: price = 1 - 0.05 * 91 / 360
    price = 1 - 0.05 * 91 / 360
    expected = -math.log(price) / (91 / 365)
    got = fetch_rates.discount_to_continuous(pd.Series([5.0])).iloc[0]
    assert got == pytest.approx(expected)
    assert got == pytest.approx(0.0510, abs=1e-4)


def test_missing_values_are_forward_filled():
    raw = pd.DataFrame({
        "observation_date": ["2020-01-01", "2020-01-02", "2020-01-03"],
        "DTB3": ["1.50", ".", "1.60"],
    })
    out = fetch_rates.clean_fred(raw)
    assert out.loc[pd.Timestamp("2020-01-02"), "dtb3"] == pytest.approx(1.50)
    assert out.loc[pd.Timestamp("2020-01-03"), "dtb3"] == pytest.approx(1.60)
    assert (out["rate"] > 0).all()


def test_rates_cached(tmp_path):
    calls = []

    def dl():
        calls.append(1)
        return pd.DataFrame({"DATE": ["2020-01-01"], "DTB3": ["1.5"]})

    fetch_rates.fetch_rates(tmp_path / "r.parquet", downloader=dl)
    out = fetch_rates.fetch_rates(tmp_path / "r.parquet", downloader=dl)
    assert len(calls) == 1 and len(out) == 1
