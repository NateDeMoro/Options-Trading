import pandas as pd
import pytest

from tests.fixtures.frames import raw_eod, raw_quote_row, raw_quotes
from vrp.data import schema

DAY = pd.Timestamp("2020-01-02")


def _raw():
    return raw_quotes([
        raw_quote_row(strike=50.0, right="CALL", bid=1.0, ask=1.2),
        raw_quote_row(strike=50.0, right="PUT", bid=0.9, ask=1.1),
    ])


def test_normalize_maps_columns_and_computes_mid_and_dte():
    out = schema.normalize_thetadata(_raw(), "XLE", DAY)
    assert list(out.columns[:13]) == schema.CANONICAL_COLUMNS
    row = out[out.right == "C"].iloc[0]
    assert row["mid"] == pytest.approx(1.1)
    assert row["dte"] == 15
    assert row["ticker"] == "XLE"
    assert row["date"] == DAY
    assert row["quote_time"] == pd.Timestamp("2020-01-02 15:44:30-05:00")
    assert row["bid_size"] == 10 and row["ask_size"] == 12


def test_normalize_rejects_missing_required_columns():
    with pytest.raises(ValueError, match="missing"):
        schema.normalize_thetadata(_raw().drop(columns=["bid"]), "XLE", DAY)


def test_right_normalized_to_c_and_p():
    out = schema.normalize_thetadata(_raw(), "XLE", DAY)
    assert set(out.right) == {"C", "P"}


def test_volume_is_prior_day_end_of_day_volume():
    eod = raw_eod([("2020-01-17", 50.0, "CALL", 500), ("2020-01-17", 50.0, "PUT", 7)])
    out = schema.normalize_thetadata(_raw(), "XLE", DAY, prev_eod=eod)
    assert "volume" not in out.columns
    assert out.set_index("right")["prev_day_volume"].to_dict() == {"C": 500, "P": 7}


def test_contract_missing_from_prior_eod_gets_nan_volume():
    eod = raw_eod([("2020-01-17", 50.0, "CALL", 500)])
    out = schema.normalize_thetadata(_raw(), "XLE", DAY, prev_eod=eod).set_index("right")
    assert out.loc["C", "prev_day_volume"] == 500
    assert pd.isna(out.loc["P", "prev_day_volume"])


def test_empty_input_gives_empty_canonical_frame():
    out = schema.normalize_thetadata(raw_quotes([]), "XLE", DAY)
    assert out.empty and list(out.columns[:13]) == schema.CANONICAL_COLUMNS
