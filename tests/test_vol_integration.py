import numpy as np
import pandas as pd
import pytest

from tests.synthetic import bs_chain, gbm_ohlc
from vrp import config
from vrp.vol import build, implied, walkforward

H = config.HAR_HORIZON
OHLC = gbm_ohlc(1400, vol=0.18, seed=11)


def test_forecasts_exist_only_after_min_training_and_gap():
    fc = walkforward.walk_forward(OHLC).forecasts["har_forecast"]
    first = OHLC.index.get_loc(fc.first_valid_index())
    assert fc.iloc[:first].isna().all()
    # 3y of usable rows + the 22-row feature warm-up + the 21-row gap + the refit-month wait
    assert first >= config.HAR_MIN_TRAIN_ROWS + 22 + H - 1
    assert fc.iloc[first:].notna().all()


def test_forecast_for_day_t_unchanged_when_day_t_close_altered():
    base = walkforward.walk_forward(OHLC).forecasts
    t = base["har_forecast"].dropna().index[150]
    alt = OHLC.copy()
    alt.loc[t, ["close", "high", "low"]] *= 1.2
    new = walkforward.walk_forward(alt).forecasts
    assert new.loc[t, "har_forecast"] == base.loc[t, "har_forecast"]
    assert new.loc[t, "error_band"] == base.loc[t, "error_band"] or (
        np.isnan(new.loc[t, "error_band"]) and np.isnan(base.loc[t, "error_band"]))
    nxt = base.index[base.index.get_loc(t) + 1]
    assert new.loc[nxt, "har_forecast"] != base.loc[nxt, "har_forecast"]


def test_har_forecast_level_is_plausible_on_constant_vol_gbm():
    fc = walkforward.walk_forward(OHLC).forecasts["har_forecast"].dropna()
    assert 0.12 < fc.mean() < 0.26


def test_iv_recovered_from_synthetic_chain():
    day = bs_chain("2020-03-02", 100.0, 0.21, [21, 45], np.arange(80, 121, 2.5), r=0.02)
    assert implied.iv30_for_day(day, "2020-03-02", 0.02)["iv30"] == pytest.approx(0.21, abs=1e-6)


def test_build_run_writes_outputs_before_holdout_only(tmp_path):
    holdout = OHLC.index[1300]
    und = tmp_path / "und"
    und.mkdir()
    ohlc = OHLC.assign(dividends=0.0, splits=0.0, close_traded=OHLC["close"])
    ohlc.to_parquet(und / "SPY.parquet")
    pd.DataFrame({"dtb3": 1.0, "rate": 0.01}, index=OHLC.index).to_parquet(tmp_path / "rates.parquet")
    dates = list(OHLC.index[1100:1110]) + [OHLC.index[1310]]  # last one is after the holdout
    chain = pd.concat([bs_chain(d, OHLC.loc[d, "close"], 0.2, [21, 45], np.arange(60, 141, 2.5),
                                r=0.01, ticker="SPY") for d in dates])
    (tmp_path / "chains").mkdir()
    chain.to_parquet(tmp_path / "chains" / "SPY.parquet")
    table = build.run(["SPY"], holdout=holdout, chains_dir=tmp_path / "chains",
                      underlying_dir=und, rates_path=tmp_path / "rates.parquet",
                      forecasts_path=tmp_path / "fc.parquet", iv30_path=tmp_path / "iv.parquet",
                      eval_path=tmp_path / "eval.csv")
    fc, iv = pd.read_parquet(tmp_path / "fc.parquet"), pd.read_parquet(tmp_path / "iv.parquet")
    assert fc["date"].max() < holdout and iv["date"].max() < holdout
    assert len(iv) == 10 and np.allclose(iv["iv30"], 0.2, atol=1e-5)
    assert np.allclose(iv["spot"], OHLC.loc[iv["date"], "close"].to_numpy(), atol=1e-6)
    assert set(table["model"]) == {"har", "rv21", "iv30"}
    assert pd.read_csv(tmp_path / "eval.csv").shape[0] == 3


def test_missing_rates_file_raises(tmp_path):
    und = tmp_path / "und"
    und.mkdir()
    OHLC.assign(dividends=0.0, splits=0.0, close_traded=OHLC["close"]).to_parquet(und / "SPY.parquet")
    (tmp_path / "chains").mkdir()
    d = OHLC.index[1100]
    bs_chain(d, OHLC.loc[d, "close"], 0.2, [21, 45], np.arange(60, 141, 2.5), r=0.01,
             ticker="SPY").to_parquet(tmp_path / "chains" / "SPY.parquet")
    with pytest.raises(FileNotFoundError, match="rates file"):
        build.run(["SPY"], chains_dir=tmp_path / "chains", underlying_dir=und,
                  rates_path=tmp_path / "nope.parquet", forecasts_path=tmp_path / "fc.parquet",
                  iv30_path=tmp_path / "iv.parquet", eval_path=tmp_path / "eval.csv")


def test_rate_before_first_observation_raises():
    d = OHLC.index[1100]
    chain = bs_chain(d, 100.0, 0.2, [21, 45], np.arange(80, 121, 2.5), r=0.01)
    late = pd.Series([0.01], index=[d + pd.Timedelta(days=5)])
    with pytest.raises(ValueError, match="no risk-free rate"):
        build.build_iv30(chain, late)
    with pytest.raises(ValueError, match="no risk-free rate"):
        build.build_iv30(chain, pd.Series(dtype=float))


def test_post_holdout_dividend_is_used_for_late_chain_but_no_post_holdout_prices(tmp_path):
    holdout = OHLC.index[1300]
    und = tmp_path / "und"
    und.mkdir()
    ex = OHLC.index[1304]  # ex-dividend after the holdout, before the 21-day expiry
    ohlc = OHLC.assign(dividends=0.0, splits=0.0, close_traded=OHLC["close"])
    ohlc.loc[ex, "dividends"] = 0.5
    ohlc.to_parquet(und / "SPY.parquet")
    pd.DataFrame({"dtb3": 1.0, "rate": 0.01}, index=OHLC.index).to_parquet(tmp_path / "rates.parquet")
    d = OHLC.index[1297]
    div_days = (ex - d).days
    spot = float(OHLC.loc[d, "close"])
    (tmp_path / "chains").mkdir()
    bs_chain(d, spot, 0.2, [21, 45], np.arange(60, 141, 2.5), r=0.01, ticker="SPY",
             dividends=[(div_days, 0.5)]).to_parquet(tmp_path / "chains" / "SPY.parquet")
    build.run(["SPY"], holdout=holdout, chains_dir=tmp_path / "chains", underlying_dir=und,
              rates_path=tmp_path / "rates.parquet", forecasts_path=tmp_path / "fc.parquet",
              iv30_path=tmp_path / "iv.parquet", eval_path=tmp_path / "eval.csv")
    iv, fc = pd.read_parquet(tmp_path / "iv.parquet"), pd.read_parquet(tmp_path / "fc.parquet")
    assert iv["spot"].iloc[0] == pytest.approx(spot, abs=1e-6)  # fails by ~0.5 without the dividend
    assert fc["date"].max() < holdout and iv["date"].max() < holdout
