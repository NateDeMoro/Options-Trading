import numpy as np
import pytest
import pandas as pd

from vrp.analysis import figures


def _daily(n=300, n_random=5):
    idx = pd.bdate_range("2019-01-02", periods=n)
    rng = np.random.default_rng(0)
    frames = []
    pid = "fill=bidask|frac=0.5|comm=0.65|hspread=0.01|hedge_every=1"
    for name, extra in [("always", ""), ("filtered", "band_z>1.0")] + [
            ("random", f"band_z>1.0|seed={s}") for s in range(n_random)]:
        r = rng.normal(0.0002, 0.004, n)
        frames.append(pd.DataFrame({"date": idx, "ticker": "COMBINED", "strategy": name,
                                    "params": f"{pid}|{extra}" if extra else pid, "ret_excess": r}))
    return pd.concat(frames, ignore_index=True)


def test_equity_and_drawdown_figures_are_written(tmp_path):
    d = _daily()
    p1 = figures.plot_equity(d, tmp_path / "equity.png")
    p2 = figures.plot_drawdowns(d, tmp_path / "dd.png")
    assert p1.stat().st_size > 1000 and p2.stat().st_size > 1000


def test_random_band_percentiles_bracket_median():
    d = _daily(n_random=20)
    lo, med, hi = figures.random_band(d)
    assert (lo <= med + 1e-12).all() and (med <= hi + 1e-12).all()


def test_forecast_vs_realized_and_heatmap_and_surface(tmp_path):
    idx = pd.bdate_range("2019-01-02", periods=100)
    fc = pd.concat([pd.DataFrame({"date": idx, "ticker": t, "har_forecast": 0.2, "realized_fwd": 0.18,
                                  "iv30": 0.22}) for t in ["XLE", "XLF"]])
    assert figures.plot_forecast_vs_realized(fc, tmp_path / "fc.png").exists()
    grid = pd.DataFrame({"variant": ["band_z"] * 3 + ["spread"] * 3, "threshold": [0.0, 1.0, 2.0] * 2,
                         "sharpe_diff": [0.1, 0.2, -0.1, 0.0, 0.3, 0.1]})
    assert figures.plot_threshold_heatmap(grid, tmp_path / "heat.png").exists()
    g = pd.DataFrame(np.full((3, 5), 0.2), index=pd.Index([20, 30, 40], name="dte"),
                     columns=np.linspace(-0.1, 0.1, 5))
    assert figures.plot_surface({"calm": g, "stressed": g * 2}, tmp_path / "surf.png").exists()


def test_random_band_is_path_calibrated_ninety_percent_of_whole_paths_inside():
    d = _daily(n=250, n_random=60)
    lo, med, hi = figures.random_band(d)
    cum = figures._random_paths(d, "COMBINED")
    inside = ((cum.sub(lo, axis=0) >= -1e-12) & (cum.sub(hi, axis=0) <= 1e-12)).all(axis=0)
    assert inside.mean() >= 0.90
    # a pointwise 5-95% band is left somewhere by most paths: the calibrated one is wider
    q05, q95 = cum.quantile(0.05, axis=1), cum.quantile(0.95, axis=1)
    pointwise_inside = ((cum.sub(q05, axis=0) >= 0) & (cum.sub(q95, axis=0) <= 0)).all(axis=0)
    assert pointwise_inside.mean() < 0.5
    assert (hi - lo).iloc[-1] > (q95 - q05).iloc[-1]


def test_random_final_rank_counts_paths_at_or_above_with_plus_one():
    d = _daily(n=100, n_random=9)
    final = figures._random_paths(d, "COMBINED").iloc[-1]
    assert figures.random_final_rank(d, final.min() - 1) == pytest.approx(1.0)
    assert figures.random_final_rank(d, final.max() + 1) == pytest.approx(1 / 10)  # never zero
