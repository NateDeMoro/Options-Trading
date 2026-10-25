import pytest

from vrp.backtest.costs import CostModel, fill_price


def test_fill_modes():
    assert fill_price(1.0, 1.2, "sell", "bidask") == pytest.approx(1.0)
    assert fill_price(1.0, 1.2, "buy", "bidask") == pytest.approx(1.2)
    assert fill_price(1.0, 1.2, "sell", "mid") == pytest.approx(1.1)
    assert fill_price(1.0, 1.2, "buy", "mid") == pytest.approx(1.1)
    assert fill_price(1.0, 1.2, "sell", "fraction", 0.5) == pytest.approx(1.05)
    assert fill_price(1.0, 1.2, "buy", "fraction", 0.5) == pytest.approx(1.15)


def test_unknown_mode_and_side_raise():
    with pytest.raises(ValueError):
        fill_price(1.0, 1.2, "sell", "vwap")
    with pytest.raises(ValueError):
        fill_price(1.0, 1.2, "hold", "mid")


def test_commission_scales_with_contracts():
    c = CostModel(commission_per_contract=0.65)
    assert c.option_commission(10) == pytest.approx(6.5)
    assert c.option_commission(2.5) == pytest.approx(1.625)


def test_hedge_cost_scales_with_traded_notional():
    c = CostModel(hedge_bps=2.0)
    assert c.hedge_cost(100_000) == pytest.approx(20.0)
    assert c.hedge_cost(-50_000) == pytest.approx(10.0)  # sign of the trade does not matter


def test_presets():
    assert CostModel.free_mid().fill_mode == "mid"
    assert CostModel.free_mid().option_commission(5) == 0 and CostModel.free_mid().hedge_cost(1e6) == 0
    assert CostModel.bidask().fill_mode == "bidask"
