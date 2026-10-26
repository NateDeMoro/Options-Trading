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
    c = CostModel(commission_per_contract=0.65, option_fee_per_contract=0.0)
    assert c.option_commission(10) == pytest.approx(6.5)
    assert c.option_commission(2.5) == pytest.approx(1.625)


def test_exchange_fee_is_charged_per_contract_on_entry_and_alone_on_buyback():
    c = CostModel(commission_per_contract=0.65, option_fee_per_contract=0.10)
    assert c.option_commission(10) == pytest.approx(7.5)  # entry: commission plus fee
    assert c.option_buyback_fee(10) == pytest.approx(1.0)  # buy-back: fee only


def test_hedge_cost_is_half_a_cent_plus_commission_per_share_so_bps_fall_with_price():
    c = CostModel()  # 1 cent spread (half paid) + $0.0035 per share
    assert c.hedge_bps_at(100.0) == pytest.approx(0.85)  # 0.0085 / 100
    assert c.hedge_bps_at(25.0) == pytest.approx(3.4)  # a $25 ETF pays 4x the bps of a $100 one
    assert c.hedge_cost(10_000 * 25.0, 25.0) == pytest.approx(10_000 * 0.0085)
    assert c.hedge_cost(-50_000, 25.0) == pytest.approx(0.0085 / 25.0 * 50_000)  # sign does not matter


def test_scaled_costs_multiply_every_component():
    c = CostModel().scaled(2.0)
    assert (c.commission_per_contract, c.option_fee_per_contract) == pytest.approx((1.3, 0.2))
    assert c.hedge_bps_at(100.0) == pytest.approx(1.7)
    z = CostModel().scaled(0.0)
    assert z.option_commission(5) == 0 and z.hedge_cost(1e6, 50.0) == 0


def test_presets():
    assert CostModel.free_mid().fill_mode == "mid"
    assert CostModel.free_mid().option_commission(5) == 0 and CostModel.free_mid().hedge_cost(1e6, 50.0) == 0
    assert CostModel.bidask().fill_mode == "bidask"
