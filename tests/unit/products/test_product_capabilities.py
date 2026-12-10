from dataclasses import replace
from datetime import date, timedelta
from math import log

import numpy as np
import pytest

from ingot.domain.equity_option import EquityOptionContract
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.equity_option import EquityBlackVolatilityPoint, EquityOptionMarket, EquitySpotQuote
from ingot.market.native_inputs import DatedCurve
from ingot.products.capabilities import ProductCapability
from ingot.products.european_option_capability import (
    DatedEquityBlackOption, EQUITY_EUROPEAN_OPTION, equity_option_log_spot_delta,
    paid_equity_option_cashflow, value_equity_option_on_states,
)
from ingot.products.equity_option import price_equity_option
from ingot.products.swap_capability import SWAP


def _option(asof=date(2025, 1, 2)):
    expiry = asof + timedelta(days=365)
    ccy, underlying = "GBP", "TestEquity"
    def curve(name, knots):
        return DatedCurve(name, ccy, tuple((asof + timedelta(days=d), v) for d, v in knots),
                          day_count="ACT/365F")
    discount = curve("GBP-discount", ((0, 1.0), (365, 0.95), (730, 0.90)))
    dividend = curve("GBP-dividend", ((0, 1.0), (365, 0.98), (730, 0.96)))
    market = EquityOptionMarket(
        "market", EquitySpotQuote("spot", underlying, ccy, asof, 100.0),
        discount, dividend,
        EquityBlackVolatilityPoint("vol", underlying, ccy, asof, expiry, 100.0, 0.2, "ACT/365F"),
        "test source")
    contract = EquityOptionContract("T", "C", "N", underlying, ccy, expiry, "Call", 100.0, 2.0)
    return DatedEquityBlackOption(contract, market)


def test_declared_product_operation_contracts_are_complete_and_fail_closed():
    operations = {"price", "value_on_states", "paid_cashflows", "state_delta"}
    for capability in (SWAP, EQUITY_EUROPEAN_OPTION):
        assert set(capability.handlers) | set(capability.unsupported) == operations
        assert set(capability.handlers).isdisjoint(capability.unsupported)
        assert capability.market_roles and capability.lifecycle_events
    assert "discount_curve_by_currency" in SWAP.market_roles
    assert "projection_curve_by_index" in SWAP.market_roles
    assert "expiry" in EQUITY_EUROPEAN_OPTION.lifecycle_events
    with pytest.raises(UnsupportedAnalyticsError, match="state_delta unsupported"):
        SWAP.invoke("state_delta")
    with pytest.raises(UnsupportedAnalyticsError, match="not declared"):
        EQUITY_EUROPEAN_OPTION.invoke("calibrate")
    with pytest.raises(ValueError, match="all four"):
        ProductCapability("bad", {}, {}, (), ())


def test_dated_equity_black_adapter_state_values_and_log_spot_delta():
    option = _option()
    base = price_equity_option(option.contract, option.market)
    assert EQUITY_EUROPEAN_OPTION.invoke("price", option).npv == pytest.approx(base.npv)
    logs = np.array([log(99.0), log(100.0), log(101.0)])
    values = value_equity_option_on_states(option, logs)
    assert values.shape == logs.shape
    assert values[0] < values[1] < values[2]
    analytic = equity_option_log_spot_delta(option)
    bump = 1e-5
    fd = (value_equity_option_on_states(option, np.array([log(100.0) + bump]))[0]
          - value_equity_option_on_states(option, np.array([log(100.0) - bump]))[0]) / (2 * bump)
    assert analytic == pytest.approx(fd, rel=2e-8)
    assert EQUITY_EUROPEAN_OPTION.invoke("state_delta", option) == pytest.approx(analytic)
    assert paid_equity_option_cashflow(option, event_date=option.contract.expiry,
                                       spot_at_expiry=110.0) == (
        (option.contract.expiry, "GBP", 20.0),)
    with pytest.raises(UnsupportedAnalyticsError, match="expiry event"):
        paid_equity_option_cashflow(option, event_date=option.market.asof, spot_at_expiry=110.0)


def test_equity_adapter_rejects_expired_and_nonfinite_states():
    option = _option()
    with pytest.raises(UnsupportedAnalyticsError, match="lifecycle"):
        DatedEquityBlackOption(replace(
            option.contract, expiry=option.market.asof, settlement_date=option.market.asof),
            option.market)
    with pytest.raises(ValueError, match="finite"):
        value_equity_option_on_states(option, np.array([np.nan]))
