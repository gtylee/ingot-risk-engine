"""Explicit original equity source node selection, independent of native output."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
from pathlib import Path

import pytest
import QuantLib as ql

from ingot.adapters.risk_inputs.ore_equity_risk_source import build_equity_risk_source
from ingot.adapters.risk_inputs.ore_equity_risk_nodes import resolve_equity_risk_nodes, equity_volatility_at_expiry
from ingot.sensitivity.types import UnsupportedSensitivityError


SOURCE = NATIVE_ROOT / 'Examples/MarketRisk/Input/ore_sensi.xml'


@pytest.mark.skipif(not SOURCE.exists(), reason="pinned input unavailable")
def test_resolves_premium_and_configured_equity_spot_vol_nodes_without_oracle():
    scope = build_equity_risk_source(SOURCE)
    first, second = scope.terms
    assert first.contract.trade_id == "EquityOption1"
    assert first.premium == 1000 and first.premium_date == first.contract.expiry
    assert second.premium == 0
    assert len(scope.excluded_trades) == 22
    spec = resolve_equity_risk_nodes(scope, first)
    assert len(spec.shifts) == 13
    assert spec.dividend_simulated is False
    assert spec.quote_ids == {
        "EQUITY/PRICE/FTSE/GBP", "EQUITY_FWD/PRICE/FTSE/GBP/6M",
        "EQUITY_OPTION/RATE_LNVOL/FTSE/GBP/6M/ATMF",
    }
    values = {s.key: .25 for s in spec.shifts[1:]}
    asof = ql.Date.from_date(scope.request.context.asof)
    expiry = spec.vol_expiry_dates[4]
    assert equity_volatility_at_expiry(spec, asof, expiry, values) == pytest.approx(.25)
    # At an actual expiry node its own configured ATM shock passes through.
    values[spec.shifts[5].key] += .01
    assert equity_volatility_at_expiry(spec, asof, expiry, values) == pytest.approx(.26)
    values[spec.shifts[5].key] = -.01
    with pytest.raises(UnsupportedSensitivityError, match="variance"):
        equity_volatility_at_expiry(spec, asof, expiry, values)
    scope.require_current()
