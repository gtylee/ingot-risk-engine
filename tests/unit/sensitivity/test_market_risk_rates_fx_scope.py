"""Expanded source selection remains explicit and currency neutral."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
import QuantLib as ql

from ingot.adapters.risk_inputs.market_risk_rates_fx_scope import build_market_risk_rates_fx_scope
from ingot.adapters.risk_inputs.ore_par_cross_currency import resolve_cross_currency_par_instrument
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.types import UnsupportedSensitivityError

PINNED = NATIVE_ROOT / 'Examples/MarketRisk/Input/ore_sensi.xml'


@pytest.mark.skipif(not PINNED.exists(), reason="pinned source inputs unavailable")
def test_expanded_par_trade_scope_and_source_risk_dependencies():
    scope = build_market_risk_rates_fx_scope(PINNED)
    assert set(scope.selected_trade_ids) == {"SWAP_EUR", "SWAP_EUR_12Y", "SWAP_USD", "FXFWD_EURUSD_10Y"}
    assert len(scope.excluded_trades) == 20
    assert len(scope.sensitivity.shifts) == 113
    assert len(scope.sensitivity.cross_pairs) == 3160
    assert {s.key.qualifier for s in scope.sensitivity.shifts if s.key.kind == "DISCOUNT_CURVE"} == {"EUR", "USD"}
    assert scope.align_pillars and scope.par_sensitivity
    extensions = build_market_risk_rates_fx_scope(PINNED, include_swap_extensions=True)
    previous = {s.key for s in scope.sensitivity.shifts}
    added = {s.key for s in extensions.sensitivity.shifts} - previous
    assert len(added) == 16 and {k.qualifier for k in added} == {"USD-LIBOR-6M"}
    assert all(key.kind == "INDEX_CURVE" for key in added)
    assert extensions.selected_trade_ids == scope.selected_trade_ids
    with pytest.raises(UnsupportedSensitivityError, match="unknown or duplicate"):
        build_market_risk_rates_fx_scope(PINNED, trade_ids=("UNKNOWN",))


def test_alternate_currency_fx_par_source_convention_and_failure():
    config = ET.fromstring("""
        <Conventions><FX><Id>GBPUSD</Id><SpotDays>2</SpotDays>
        <SourceCurrency>GBP</SourceCurrency><TargetCurrency>USD</TargetCurrency>
        <AdvanceCalendar>UK,US</AdvanceCalendar></FX></Conventions>
    """)
    spec = resolve_cross_currency_par_instrument(
        config, RiskFactorKey("DISCOUNT_CURVE", "USD", {"pillar": "1Y"}), "1Y",
        "FXF", "GBPUSD", "USD", "GBP",
    )
    assert spec.fx_source == "GBP" and spec.fx_target == "USD"
    assert spec.settlement_days == 2
    with pytest.raises(UnsupportedSensitivityError, match="differs"):
        resolve_cross_currency_par_instrument(
            config, RiskFactorKey("DISCOUNT_CURVE", "USD", {"pillar": "1Y"}), "1Y",
            "FXF", "GBPUSD", "USD", "EUR")
