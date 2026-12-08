
from tests.fixtures.test_source_roots import NATIVE_ROOT
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.risk_inputs.market_risk import (audit_market_risk_entrypoint,
                                                    inverse_spot_source_bump)
from ingot.adapters.risk_inputs.ore_fx_risk_market import resolve_selected_fx_risk_bindings
from ingot.risk_factors import OREFactorLabel, QuoteKey, RiskFactorKey
from ingot.sensitivity.fx_spot import FxSpotNodeBinding
from ingot.sensitivity.types import ResolvedShift
from ingot.sensitivity.types import UnsupportedSensitivityError


PINNED = NATIVE_ROOT / 'Examples/MarketRisk/Input/ore_sensi.xml'
LOCAL = Path(__file__).resolve().parents[2] / "fixtures/minimal_eur_swap/Input/ore.xml"


def test_unchanged_raw_pricing_entrypoint_has_no_active_sensitivity():
    audit = audit_market_risk_entrypoint(LOCAL)
    assert audit.active_analytics == ("npv", "cashflow")
    assert audit.sensitivity_config is None
    assert "exactly one active sensitivity" in audit.blockers[0]
    with pytest.raises(UnsupportedSensitivityError, match="original MarketRisk request"):
        audit.require_executable()


@pytest.mark.skipif(not PINNED.exists(), reason="pinned PythonORE source checkout unavailable")
def test_pinned_original_market_risk_control_and_inverse_spot_sources():
    audit = audit_market_risk_entrypoint(PINNED)
    assert audit.active_analytics == ("npv", "cashflow", "curves", "sensitivity")
    assert audit.sensitivity_config == PINNED.parent / "sensitivity.xml"
    assert {"CDSVolatilities", "CreditCurves", "BaseCorrelations"} <= set(audit.risk_families)
    assert any("recalibrateModels" in blocker for blocker in audit.blockers)
    assert any("parSensitivity" in blocker for blocker in audit.blockers)
    assert any("keyed source shifts" in blocker for blocker in audit.blockers)
    assert any("par conversion" in blocker for blocker in audit.blockers)
    rates = tuple(row for row in audit.configured_shifts
                  if row.family in {"DiscountCurves", "IndexCurves"})
    fx = tuple(row for row in audit.configured_shifts if row.family == "FxSpots")
    assert len(tuple(row for row in rates if row.family == "DiscountCurves")) == 3
    assert len(tuple(row for row in rates if row.family == "IndexCurves")) == 10
    assert all(len(row.buckets) == 16 and row.has_par_conversion for row in rates)
    assert sum(len(row.keyed_overrides) == 2 for row in rates) == 10
    assert sum(not row.keyed_overrides for row in rates) == 3
    assert all("ShiftSize[IR_FD]:0.001" in row.keyed_overrides
               and "ShiftScheme[IR_FD]:Central" in row.keyed_overrides
               for row in rates if row.keyed_overrides)
    assert all(row.shift_type == "Absolute" and row.shift_size == .0001
               and row.shift_scheme == "Forward" for row in rates)
    assert len(fx) == 2 and all(row.shift_type == "Relative" and row.shift_size == .01
                                and row.shift_scheme == "Forward" for row in fx)
    assert len(audit.portfolio_trade_types) == 24
    assert {"CreditDefaultSwap", "IndexCreditDefaultSwap", "Swaption",
            "EquityOption"} <= set(audit.unsupported_portfolio_trade_types)
    assert {name for name, _ in audit.source_sha256} == {
        "entrypoint", "sensitivity", "portfolio"}
    assert all(len(digest) == 64 for _, digest in audit.source_sha256)
    assert [(s.risk_pair, s.source_quote, s.relationship) for s in audit.spots] == [
        ("USDEUR", "FX/RATE/EUR/USD", "inverse_built_spot"),
        ("GBPEUR", "FX/RATE/EUR/GBP", "inverse_built_spot")]
    assert not any("inverse FX" in blocker for blocker in audit.blockers)
    with pytest.raises(UnsupportedSensitivityError, match="unsupported active analytics"):
        audit.require_executable()

    # Original ShiftType=Relative, ShiftSize=0.01. A 1% USDEUR node rise
    # requires a reciprocal decrease in its EUR/USD raw source quote.
    source = audit.spots[0]
    assert source.source_value == 1.132337
    assert (source.shift_type, source.shift_size, source.shift_scheme) == ("Relative", 0.01, "Forward")
    bump = inverse_spot_source_bump(source)
    assert bump.bumped_source == pytest.approx(1.132337 / 1.01)
    assert (1 / bump.bumped_source) / (1 / bump.base_source) - 1 == pytest.approx(0.01)
    assert bump.bumped_source != pytest.approx(source.source_value * 1.01)
    assert bump.representation == "inverse_built_spot"


def test_inverse_transform_rejects_ordinary_direct_quote_and_invalid_shift():
    from ingot.adapters.risk_inputs.market_risk import SpotSource
    direct = SpotSource("EURUSD", "FX/RATE/EUR/USD", "direct_quote", 1.132337,
                        "Relative", 0.01, "Forward")
    with pytest.raises(UnsupportedSensitivityError, match="inverse FX"):
        inverse_spot_source_bump(direct)
    inverse = SpotSource("USDEUR", "FX/RATE/EUR/USD", "inverse_built_spot", 1.132337,
                         "Relative", -1.0, "Forward")
    with pytest.raises(UnsupportedSensitivityError, match="inverse FX"):
        inverse_spot_source_bump(inverse)


@pytest.mark.skipif(not PINNED.exists(), reason="pinned PythonORE source checkout unavailable")
def test_original_market_risk_fx_nodes_bind_to_selected_market_roles():
    audit = audit_market_risk_entrypoint(PINNED)
    root = ET.parse(PINNED).getroot()
    setup = root.find("./Setup")
    assert setup is not None
    case_root = PINNED.parent.parent
    input_dir = (case_root / (setup.findtext("./Parameter[@name='inputPath']") or "Input")).resolve()
    market_file = input_dir / (setup.findtext("./Parameter[@name='marketConfigFile']") or "")
    base_currency = (root.findtext(
        "./Analytics/Analytic[@type='npv']/Parameter[@name='baseCurrency']") or "").strip()
    pricing_configuration = (root.findtext("./Markets/Parameter[@name='pricing']") or "").strip()
    sensitivity_configuration = (root.findtext("./Markets/Parameter[@name='sensitivity']") or "").strip()
    assert base_currency and pricing_configuration and sensitivity_configuration

    shifts = []
    quote_values = {}
    for spot in audit.spots:
        assert spot.source_quote is not None and spot.source_value is not None
        node_pair = (spot.risk_pair[:3], spot.risk_pair[3:])
        key = RiskFactorKey("FX_SPOT", "/".join(node_pair))
        source_key = QuoteKey(spot.source_quote)
        shifts.append(ResolvedShift(
            key, OREFactorLabel("FXSpot", "".join(node_pair), 0), source_key,
            "FxSpots", "spot", "quote_per_base", base_currency, "fx",
            spot.shift_size or 0, (spot.shift_type or "").lower(),
            (spot.shift_scheme or "").lower(),
            fx_spot_binding=FxSpotNodeBinding.from_source_quote(node_pair, source_key)))
        quote_values[source_key.value] = spot.source_value

    selected = resolve_selected_fx_risk_bindings(
        PINNED, market_file, shifts, quote_values,
        expected_pricing_configuration=pricing_configuration)
    assert selected.pricing_role.requested_configuration == pricing_configuration
    assert selected.sensitivity_role.requested_configuration == sensitivity_configuration
    assert [(key.qualifier, binding.source_key.value, binding.orientation.value)
            for key, binding in selected.bindings.items()] == [
        ("USD/EUR", "FX/RATE/EUR/USD", "inverse"),
        ("GBP/EUR", "FX/RATE/EUR/GBP", "inverse")]
    assert all(binding.node_value_from_source(quote_values[binding.source_key.value]) > 0
               for binding in selected.bindings.values())
