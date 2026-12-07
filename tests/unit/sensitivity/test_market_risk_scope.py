from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.ore_market_snapshot import _selected_mappings
from ingot.adapters.risk_inputs.market_risk import audit_market_risk_entrypoint
from ingot.adapters.risk_inputs.market_risk_scope import (build_market_risk_fx_scope,
                                                          reprice_market_risk_fx_scope)
from ingot.adapters.risk_inputs.ore_fx_risk_market import resolve_selected_fx_risk_bindings
from ingot.domain import FXForward
from ingot.errors import UnsupportedInputError
from ingot.sensitivity.types import UnsupportedSensitivityError


PINNED = Path("/private/tmp/pythonore-fixing-base-20261205/Examples/MarketRisk/Input/ore_sensi.xml")


@pytest.mark.skipif(not PINNED.exists(), reason="pinned PythonORE source checkout unavailable")
def test_original_market_risk_typed_scope_is_explicit_and_source_bound():
    root = ET.parse(PINNED).getroot()
    setup = root.find("./Setup")
    assert setup is not None
    input_dir = PINNED.parent
    source_paths = (PINNED, input_dir / "sensitivity.xml", input_dir / "portfolio_parsensi.xml",
                    input_dir / "todaysmarket.xml")
    before = tuple(sha256(path.read_bytes()).hexdigest() for path in source_paths)

    scope = build_market_risk_fx_scope(PINNED)

    assert scope.active_analytics == ("npv", "cashflow", "curves", "sensitivity")
    assert scope.unfulfilled_ore_analytics == scope.active_analytics
    assert scope.deferred_analytic_outputs == (
        ("npv", "npv.csv"), ("cashflow", "flows.csv"), ("curves", "curves.csv"),
        ("sensitivity", "scenario.csv"), ("sensitivity", "sensitivity.csv"),
        ("sensitivity", "parsensitivity.csv"), ("sensitivity", "jacobi.csv"),
        ("sensitivity", "jacobi_inverse.csv"))
    assert scope.configured_curve_analytics == (("configuration", "default"), ("grid", "240,1M"))
    assert scope.selected_trade_ids == ("FXFWD_EURUSD_10Y",)
    assert len(scope.excluded_trade_ids) == 23
    assert len(scope.request.portfolio) == 1 and isinstance(scope.request.portfolio[0], FXForward)
    assert scope.selected_risk_pairs == ("USDEUR",)
    assert "FxSpots/ccypair=GBPEUR" in scope.excluded_risk_factors
    assert {"DiscountCurves", "IndexCurves", "CDSVolatilities", "EquitySpots"} <= set(
        scope.configured_risk_families)
    assert "recalibrateModels" in {name for name, _ in scope.deferred_controls}
    assert sha256((input_dir / "sensitivity.xml").read_bytes()).hexdigest() == scope.sensitivity_source_sha256
    assert tuple(sha256(path.read_bytes()).hexdigest() for path in source_paths) == before

    audit = audit_market_risk_entrypoint(PINNED)
    quotes = {spot.source_quote: spot.source_value for spot in audit.spots
              if spot.source_quote is not None and spot.source_value is not None}
    selected = resolve_selected_fx_risk_bindings(
        PINNED, scope.request.market_config_file, scope.sensitivity.shifts, quotes,
        expected_pricing_configuration=scope.request.market_configuration)
    binding = next(iter(selected.bindings.values()))
    assert (binding.node_pair, binding.source_key.value, binding.orientation.value) == (
        ("USD", "EUR"), "FX/RATE/EUR/USD", "inverse")


@pytest.mark.skipif(not PINNED.exists(), reason="pinned PythonORE source checkout unavailable")
def test_selected_fx_dependencies_ignore_unneeded_market_indices_and_accept_alternate_ids(tmp_path):
    scope = build_market_risk_fx_scope(PINNED)
    factor_keys = tuple(shift.key for shift in scope.sensitivity.shifts)
    role, discounts, forwards, spots = _selected_mappings(
        scope.request, risk_factor_keys=factor_keys)
    assert role.requested_configuration == "xois_eur"
    assert discounts == {"EUR": "EUR1D", "USD": "USD-IN-EUR"}
    assert forwards == {}
    assert spots == {("EUR", "USD"): "FX/EUR/USD"}

    original = ET.parse(scope.request.market_config_file)
    root = original.getroot()
    for node in root.findall("./DiscountingCurves[@id='xois_eur']/DiscountingCurve"):
        node.text = node.text + "_ALT"
    alternate = tmp_path / "todaysmarket-alt.xml"
    original.write(alternate, encoding="utf-8", xml_declaration=True)
    alternate_request = replace(scope.request, market_config_file=alternate)
    _role, alternate_discounts, _forwards, _spots = _selected_mappings(
        alternate_request, risk_factor_keys=factor_keys)
    assert alternate_discounts == {"EUR": "EUR1D_ALT", "USD": "USD-IN-EUR_ALT"}

    usd_node = root.find("./DiscountingCurves[@id='xois_eur']/DiscountingCurve[@currency='USD']")
    assert usd_node is not None
    usd_parent = root.find("./DiscountingCurves[@id='xois_eur']")
    assert usd_parent is not None
    usd_parent.remove(usd_node)
    missing = tmp_path / "todaysmarket-no-usd.xml"
    ET.ElementTree(root).write(missing, encoding="utf-8", xml_declaration=True)
    with pytest.raises(UnsupportedInputError, match="no discount curve for required currency USD"):
        _selected_mappings(replace(scope.request, market_config_file=missing),
                           risk_factor_keys=factor_keys)


@pytest.mark.skipif(not PINNED.exists(), reason="pinned PythonORE source checkout unavailable")
def test_original_fx_forward_reprice_fails_closed_at_unsupported_cross_currency_curve_recipe():
    with pytest.raises(UnsupportedInputError, match="unsupported segment 'FX Forward'"):
        reprice_market_risk_fx_scope(PINNED)

