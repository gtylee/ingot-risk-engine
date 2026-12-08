
from tests.fixtures.test_source_roots import NATIVE_ROOT, RECORDED_EXAMPLES
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.ore_market_snapshot import _selected_mappings
from ingot.adapters.risk_inputs.ore_cross_currency_market import build_market_risk_cross_currency_market
from ingot.adapters.risk_inputs.ore_market_risk_pricing import _selected_projection_dependencies
from ingot.adapters.risk_inputs.market_risk import audit_market_risk_entrypoint
from ingot.adapters.risk_inputs.market_risk_scope import (build_market_risk_fx_scope,
                                                          reprice_market_risk_fx_scope,
                                                          reprice_market_risk_node_scope)
from ingot.adapters.risk_inputs.market_risk_sensitivity_scope import resolve_market_risk_sensitivity_scope
from ingot.adapters.risk_inputs.ore_fx_risk_market import resolve_selected_fx_risk_bindings
from ingot.domain import FXForward
from ingot.errors import UnsupportedInputError
from ingot.risk_factors import RiskFactorKey
from ingot.market import compile_cashflow_specs, evaluate_cashflows
from ingot.pricing import price
from ingot.sensitivity.types import UnsupportedSensitivityError


PINNED = NATIVE_ROOT / 'Examples/MarketRisk/Input/ore_sensi.xml'
NATIVE_FX_NPV = RECORDED_EXAMPLES / "MarketRisk/ExpectedOutput/SMRC/smrcdetail.csv"


def _fx_shifts(scope):
    return tuple(shift for shift in scope.sensitivity.shifts if shift.key.kind == "FX_SPOT")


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
        PINNED, scope.request.market_config_file, _fx_shifts(scope), quotes,
        expected_pricing_configuration=scope.request.market_configuration)
    binding = next(iter(selected.bindings.values()))
    assert (binding.node_pair, binding.source_key.value, binding.orientation.value) == (
        ("USD", "EUR"), "FX/RATE/EUR/USD", "inverse")


@pytest.mark.skipif(not PINNED.exists(), reason="pinned PythonORE source checkout unavailable")
def test_selected_fx_dependencies_ignore_unneeded_market_indices_and_accept_alternate_ids(tmp_path):
    scope = build_market_risk_fx_scope(PINNED)
    assert _selected_projection_dependencies(scope.request, scope.selected_trade_ids) == ()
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


@pytest.mark.skipif(not PINNED.exists() or not NATIVE_FX_NPV.exists(),
                    reason="pinned PythonORE MarketRisk input or NPV evidence unavailable")
def test_original_fx_forward_npv_and_configured_spot_bump_rebuild_match_native_evidence():
    import csv
    from math import isfinite

    scope = build_market_risk_fx_scope(PINNED)
    source_paths = (
        PINNED, PINNED.parent / "sensitivity.xml", PINNED.parent / "portfolio_parsensi.xml",
        PINNED.parent / "todaysmarket.xml", PINNED.parent / "simulation.xml",
        scope.request.market_data_file, scope.request.curve_config_file,
        scope.request.conventions_file, scope.request.fixing_data_file, NATIVE_FX_NPV,
    )
    before = tuple(sha256(path.read_bytes()).hexdigest() for path in source_paths)
    with NATIVE_FX_NPV.open(newline="", encoding="utf-8") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        header[0] = header[0].lstrip("#")
        oracle = next(dict(zip(header, row)) for row in rows
                      if row[0] == "FXFWD_EURUSD_10Y" and row[3] == "EUR")

    result = reprice_market_risk_fx_scope(PINNED)
    pricing = result.pricing.result
    factor = pricing.factors[0]
    binding = result.fx_bindings[factor.shift.key]
    up = next(row for row in pricing.scenarios if row.direction == "up")

    assert pricing.base_npv == pytest.approx(float(oracle["NPV"]), abs=0.01)
    assert isfinite(up.npv) and up.npv != pricing.base_npv
    assert up.rebuilt == 1 and up.reused == 0
    base_market = build_market_risk_cross_currency_market(
        PINNED, result.scope.request, _fx_shifts(result.scope))
    source_base = base_market.risk_snapshot.quote_values[binding.source_key.value]
    node_base = binding.node_value_from_source(source_base)
    source_bumped = binding.source_value_from_node(node_base + factor.actual_shift)
    assert source_bumped == pytest.approx(source_base / (1.0 + factor.actual_shift / node_base))
    bumped_quotes = dict(base_market.risk_snapshot.quote_values)
    bumped_quotes[binding.source_key.value] = source_bumped
    bumped_market = build_market_risk_cross_currency_market(
        PINNED, result.scope.request, _fx_shifts(result.scope), bumped_quotes)
    cashflow_specs = compile_cashflow_specs(
        result.scope.request, index_overrides=bumped_market.market.index_overrides)
    flows = evaluate_cashflows(result.scope.request, cashflow_specs, bumped_market.market)
    independent_up = price(result.scope.request.context, result.scope.request.portfolio,
                           flows, bumped_market.market).npvs["FXFWD_EURUSD_10Y"]
    assert up.npv == pytest.approx(independent_up, abs=1e-10)
    assert result.curve_evidence.curve_id == "USD-IN-EUR"
    assert result.curve_evidence.spot_quote_id == binding.source_key.value
    assert {item.segment_type for item in result.curve_evidence.quote_nodes} >= {
        "FX Forward", "Cross Currency Basis Swap"}
    assert tuple(sha256(path.read_bytes()).hexdigest() for path in source_paths) == before


@pytest.mark.skipif(not PINNED.exists() or not NATIVE_FX_NPV.exists(),
                    reason="pinned PythonORE MarketRisk input or NPV evidence unavailable")
def test_ore_sensitivity_grid_and_configured_rate_fx_bumps_diagnose_smrc_base_gap():
    """Use the production adapter for ORE's grid and retain measured residuals."""
    import csv

    from ingot.adapters.risk_inputs.ore_sensitivity_market import (
        OREDiscountCurveBump, OREFxSpotBump, bump_ore_discount_curve,
        bump_ore_fx_spot,
    )
    from ingot.market import compile_cashflow_specs, evaluate_cashflows
    from ingot.pricing import price
    from ingot.sensitivity.coupon_mode import coupon_mode
    from ingot.adapters.risk_inputs.ore_market import _coupon_policy

    valuation = reprice_market_risk_fx_scope(PINNED)
    scope = valuation.scope
    sensitivity_market = valuation.sensitivity_market
    grid_market = sensitivity_market.market
    cashflow_specs = compile_cashflow_specs(
        scope.request, index_overrides=grid_market.index_overrides)

    def trade_npv(market):
        with coupon_mode(_coupon_policy(PINNED, "useAtParCouponsTrades")):
            flows = evaluate_cashflows(scope.request, cashflow_specs, market)
            return price(scope.request.context, scope.request.portfolio,
                         flows, market).npvs["FXFWD_EURUSD_10Y"]

    grid_base = trade_npv(grid_market)
    sensitivity = ET.parse(PINNED.parent / "sensitivity.xml").getroot()
    simulation = ET.parse(scope.sensitivity_market_file).getroot()
    assert simulation.findtext("./Market/YieldCurves/Configuration/Interpolation") == "LogLinear"
    fx_config = sensitivity.find("./FxSpots/FxSpot[@ccypair='USDEUR']")
    assert fx_config is not None
    assert fx_config.findtext("ShiftType") == "Relative"
    fx_target = float(fx_config.findtext("ShiftSize"))
    fx_shift = next(item for item in scope.sensitivity.shifts
                    if item.key.kind == "FX_SPOT")
    source_quote = grid_market.fx_spots_asof[fx_shift.fx_spot_binding.source_pair]
    node_base = fx_shift.fx_spot_binding.node_value_from_source(source_quote)
    actual_spot_shift = fx_target * node_base
    spot_state = bump_ore_fx_spot(
        sensitivity_market, OREFxSpotBump(fx_shift.fx_spot_binding, fx_target, "relative", "up"))
    spot_npv = trade_npv(spot_state.market)

    curve_npvs = {}
    for currency in ("EUR", "USD"):
        curve_config = sensitivity.find(
            f"./DiscountCurves/DiscountCurve[@ccy='{currency}']")
        assert curve_config is not None
        assert curve_config.findtext("ShiftType") == "Absolute"
        curve_target = float(curve_config.findtext("ShiftSize"))
        shift_tenors = tuple(item.strip() for item in
                             (curve_config.findtext("ShiftTenors") or "").split(",") if item.strip())
        assert "10Y" in shift_tenors
        bump = OREDiscountCurveBump(currency, "10Y", shift_tenors,
                                    curve_target, "absolute", "up")
        curve_state = bump_ore_discount_curve(sensitivity_market, bump)
        curve_npvs[currency] = trade_npv(curve_state.market)

    sensitivity_path = RECORDED_EXAMPLES / "MarketRisk/ExpectedOutput/Sensi/sensitivity.csv"
    with sensitivity_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        references = {row["Factor_1"]: row for row in rows
                      if row["#TradeId"] == "FXFWD_EURUSD_10Y"
                      and not row["Factor_2"]}
    spot_label = fx_shift.label
    spot_ref = references[f"{spot_label.ore_type}/{spot_label.name}/{spot_label.index}/spot"]
    eur_node = sensitivity_market.curve_grids["EUR"].tenors.index("10Y")
    usd_node = sensitivity_market.curve_grids["USD"].tenors.index("10Y")
    eur_ref = references[f"DiscountCurve/EUR/{eur_node}/10Y"]
    usd_ref = references[f"DiscountCurve/USD/{usd_node}/10Y"]

    # These are diagnostic values at the precision of the pinned output. The
    # remaining residual is deliberately visible; it is not a parity assertion.
    assert grid_base == pytest.approx(179361.4055739356, abs=1e-8)
    assert spot_npv - grid_base == pytest.approx(-7805.442707151989, abs=1e-8)
    assert curve_npvs["EUR"] - grid_base == pytest.approx(-947.0741318403743, abs=1e-8)
    assert curve_npvs["USD"] - grid_base == pytest.approx(770.1103408497293, abs=1e-8)
    assert float(spot_ref["Base NPV"]) == pytest.approx(179362.44)
    assert float(spot_ref["Delta"]) == pytest.approx(-7805.51)
    assert float(eur_ref["Delta"]) == pytest.approx(-950.23)
    assert float(usd_ref["Delta"]) == pytest.approx(772.68)
    assert grid_base - float(spot_ref["Base NPV"]) == pytest.approx(-1.0344260644, abs=0.01)
    assert (spot_npv - grid_base) - float(spot_ref["Delta"]) == pytest.approx(0.067292848, abs=0.01)
    assert (curve_npvs["EUR"] - grid_base) - float(eur_ref["Delta"]) == pytest.approx(3.15586816, abs=0.01)
    assert (curve_npvs["USD"] - grid_base) - float(usd_ref["Delta"]) == pytest.approx(-2.56965915, abs=0.01)


@pytest.mark.skipif(not PINNED.exists(), reason="pinned PythonORE source checkout unavailable")
def test_market_risk_source_discount_and_fx_rows_use_independent_node_repricing():
    import csv

    from ingot.adapters.risk_inputs.ore_sensitivity_market import (
        OREDiscountCurveBump, OREFxSpotBump, bump_ore_discount_curve,
        bump_ore_fx_spot,
    )
    from ingot.adapters.risk_inputs.ore_market import _coupon_policy
    from ingot.sensitivity.coupon_mode import coupon_mode

    valuation = reprice_market_risk_node_scope(PINNED)
    result = valuation.pricing.result
    scope = valuation.scope
    shifts = scope.sensitivity.shifts
    assert len(shifts) == 33
    assert {shift.currency for shift in shifts if shift.key.kind == "DISCOUNT_CURVE"} == {"EUR", "USD"}
    assert {shift.key.qualifier for shift in shifts if shift.key.kind == "FX_SPOT"} == {"USD/EUR"}
    assert len(scope.sensitivity.cross_pairs) == 120
    assert result.base_npv == pytest.approx(179361.4055739356, abs=1e-8)

    def label(shift):
        bucket = shift.key.coordinate_value("pillar")
        return (f"{shift.label.ore_type}/{shift.label.name}/{shift.label.index}/"
                f"{bucket or 'spot'}")

    factor_rows = {label(item.shift): item for item in result.factors}
    cross_rows = {
        (label(next(item.shift for item in result.factors if item.shift.key == first)),
         label(next(item.shift for item in result.factors if item.shift.key == second))): cross
        for cross in result.crosses for first, second in (cross.factors,)
    }
    sensitivity_file = RECORDED_EXAMPLES / "MarketRisk/ExpectedOutput/Sensi/sensitivity.csv"
    with sensitivity_file.open(newline="", encoding="utf-8-sig") as stream:
        native = [row for row in csv.DictReader(stream)
                  if row["#TradeId"] == "FXFWD_EURUSD_10Y"]
    assert len(native) == 6
    native_by_factors = {(row["Factor_1"], row["Factor_2"]): row for row in native}
    for first, second in native_by_factors:
        if second:
            assert (first, second) in cross_rows
        else:
            assert first in factor_rows

    comparisons = {
        "DiscountCurve/EUR/11/10Y": (-947.0741318403743, -950.23, 3.15586816),
        "DiscountCurve/EUR/12/15Y": (-19.727487121825106, -16.58, -3.14748712),
        "DiscountCurve/USD/11/10Y": (770.1103408497293, 772.68, -2.56965915),
        "DiscountCurve/USD/12/15Y": (16.041343883029185, 13.48, 2.56134388),
        "FXSpot/USDEUR/0/spot": (-7805.442707151989, -7805.51, 0.06729285),
    }
    for factor, (candidate, saved, residual) in comparisons.items():
        assert factor_rows[factor].delta_pnl == pytest.approx(candidate, abs=1e-8)
        assert float(native_by_factors[(factor, "")]["Delta"]) == pytest.approx(saved)
        assert candidate - saved == pytest.approx(residual, abs=0.01)
    pair = ("DiscountCurve/EUR/11/10Y", "DiscountCurve/EUR/12/15Y")
    assert cross_rows[pair].cross_gamma_pnl == pytest.approx(0.019463779754005373, abs=1e-10)
    assert float(native_by_factors[pair]["Gamma"]) == pytest.approx(0.02)
    assert result.base_npv - float(native[0]["Base NPV"]) == pytest.approx(-1.0344260644, abs=0.01)

    market = valuation.sensitivity_market.market
    cashflow_specs = compile_cashflow_specs(scope.request, index_overrides=market.index_overrides)

    def independent_npv(state):
        with coupon_mode(_coupon_policy(PINNED, "useAtParCouponsTrades")):
            flows = evaluate_cashflows(scope.request, cashflow_specs, state.market)
            return price(scope.request.context, scope.request.portfolio, flows,
                         state.market).npvs["FXFWD_EURUSD_10Y"]

    eur_10y = next(item for item in shifts if item.key.qualifier == "EUR"
                   and item.key.coordinate_value("pillar") == "10Y")
    eur_15y = next(item for item in shifts if item.key.qualifier == "EUR"
                   and item.key.coordinate_value("pillar") == "15Y")
    tenor_grid = tuple(item.key.coordinate_value("pillar") for item in shifts
                       if item.key.kind == "DISCOUNT_CURVE" and item.currency == "EUR")
    independent = bump_ore_discount_curve(
        valuation.sensitivity_market,
        OREDiscountCurveBump("EUR", "10Y", tenor_grid, eur_10y.size, "absolute", "up"))
    production_up = next(item for item in result.scenarios
                         if item.factors == (eur_10y.key,) and item.direction == "up")
    assert production_up.npv == pytest.approx(independent_npv(independent), abs=1e-10)
    joint = bump_ore_discount_curve(independent, OREDiscountCurveBump(
        "EUR", "15Y", tenor_grid, eur_15y.size, "absolute", "up"))
    production_joint = next(item for item in result.scenarios
                            if item.factors == (eur_10y.key, eur_15y.key)
                            and item.direction == "joint_up")
    assert production_joint.npv == pytest.approx(independent_npv(joint), abs=1e-10)
    fx_shift = next(item for item in shifts if item.key.kind == "FX_SPOT")
    independent_fx = bump_ore_fx_spot(
        valuation.sensitivity_market,
        OREFxSpotBump(fx_shift.fx_spot_binding, fx_shift.size, "relative", "up"))
    production_fx_up = next(item for item in result.scenarios
                            if item.factors == (fx_shift.key,) and item.direction == "up")
    assert production_fx_up.npv == pytest.approx(independent_npv(independent_fx), abs=1e-10)


@pytest.mark.skipif(not PINNED.exists(), reason="pinned PythonORE source checkout unavailable")
def test_market_risk_cross_currency_recipe_uses_selected_alternate_curve_id(tmp_path):
    scope = build_market_risk_fx_scope(PINNED)
    market_root = ET.parse(scope.request.market_config_file).getroot()
    for node in market_root.findall(".//DiscountingCurve"):
        if (node.text or "").strip() == "Yield/USD/USD-IN-EUR":
            node.text = "Yield/USD/USD-IN-EUR_ALT"
    alternate_market = tmp_path / "todaysmarket-alt.xml"
    ET.ElementTree(market_root).write(alternate_market, encoding="utf-8", xml_declaration=True)

    curve_root = ET.parse(scope.request.curve_config_file).getroot()
    selected = [node for node in curve_root.findall("./YieldCurves/YieldCurve")
                if (node.findtext("./CurveId") or "").strip() == "USD-IN-EUR"]
    assert len(selected) == 1
    selected[0].find("./CurveId").text = "USD-IN-EUR_ALT"
    alternate_curve_config = tmp_path / "curveconfig-alt.xml"
    ET.ElementTree(curve_root).write(alternate_curve_config, encoding="utf-8", xml_declaration=True)

    alternate_request = replace(scope.request, market_config_file=alternate_market,
                                curve_config_file=alternate_curve_config)
    needed_pairs = {frozenset((scope.request.context.base_currency, currency))
                    for trade in scope.request.portfolio
                    for currency in (trade.bought_currency, trade.sold_currency)
                    if currency != scope.request.context.base_currency}
    needed_currencies = {scope.request.context.base_currency}
    for trade in scope.request.portfolio:
        needed_currencies.update((trade.bought_currency, trade.sold_currency))
    selected = resolve_market_risk_sensitivity_scope(
        scope.request.input_dir / "sensitivity.xml", audit_market_risk_entrypoint(PINNED),
        alternate_request, needed_pairs, needed_currencies)
    usd_node = selected.registry.resolve(
        RiskFactorKey("DISCOUNT_CURVE", "USD", {"pillar": "10Y"})).source_key
    eur_node = selected.registry.resolve(
        RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": "10Y"})).source_key
    assert usd_node.value == "discount-curve/USD-IN-EUR_ALT/USD/10Y"
    assert eur_node.value == "discount-curve/EUR1D/EUR/10Y"
    built = build_market_risk_cross_currency_market(
        PINNED, alternate_request, _fx_shifts(scope))
    assert built.curve_evidences[0].curve_id == "USD-IN-EUR_ALT"
    assert "USD" in built.market.discount_curves
    assert built.market.provenance["discount:USD"]["curve_id"] == "USD-IN-EUR_ALT"


@pytest.mark.skipif(not PINNED.exists(), reason="pinned PythonORE source checkout unavailable")
def test_market_risk_cross_currency_recipe_rejects_missing_selected_fx_source(tmp_path):
    scope = build_market_risk_fx_scope(PINNED)
    root = ET.parse(scope.request.market_config_file).getroot()
    for parent in root.findall("./FxSpots"):
        for node in tuple(parent.findall("./FxSpot")):
            if (node.get("pair") or "").upper() == "EURUSD":
                parent.remove(node)
    missing_config = tmp_path / "todaysmarket-no-eurusd.xml"
    ET.ElementTree(root).write(missing_config, encoding="utf-8", xml_declaration=True)

    request = replace(scope.request, market_config_file=missing_config)
    with pytest.raises(UnsupportedSensitivityError, match="no FX source for USD/EUR"):
        build_market_risk_cross_currency_market(PINNED, request, _fx_shifts(scope))

