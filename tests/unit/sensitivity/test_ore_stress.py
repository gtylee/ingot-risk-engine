
from tests.fixtures.test_source_roots import PYTHONORE_ROOT
from dataclasses import replace
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.risk_inputs.ore_market import reprice_raw_stress_request
from ingot.adapters.risk_inputs.ore_sensitivity import resolve_sensitivity
from ingot.adapters.risk_inputs.ore_stress import resolve_stress_case
from ingot.market import compile_cashflow_specs, evaluate_cashflows
from ingot.market.build import build_market_from_snapshot
from ingot.ore_definitions import parse_stress_xml
from ingot.pricing import price
from ingot.risk_factors import (OREFactorLabel, ORELayout, ORELayoutEntry, QuoteKey,
                                RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry)
from ingot.sensitivity.types import UnsupportedSensitivityError


ROOT = Path(__file__).resolve().parents[2] / "fixtures"
SWAP = ROOT / "minimal_eur_swap/Input/ore.xml"
FX = ROOT / "fx_gbp_usd/Input/ore.xml"
PINNED_PYTHONORE = PYTHONORE_ROOT
PINNED_MARKETRISK_SENSITIVITY = (
    PINNED_PYTHONORE / "Examples/MarketRisk/Input/SensiSmile/sensitivity.xml")


def _direct_curve_registry(ore_xml: Path):
    request = read_request(ore_xml)
    snapshot = load_market_snapshot(request)
    discount_curve = snapshot.currency_discount_curves["EUR"]
    discount_quote = next(qid for qid, _ in snapshot.curve_quotes[discount_curve]
                          if qid.endswith("/1Y"))
    index_name = "EUR-EURIBOR-6M"
    index_curve = snapshot.index_forward_curves[index_name]
    index_quote = next(qid for qid, _ in snapshot.curve_quotes[index_curve]
                       if qid.endswith("/1Y"))
    discount = RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": "1Y"})
    index = RiskFactorKey("INDEX_CURVE", index_name, {"tenor": "1Y"})
    registry = RiskFactorRegistry((
        RiskFactorDefinition(discount, "zero_rate", "decimal", "EUR", "interest_rate",
                             QuoteKey(discount_quote)),
        RiskFactorDefinition(index, "zero_rate", "decimal", "EUR", "interest_rate",
                             QuoteKey(index_quote))),
        (ORELayout("stress-v1", (
            ORELayoutEntry(OREFactorLabel("DiscountCurve", "EUR", 0), discount),
            ORELayoutEntry(OREFactorLabel("IndexCurve", index_name, 0), index))),))
    return registry, (discount, index)


def _price_independent_raw_state(ore_xml: Path, quote_updates: dict[str, float],
                                 trade_ids: tuple[str, ...]) -> float:
    request = read_request(ore_xml)
    snapshot = load_market_snapshot(request)
    quotes = dict(snapshot.quote_values)
    quotes.update(quote_updates)
    curve_quotes = {curve: tuple((qid, quotes[qid]) for qid, _ in entries)
                    for curve, entries in snapshot.curve_quotes.items()}
    fx_spots = {pair: quotes[f"FX/RATE/{pair[0]}/{pair[1]}"]
                for pair in snapshot.fx_spots}
    changed = replace(snapshot, quote_values=quotes, curve_quotes=curve_quotes,
                      fx_spots=fx_spots)
    market = build_market_from_snapshot(request, changed)
    flows = evaluate_cashflows(
        request, compile_cashflow_specs(request, index_overrides=snapshot.index_overrides), market)
    result = price(request.context, request.portfolio, flows, market)
    return sum(result.npvs[trade_id] for trade_id in trade_ids)


def test_raw_quote_parallel_rate_stress_rebuilds_both_selected_roles():
    registry, keys = _direct_curve_registry(SWAP)
    definitions = parse_stress_xml("""<StressTesting>
      <UseSpreadedTermStructures>false</UseSpreadedTermStructures>
      <StressTest id="parallel_eur_rates">
        <DiscountCurves><DiscountCurve ccy="EUR">
          <ShiftType>Absolute</ShiftType><Shifts>0.0001</Shifts>
          <ShiftTenors>1Y</ShiftTenors>
        </DiscountCurve></DiscountCurves>
        <IndexCurves><IndexCurve index="EUR-EURIBOR-6M">
          <ShiftType>Absolute</ShiftType><Shifts>0.0002</Shifts>
          <ShiftTenors>1Y</ShiftTenors>
        </IndexCurve></IndexCurves>
      </StressTest>
    </StressTesting>""")
    case = resolve_stress_case(definitions, "parallel_eur_rates", registry, "stress-v1")
    selected = (read_request(SWAP).portfolio[0].trade_id,)
    result = reprice_raw_stress_request(SWAP, case_name=case.name, shifts=case.shifts,
                                        registry=registry, layout_version="stress-v1",
                                        trade_ids=selected)
    quote_updates = {quote_id: bumped for _key, quote_id, _base, bumped in result.quote_changes}
    independent = _price_independent_raw_state(SWAP, quote_updates, selected)
    assert result.case_name == "parallel_eur_rates"
    assert tuple(change[0] for change in result.quote_changes) == keys
    assert result.base_npv == pytest.approx(
        _price_independent_raw_state(SWAP, {}, selected), abs=1e-10)
    assert result.stressed_npv == pytest.approx(independent, abs=1e-10)
    assert result.delta_pnl == pytest.approx(result.stressed_npv - result.base_npv, abs=1e-12)
    assert result.base_npv == pytest.approx(1335.2141766389686, abs=1e-8, rel=0)
    assert result.stressed_npv == pytest.approx(-31578.393348048194, abs=1e-8, rel=0)
    assert result.delta_pnl == pytest.approx(-32913.60752468716, abs=1e-8, rel=0)


def test_raw_quote_relative_fx_stress_preserves_quote_orientation():
    request = read_request(FX)
    snapshot = load_market_snapshot(request)
    key = RiskFactorKey("FX_SPOT", "EUR/GBP")
    quote_id = "FX/RATE/EUR/GBP"
    registry = RiskFactorRegistry((RiskFactorDefinition(
        key, "spot", "quote_per_base", "EUR", "fx", QuoteKey(quote_id)),),
        (ORELayout("stress-fx-v1", (ORELayoutEntry(
            OREFactorLabel("FXSpot", "EURGBP", 0), key),)),))
    definitions = parse_stress_xml("""<StressTesting>
      <StressTest id="eur_gbp_spot_up"><FxSpots><FxSpot ccypair="EURGBP">
        <ShiftType>Relative</ShiftType><ShiftSize>0.01</ShiftSize>
      </FxSpot></FxSpots></StressTest>
    </StressTesting>""")
    case = resolve_stress_case(definitions, "eur_gbp_spot_up", registry, "stress-fx-v1")
    selected = (request.portfolio[0].trade_id,)
    result = reprice_raw_stress_request(FX, case_name=case.name, shifts=case.shifts,
                                        registry=registry, layout_version="stress-fx-v1",
                                        trade_ids=selected)
    _key, changed_quote, base, bumped = result.quote_changes[0]
    assert changed_quote == quote_id
    assert base == snapshot.quote_values[quote_id] == 0.75
    assert bumped == pytest.approx(0.7575)
    assert result.stressed_npv == pytest.approx(
        _price_independent_raw_state(FX, {quote_id: bumped}, selected), abs=1e-10)
    assert result.base_npv == pytest.approx(35.17265901248902, abs=1e-8, rel=0)
    # Fresh pinned ORE on the exact base and stressed raw sources returns
    # 35.172659 EUR for both states (36.929287 USD local). The direct
    # configured GBP/USD trade spot and USD/EUR reporting conversion did not
    # move. Only the GBP notional reporting conversion is changed.
    assert result.stressed_npv == pytest.approx(35.17265901248902, abs=1e-8, rel=0)
    assert result.delta_pnl == pytest.approx(0., abs=1e-8, rel=0)


@pytest.mark.parametrize("source", [
    """<StressTesting><UseSpreadedTermStructures>true</UseSpreadedTermStructures>
      <StressTest id="x"><FxSpots><FxSpot ccypair="EURGBP">
      <ShiftType>Relative</ShiftType><ShiftSize>0.01</ShiftSize>
      </FxSpot></FxSpots></StressTest></StressTesting>""",
    """<StressTesting><StressTest id="x"><ParShifts><IRCurves>true</IRCurves></ParShifts>
      <DiscountCurves><DiscountCurve ccy="EUR"><ShiftType>Absolute</ShiftType>
      <Shifts>0.01</Shifts><ShiftTenors>1Y</ShiftTenors></DiscountCurve>
      </DiscountCurves></StressTest></StressTesting>""",
])
def test_spreaded_and_par_stress_requests_fail_closed(source):
    registry, _ = _direct_curve_registry(SWAP)
    definitions = parse_stress_xml(source)
    with pytest.raises(UnsupportedSensitivityError):
        resolve_stress_case(definitions, "x", registry, "stress-v1")


def test_capfloor_stress_keeps_expiry_strike_and_index_dimensions_unsupported():
    source = """<StressTesting><StressTest id="capfloor">
      <CapFloorVolatilities><CapFloorVolatility ccy="USD">
        <ShiftType>Absolute</ShiftType><ShiftExpiries>1Y</ShiftExpiries>
        <ShiftStrikes>0.01</ShiftStrikes>
        <Shifts><Shift tenor="1Y">0.0001</Shift></Shifts>
      </CapFloorVolatility></CapFloorVolatilities>
    </StressTest></StressTesting>"""
    case = parse_stress_xml(source)
    registry, _ = _direct_curve_registry(SWAP)
    with pytest.raises(UnsupportedSensitivityError,
                       match="index, expiry, strike, quote grid, and surface rebuild"):
        resolve_stress_case(case, "capfloor", registry, "stress-v1")


def test_original_capfloor_sensitivity_parser_retains_index_dimension():
    source = """<SensitivityAnalysis><CapFloorVolatilities>
      <CapFloorVolatility ccy="USD"><ShiftType>Absolute</ShiftType>
        <ShiftSize>0.0001</ShiftSize><ShiftExpiries>1Y,2Y</ShiftExpiries>
        <ShiftStrikes>0.01,0.02</ShiftStrikes><Index>USD-LIBOR-3M</Index>
      </CapFloorVolatility></CapFloorVolatilities></SensitivityAnalysis>"""
    from ingot.ore_definitions import parse_sensitivity_xml

    parsed = parse_sensitivity_xml(source)
    shift, = parsed.shifts
    assert shift.index == "USD-LIBOR-3M"
    assert shift.expiries == ("1Y", "2Y")
    assert shift.strikes == (0.01, 0.02)
    with pytest.raises(UnsupportedSensitivityError,
                       match="index, expiry, strike, selected quote-grid, and surface-rebuild"):
        resolve_sensitivity(parsed, RiskFactorRegistry(), "unbound")


@pytest.mark.skipif(not PINNED_MARKETRISK_SENSITIVITY.exists(),
                    reason="pinned PythonORE MarketRisk source checkout unavailable")
def test_pinned_marketrisk_source_audit_and_capfloor_bump_dimensions():
    from ingot.adapters.risk_inputs.market_risk import audit_market_risk_entrypoint
    from ingot.ore_definitions import (RiskDefinitionError, parse_sensitivity_xml,
                                       parse_stress_xml)

    # The raw MarketRisk files are byte-identical between the historic
    # PythonORE example and the public ORE ancestor. Verify the source blob,
    # rather than requiring a private historical repository's HEAD.
    import json
    from hashlib import sha256
    manifest = json.loads((ROOT / "ore_source_manifest.json").read_text())
    relative = PINNED_MARKETRISK_SENSITIVITY.relative_to(PINNED_PYTHONORE).as_posix()
    assert sha256(PINNED_MARKETRISK_SENSITIVITY.read_bytes()).hexdigest() == (
        manifest["files_sha256"][relative])
    audit = audit_market_risk_entrypoint(
        PINNED_PYTHONORE / "Examples/MarketRisk/Input/ore_sensi.xml")
    assert audit.active_analytics == ("npv", "cashflow", "curves", "sensitivity")
    assert {"DiscountCurves", "IndexCurves", "FxSpots", "CapFloorVolatilities"} <= set(
        audit.risk_families)
    assert not audit.executable
    with pytest.raises(RiskDefinitionError, match="unsupported SensitivityAnalysis children"):
        parse_sensitivity_xml(PINNED_PYTHONORE / "Examples/MarketRisk/Input/sensitivity.xml")
    with pytest.raises(RiskDefinitionError, match="unsupported StressTest children"):
        parse_stress_xml(PINNED_PYTHONORE / "Examples/MarketRisk/Input/stresstest.xml")

    source_root = ET.parse(PINNED_MARKETRISK_SENSITIVITY).getroot()
    selected = ET.Element("SensitivityAnalysis")
    selected.append(deepcopy(source_root.find("./CapFloorVolatilities")))
    parsed = parse_sensitivity_xml(ET.tostring(selected, encoding="unicode"))
    assert [(shift.qualifier, shift.index, len(shift.expiries), len(shift.strikes))
            for shift in parsed.shifts] == [
                ("EUR", "EUR-EURIBOR-6M", 6, 5),
                ("USD", "USD-LIBOR-3M", 6, 5)]
