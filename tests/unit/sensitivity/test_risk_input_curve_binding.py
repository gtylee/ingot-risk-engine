from dataclasses import replace
from pathlib import Path
import shutil

import pytest

from ingot.adapters.ore_input import read_request
from ingot.adapters.risk_inputs.ore_market import reprice_raw_request
from ingot.adapters.risk_inputs.ore_fx_risk_market import load_fx_risk_market_snapshot
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.errors import UnsupportedInputError
from ingot.market import compile_cashflow_specs, evaluate_cashflows
from ingot.market.build import build_market_from_snapshot
from ingot.pricing import price
from ingot.ore_definitions import parse_sensitivity_xml
from ingot.risk_factors import (BuiltNodeKey, OREFactorLabel, ORELayout, ORELayoutEntry, QuoteKey,
                                RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry)
from ingot.sensitivity.types import UnsupportedSensitivityError
from ingot.sensitivity.fx_spot import FxSpotOrientation
from ingot.adapters.risk_inputs.ore_sensitivity import resolve_sensitivity


FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
SWAP = FIXTURES / "minimal_eur_swap/Input/ore.xml"
FX = FIXTURES / "fx_gbp_usd/Input/ore.xml"
OIS = FIXTURES / "gbp_usd_ois_bootstrap/Input/ore.xml"


def _independent_price(ore_xml, quote_id, value, trade_ids, selected_snapshot=None):
    request = read_request(ore_xml)
    snapshot = selected_snapshot or load_market_snapshot(request)
    values = dict(snapshot.quote_values)
    values[quote_id] = value
    curves = {name: tuple((qid, values[qid]) for qid, _ in entries)
              for name, entries in snapshot.curve_quotes.items()}
    spots = {pair: values[f"FX/RATE/{pair[0]}/{pair[1]}"] for pair in snapshot.fx_spots}
    market = build_market_from_snapshot(request, replace(snapshot, quote_values=values,
                                                         curve_quotes=curves, fx_spots=spots))
    flows = evaluate_cashflows(request, compile_cashflow_specs(request), market)
    result = price(request.context, request.portfolio, flows, market)
    return sum(result.npvs[trade_id] for trade_id in trade_ids)


def _discount_sensitivity(ore_xml, currency, quote_id):
    key = RiskFactorKey("DISCOUNT_CURVE", currency, {"pillar": "1Y"})
    registry = RiskFactorRegistry((RiskFactorDefinition(
        key, "zero_rate", "decimal", currency, "interest_rate", QuoteKey(quote_id)),),
        (ORELayout("raw-v1", (ORELayoutEntry(OREFactorLabel("DiscountCurve", currency, 0), key),)),))
    xml = f'''<SensitivityAnalysis><DiscountCurves><DiscountCurve ccy="{currency}">
      <ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize><ShiftScheme>Central</ShiftScheme>
      <ShiftTenors>1Y</ShiftTenors></DiscountCurve></DiscountCurves></SensitivityAnalysis>'''
    return registry, resolve_sensitivity(parse_sensitivity_xml(xml), registry, "raw-v1").shifts


def _fx_sensitivity(node_pair, quote_id, shift_type, shift_size, scheme="Central"):
    key = RiskFactorKey("FX_SPOT", f"{node_pair[0]}/{node_pair[1]}")
    registry = RiskFactorRegistry((RiskFactorDefinition(
        key, "spot", "quote_per_base", "EUR", "fx", QuoteKey(quote_id)),),
        (ORELayout("raw-v1", (ORELayoutEntry(
            OREFactorLabel("FXSpot", "".join(node_pair), 0), key),)),))
    xml = f'''<SensitivityAnalysis><FxSpots><FxSpot ccypair="{"".join(node_pair)}">
      <ShiftType>{shift_type}</ShiftType><ShiftSize>{shift_size}</ShiftSize>
      <ShiftScheme>{scheme}</ShiftScheme></FxSpot></FxSpots></SensitivityAnalysis>'''
    return registry, resolve_sensitivity(parse_sensitivity_xml(xml), registry, "raw-v1").shifts


def test_credit_curve_sensitivity_uses_explicit_obligor_currency_and_average_hazard_node():
    key = RiskFactorKey("SURVIVAL_PROBABILITY", "CPTY_A", {"pillar": "5Y"})
    registry = RiskFactorRegistry((RiskFactorDefinition(
        key, "average_hazard", "decimal", "USD", "credit",
        BuiltNodeKey("DefaultCurves/CPTY_A/5Y")),),
        (ORELayout("raw-v1", (ORELayoutEntry(
            OREFactorLabel("SurvivalProbability", "CPTY_A", 0), key),)),))
    xml = '''<SensitivityAnalysis><CreditCurves><CreditCurve name="CPTY_A">
      <Currency>USD</Currency><ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize>
      <ShiftScheme>Forward</ShiftScheme><ShiftTenors>5Y</ShiftTenors>
    </CreditCurve></CreditCurves><ComputeGamma>false</ComputeGamma></SensitivityAnalysis>'''
    resolved, = resolve_sensitivity(parse_sensitivity_xml(xml), registry, "raw-v1").shifts
    assert resolved.key == key
    assert resolved.source_role == "DefaultCurves"
    assert resolved.representation == "average_hazard"
    assert resolved.currency == "USD"
    with pytest.raises(UnsupportedSensitivityError, match="explicit source currency"):
        resolve_sensitivity(parse_sensitivity_xml(xml.replace("<Currency>USD</Currency>",
                              "<Currency>EUR</Currency>")), registry, "raw-v1")


def _synthetic_fx_case(tmp_path):
    case = tmp_path / "synthetic-inverse-fx"
    shutil.copytree(FX.parent, case / "Input")
    ore = case / "Input/ore.xml"
    market = case / "Input/market_20160205_flat.txt"
    contents = market.read_text(encoding="utf-8")
    original = "20160205 FX/RATE/EUR/USD 1.05"
    assert contents.count(original) == 1
    market.write_text(contents.replace(original, "20160205 FX/RATE/EUR/USD 1.08", 1),
                      encoding="utf-8")
    ore_contents = ore.read_text(encoding="utf-8")
    ore.write_text(ore_contents.replace(
        '<Parameter name="pricing">default</Parameter>',
        '<Parameter name="pricing">default</Parameter>\n'
        '    <Parameter name="sensitivity">risk-fx</Parameter>'), encoding="utf-8")
    market_config = ore.parent / "todaysmarket.xml"
    market_contents = market_config.read_text(encoding="utf-8")
    market_config.write_text(market_contents.replace(
        "</TodaysMarket>",
        '<Configuration id="risk-fx"><FxSpotsId>fx-risk</FxSpotsId></Configuration>\n'
        '<FxSpots id="fx-risk">\n'
        '  <FxSpot pair="EURGBP">FX/EUR/GBP</FxSpot>\n'
        '  <FxSpot pair="EURUSD">FX/EUR/USD</FxSpot>\n'
        '</FxSpots></TodaysMarket>'), encoding="utf-8")
    return ore


def _add_risk_fx_spot(market_config, pair, reference):
    contents = market_config.read_text(encoding="utf-8")
    start = contents.index('<FxSpots id="fx-risk">')
    end = contents.index("</FxSpots>", start)
    contents = contents[:end] + f'<FxSpot pair="{pair}">{reference}</FxSpot>' + contents[end:]
    market_config.write_text(contents, encoding="utf-8")


def _remove_fx_spot_pair(market_config, pair):
    contents = market_config.read_text(encoding="utf-8")
    mapping = f'<FxSpot pair="{pair}">FX/{pair[:3]}/{pair[3:]}</FxSpot>'
    assert contents.count(mapping) >= 1
    market_config.write_text(contents.replace(mapping, ""), encoding="utf-8")


def _market_rate_case(tmp_path):
    case = tmp_path / "market-rate-case"
    shutil.copytree(OIS.parent, case / "Input")
    ore = case / "Input/ore.xml"
    market_config = case / "Input/todaysmarket.xml"
    market_config.write_text(market_config.read_text(encoding="utf-8").replace(
        "</TodaysMarket>", '<IndexForwardingCurves id="default"><Index name="GBP-SONIA">'
        "Yield/GBP/GBP1D</Index></IndexForwardingCurves></TodaysMarket>"), encoding="utf-8")
    request = read_request(ore)
    key = RiskFactorKey("INDEX_CURVE", "GBP-SONIA", {"tenor": "1Y"})
    pricing = load_market_snapshot(request)
    # The ordinary FX portfolio uses GBP1D for discounting but does not use
    # an index. Its complete resolved role still advertises the SONIA alias.
    assert "GBP-SONIA" not in pricing.index_forward_curves
    selected = pricing.selected_market_role.objects["IndexForwardingCurves"]
    assert selected.values["GBP-SONIA"] == "Yield/GBP/GBP1D"
    assert selected.source_ids["GBP-SONIA"] == "default"
    snapshot = load_market_snapshot(request, risk_factor_keys=(key,))
    assert snapshot.selected_market_role == pricing.selected_market_role
    assert dict(snapshot.curve_quotes) == dict(pricing.curve_quotes)
    quote_id = next(qid for qid, _ in snapshot.curve_quotes["GBP1D"] if qid.endswith("/1Y"))
    xml = '''<SensitivityAnalysis><IndexCurves><IndexCurve index="GBP-SONIA">
      <ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize><ShiftScheme>Forward</ShiftScheme>
      <ShiftTenors>1Y</ShiftTenors></IndexCurve></IndexCurves></SensitivityAnalysis>'''
    definitions = parse_sensitivity_xml(xml)
    return ore, snapshot, quote_id, key, definitions


def test_alternate_configured_discount_curve_name_is_bound_by_market_role(tmp_path):
    case = tmp_path / "alternate-discount"
    shutil.copytree(FX.parent, case / "Input")
    ore = case / "Input/ore.xml"
    for name in ("todaysmarket.xml", "curveconfig.xml", "market_20160205_flat.txt"):
        path = case / "Input" / name
        path.write_text(path.read_text(encoding="utf-8").replace("USD1D", "USD_DISCOUNT_ALT"),
                        encoding="utf-8")
    request = read_request(ore)
    snapshot = load_market_snapshot(request)
    assert snapshot.currency_discount_curves["USD"] == "USD_DISCOUNT_ALT"
    quote_id = snapshot.curve_quotes["USD_DISCOUNT_ALT"][0][0]
    registry, shifts = _discount_sensitivity(ore, "USD", quote_id)
    selected = (request.portfolio[0].trade_id,)
    result = reprice_raw_request(ore, shifts=shifts, registry=registry, layout_version="raw-v1",
                                 compute_gamma=False, trade_ids=selected)
    factor = result.result.factors[0]
    base = snapshot.quote_values[quote_id]
    assert factor.shift.source_key == QuoteKey(quote_id)
    assert factor.delta_pnl == pytest.approx((
        _independent_price(ore, quote_id, base + factor.actual_shift, selected)
        - _independent_price(ore, quote_id, base - factor.actual_shift, selected)) / 2, abs=1e-10)


def test_discount_factor_cannot_bind_projection_curve_quote():
    request = read_request(SWAP)
    snapshot = load_market_snapshot(request)
    projection = snapshot.index_forward_curves["EUR-EURIBOR-6M"]
    projection_quote = snapshot.curve_quotes[projection][0][0]
    registry, shifts = _discount_sensitivity(SWAP, "EUR", projection_quote)
    with pytest.raises(UnsupportedSensitivityError, match="selected role and bucket"):
        reprice_raw_request(SWAP, shifts=shifts, registry=registry,
                            layout_version="raw-v1", compute_gamma=False)


def test_named_index_market_rate_rebuild_uses_selected_configured_curve(tmp_path):
    ore, snapshot, quote_id, key, definitions = _market_rate_case(tmp_path)
    assert snapshot.index_forward_curves["GBP-SONIA"] == "GBP1D"
    registry = RiskFactorRegistry((RiskFactorDefinition(
        key, "market_rate", "decimal", "GBP", "interest_rate", QuoteKey(quote_id)),),
        (ORELayout("raw-v1", (ORELayoutEntry(OREFactorLabel("IndexCurve", "GBP-SONIA", 0), key),)),))
    shifts = resolve_sensitivity(definitions, registry, "raw-v1").shifts
    selected = ("FX_GBP_USD_1Y",)
    result = reprice_raw_request(ore, shifts=shifts, registry=registry, layout_version="raw-v1",
                                 compute_gamma=False, trade_ids=selected)
    base = snapshot.quote_values[quote_id]
    factor = result.result.factors[0]
    assert factor.shift.currency == "GBP"
    assert factor.delta_pnl == pytest.approx(
        _independent_price(ore, quote_id, base + factor.actual_shift, selected, snapshot)
        - _independent_price(ore, quote_id, base, selected, snapshot), abs=1e-8)


def test_requested_independent_index_curve_is_materialized_without_activating_unused_role(tmp_path):
    """Source inventory survives pricing scope; explicit risk adds a true extra curve."""
    from xml.etree import ElementTree as ET

    ore, _, _, key, _ = _market_rate_case(tmp_path)
    curve_config = ore.parent / "curveconfig.xml"
    tree = ET.parse(curve_config)
    curve_nodes = tree.getroot().find("YieldCurves")
    quote_id = "ZERO/RATE/GBP/GBP_PROJ_ALT/A365/1Y"
    curve_nodes.append(ET.fromstring(f"""
      <YieldCurve><CurveId>GBP_PROJ_ALT</CurveId><CurveDescription>Distinct projection</CurveDescription>
        <Currency>GBP</Currency><DiscountCurve/><Segments><Direct><Type>Zero</Type>
        <Quotes><Quote>{quote_id}</Quote></Quotes>
        <Conventions>GBP-ZERO-CONVENTIONS-TENOR-BASED</Conventions>
        </Direct></Segments><InterpolationVariable>Discount</InterpolationVariable>
        <InterpolationMethod>LogLinear</InterpolationMethod><YieldCurveDayCounter>A365</YieldCurveDayCounter>
      </YieldCurve>"""))
    tree.write(curve_config)
    market_config = ore.parent / "todaysmarket.xml"
    tree = ET.parse(market_config)
    mappings = tree.getroot().find("IndexForwardingCurves")
    mappings.find("Index[@name='GBP-SONIA']").text = "Yield/GBP/GBP_PROJ_ALT"
    # Unrequested separate role entry must not force an unsupported curve
    # recipe or an unused quote into either the ordinary or scoped risk view.
    ET.SubElement(mappings, "Index", name="GBP-LIBOR-3M").text = "Yield/GBP/UNUSED_MISSING_CURVE"
    tree.write(market_config)
    request = read_request(ore)
    with request.market_data_file.open("a") as stream:
        stream.write(f"\n20160205 {quote_id} 0.04\n")
    pricing = load_market_snapshot(request)
    inventory = pricing.selected_market_role.objects["IndexForwardingCurves"].values
    assert inventory["GBP-SONIA"] == "Yield/GBP/GBP_PROJ_ALT"
    assert inventory["GBP-LIBOR-3M"] == "Yield/GBP/UNUSED_MISSING_CURVE"
    assert not pricing.index_forward_curves
    assert "GBP_PROJ_ALT" not in pricing.curve_specs and quote_id not in pricing.quote_values
    risk = load_market_snapshot(request, risk_factor_keys=(key,))
    assert dict(risk.index_forward_curves) == {"GBP-SONIA": "GBP_PROJ_ALT"}
    assert set(risk.curve_specs) == {*pricing.curve_specs, "GBP_PROJ_ALT"}
    assert risk.quote_values[quote_id] == 0.04
    assert risk.selected_market_role == pricing.selected_market_role
    missing = RiskFactorKey("INDEX_CURVE", "GBP-LIBOR-3M", {"tenor": "1Y"})
    with pytest.raises(UnsupportedInputError, match="selected yield curve definition"):
        load_market_snapshot(request, risk_factor_keys=(key, missing))
    market = build_market_from_snapshot(request, risk)
    assert set(market.forwarding_curves) == {"GBP-SONIA"}
    assert market.provenance["forward:GBP-SONIA"]["curve_id"] == "GBP_PROJ_ALT"
    # The FX-only portfolio is independent of this genuinely distinct
    # index curve; the selected risk row is computed (zero), not omitted.
    registry = RiskFactorRegistry((RiskFactorDefinition(
        key, "market_rate", "decimal", "GBP", "interest_rate", QuoteKey(quote_id)),),
        (ORELayout("raw-v1", (ORELayoutEntry(OREFactorLabel("IndexCurve", "GBP-SONIA", 0), key),)),))
    definitions = parse_sensitivity_xml("""<SensitivityAnalysis><IndexCurves>
        <IndexCurve index="GBP-SONIA"><ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize>
        <ShiftScheme>Forward</ShiftScheme><ShiftTenors>1Y</ShiftTenors></IndexCurve>
        </IndexCurves></SensitivityAnalysis>""")
    shifts = resolve_sensitivity(definitions, registry, "raw-v1").shifts
    result = reprice_raw_request(ore, shifts=shifts, registry=registry,
                                 layout_version="raw-v1", compute_gamma=False,
                                 trade_ids=("FX_GBP_USD_1Y",))
    assert len(result.result.factors) == 1
    factor = result.result.factors[0]
    assert factor.shift.source_key == QuoteKey(quote_id)
    assert factor.delta_pnl == pytest.approx(0, abs=1e-10)


def test_market_rate_source_rejects_index_curve_currency_mismatch(tmp_path):
    ore, _snapshot, quote_id, key, definitions = _market_rate_case(tmp_path)
    registry = RiskFactorRegistry((RiskFactorDefinition(
        key, "market_rate", "decimal", "CAD", "interest_rate", QuoteKey(quote_id)),),
        (ORELayout("raw-v1", (ORELayoutEntry(OREFactorLabel("IndexCurve", "GBP-SONIA", 0), key),)),))
    shifts = resolve_sensitivity(definitions, registry, "raw-v1").shifts
    with pytest.raises(UnsupportedSensitivityError, match="source currency differs"):
        reprice_raw_request(ore, shifts=shifts, registry=registry, layout_version="raw-v1",
                            compute_gamma=False)


def test_market_rate_source_cannot_bind_a_different_tenor_bucket(tmp_path):
    ore, _snapshot, quote_id, _key, _definitions = _market_rate_case(tmp_path)
    key = RiskFactorKey("INDEX_CURVE", "GBP-SONIA", {"tenor": "2Y"})
    registry = RiskFactorRegistry((RiskFactorDefinition(
        key, "market_rate", "decimal", "GBP", "interest_rate", QuoteKey(quote_id)),),
        (ORELayout("raw-v1", (ORELayoutEntry(
            OREFactorLabel("IndexCurve", "GBP-SONIA", 0), key),)),))
    xml = '''<SensitivityAnalysis><IndexCurves><IndexCurve index="GBP-SONIA">
      <ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize>
      <ShiftScheme>Forward</ShiftScheme><ShiftTenors>2Y</ShiftTenors>
    </IndexCurve></IndexCurves></SensitivityAnalysis>'''
    shifts = resolve_sensitivity(parse_sensitivity_xml(xml), registry, "raw-v1").shifts
    with pytest.raises(UnsupportedSensitivityError, match="quote differs from the selected index bucket"):
        reprice_raw_request(ore, shifts=shifts, registry=registry,
                            layout_version="raw-v1", compute_gamma=False)


@pytest.mark.parametrize(("shift_type", "shift_size"), [("Relative", 0.02), ("Absolute", 0.005)])
def test_inverse_fx_node_shifts_rebuild_selected_raw_quote(tmp_path, shift_type, shift_size):
    ore = _synthetic_fx_case(tmp_path)
    request = read_request(ore)
    snapshot = load_market_snapshot(request)
    quote_id = "FX/RATE/EUR/USD"
    registry, shifts = _fx_sensitivity(("USD", "EUR"), quote_id, shift_type, shift_size)
    binding = shifts[0].fx_spot_binding
    assert binding is not None
    assert binding.orientation is FxSpotOrientation.INVERSE
    assert binding.source_pair == ("EUR", "USD")
    risk_snapshot, selected_bindings = load_fx_risk_market_snapshot(
        ore, request, snapshot, shifts)
    assert risk_snapshot.selected_market_role.requested_configuration == "risk-fx"
    assert risk_snapshot.fx_spot_references[("EUR", "USD")] == "FX/EUR/USD"
    assert selected_bindings[shifts[0].key] == binding
    source = snapshot.quote_values[quote_id]
    node = binding.node_value_from_source(source)

    selected = (request.portfolio[0].trade_id,)
    result = reprice_raw_request(ore, shifts=shifts, registry=registry, layout_version="raw-v1",
                                 compute_gamma=True, trade_ids=selected)
    factor = result.result.factors[0]
    if shift_type == "Relative":
        assert factor.actual_shift == pytest.approx(node * shift_size)
        up_node, down_node = node * (1 + shift_size), node * (1 - shift_size)
    else:
        assert factor.actual_shift == pytest.approx(shift_size)
        up_node, down_node = node + shift_size, node - shift_size
    up_source = binding.source_value_from_node(up_node)
    down_source = binding.source_value_from_node(down_node)
    up_npv = _independent_price(ore, quote_id, up_source, selected, risk_snapshot)
    down_npv = _independent_price(ore, quote_id, down_source, selected, risk_snapshot)
    assert result.result.scenarios[1].npv == pytest.approx(up_npv, abs=1e-10)
    assert result.result.scenarios[2].npv == pytest.approx(down_npv, abs=1e-10)
    assert factor.delta_pnl == pytest.approx((up_npv - down_npv) / 2, abs=1e-10)
    assert factor.gamma_pnl == pytest.approx(up_npv - 2 * result.result.base_npv + down_npv, abs=1e-10)


def test_inverse_fx_source_mapping_must_exist_in_selected_market(tmp_path):
    ore = _synthetic_fx_case(tmp_path)
    market_config = ore.parent / "todaysmarket.xml"
    _remove_fx_spot_pair(market_config, "EURUSD")
    registry, shifts = _fx_sensitivity(("USD", "EUR"), "FX/RATE/EUR/USD", "Relative", 0.01)

    with pytest.raises(UnsupportedSensitivityError, match="selected sensitivity market has no FX source"):
        reprice_raw_request(ore, shifts=shifts, registry=registry, layout_version="raw-v1",
                            compute_gamma=False)


def test_direct_fx_node_uses_selected_sensitivity_source_and_rebuilds(tmp_path):
    ore = _synthetic_fx_case(tmp_path)
    market_config = ore.parent / "todaysmarket.xml"
    _add_risk_fx_spot(market_config, "USDEUR", "FX/USD/EUR")
    quote_id = "FX/RATE/USD/EUR"
    (ore.parent / "market_20160205_flat.txt").write_text(
        (ore.parent / "market_20160205_flat.txt").read_text(encoding="utf-8")
        + "\n20160205 FX/RATE/USD/EUR 0.9259259259259259\n", encoding="utf-8")
    request = read_request(ore)
    pricing_snapshot = load_market_snapshot(request)
    registry, shifts = _fx_sensitivity(("USD", "EUR"), quote_id, "Relative", 0.01)
    risk_snapshot, bindings = load_fx_risk_market_snapshot(
        ore, request, pricing_snapshot, shifts)
    binding = bindings[shifts[0].key]
    assert binding.orientation is FxSpotOrientation.DIRECT
    assert risk_snapshot.fx_spot_references[("USD", "EUR")] == "FX/USD/EUR"
    assert ("EUR", "USD") not in risk_snapshot.fx_spot_references

    selected = (request.portfolio[0].trade_id,)
    result = reprice_raw_request(ore, shifts=shifts, registry=registry, layout_version="raw-v1",
                                 compute_gamma=False, trade_ids=selected)
    factor = result.result.factors[0]
    up_source = pricing_snapshot.quote_values[quote_id] + factor.actual_shift
    up_npv = _independent_price(ore, quote_id, up_source, selected, risk_snapshot)
    assert result.result.scenarios[1].npv == pytest.approx(up_npv, abs=1e-10)


def test_selected_direct_fx_mapping_takes_ore_precedence_over_inverse_source(tmp_path):
    ore = _synthetic_fx_case(tmp_path)
    market_config = ore.parent / "todaysmarket.xml"
    contents = market_config.read_text(encoding="utf-8")
    _add_risk_fx_spot(market_config, "USDEUR", "FX/USD/EUR")
    market_data = ore.parent / "market_20160205_flat.txt"
    market_data.write_text(market_data.read_text(encoding="utf-8")
                           + "\n20160205 FX/RATE/USD/EUR 0.9259259259259259\n",
                           encoding="utf-8")
    registry, shifts = _fx_sensitivity(("USD", "EUR"), "FX/RATE/EUR/USD", "Relative", 0.01)

    with pytest.raises(UnsupportedSensitivityError, match="registered FX node/source binding differs"):
        reprice_raw_request(ore, shifts=shifts, registry=registry, layout_version="raw-v1",
                            compute_gamma=False)

def test_third_currency_reporting_preserves_configured_traded_cross_under_inverse_bump(tmp_path):
    ore = _synthetic_fx_case(tmp_path)
    _add_risk_fx_spot(ore.parent / "todaysmarket.xml", "GBPUSD", "FX/GBP/USD")
    request = read_request(ore)
    snapshot = load_market_snapshot(request)
    assert snapshot.fx_spot_references[("GBP","USD")] == "FX/GBP/USD"
    registry, shifts = _fx_sensitivity(("GBP","EUR"), "FX/RATE/EUR/GBP", "Relative", .01)
    risk_snapshot, _ = load_fx_risk_market_snapshot(ore, request, snapshot, shifts)
    assert risk_snapshot.fx_spot_references[("GBP","USD")] == "FX/GBP/USD"
    market = build_market_from_snapshot(request, risk_snapshot)
    flows = evaluate_cashflows(request, compile_cashflow_specs(request), market)
    first, reverse = request.portfolio[:2]
    evaluated = {flow.trade_id:flow for flow in flows}
    forward = evaluated[first.trade_id]
    assert forward.traded_fx_spot == market.fx_spots_asof[("GBP","USD")]
    assert forward.traded_fx_spot != pytest.approx(forward.bought_fx_to_base / forward.sold_fx_to_base)
    # Native physical-forward engine prices first in sold currency.
    local = (first.bought_amount * forward.bought_discount_factor * forward.traded_fx_spot
             - first.sold_amount * forward.sold_discount_factor)
    base = local * forward.sold_fx_to_base
    result = price(request.context,request.portfolio,flows,market)
    assert result.npvs[first.trade_id] == pytest.approx(base, abs=1e-8)
    risk = reprice_raw_request(ore, shifts=shifts, registry=registry,layout_version="raw-v1",
                               compute_gamma=True,trade_ids=(first.trade_id,)).result
    assert risk.base_npv == pytest.approx(base, abs=1e-8)
    assert risk.factors[0].delta_pnl == pytest.approx(0., abs=1e-8)
    assert risk.factors[0].gamma_pnl == pytest.approx(0., abs=1e-8)
    # Inverse trade settles in GBP: only conversion of its unchanged local
    # NPV to EUR depends on the bumped reporting quote, not either PV leg.
    inverse = reprice_raw_request(ore, shifts=shifts, registry=registry,layout_version="raw-v1",
                                  compute_gamma=True,trade_ids=(reverse.trade_id,)).result
    assert inverse.factors[0].delta_pnl == pytest.approx(inverse.base_npv*.01, abs=1e-8)
    assert inverse.factors[0].gamma_pnl == pytest.approx(0., abs=1e-8)
