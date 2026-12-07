from dataclasses import replace
from pathlib import Path
import shutil

import pytest

from ingot.adapters.ore_input import read_request
from ingot.adapters.risk_inputs.ore_market import reprice_raw_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.market import compile_cashflow_specs, evaluate_cashflows
from ingot.market.build import build_market_from_snapshot
from ingot.pricing import price
from ingot.ore_definitions import parse_sensitivity_xml
from ingot.risk_factors import (OREFactorLabel, ORELayout, ORELayoutEntry, QuoteKey,
                                RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry)
from ingot.sensitivity.types import UnsupportedSensitivityError
from ingot.sensitivity.fx_spot import FxSpotOrientation
from ingot.adapters.risk_inputs.ore_sensitivity import resolve_sensitivity


FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
SWAP = FIXTURES / "minimal_eur_swap/Input/ore.xml"
FX = FIXTURES / "fx_gbp_usd/Input/ore.xml"
OIS = FIXTURES / "gbp_usd_ois_bootstrap/Input/ore.xml"


def _independent_price(ore_xml, quote_id, value, trade_ids):
    request = read_request(ore_xml)
    snapshot = load_market_snapshot(request)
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
    return registry, resolve_sensitivity(parse_sensitivity_xml(xml), registry, "raw-v1")


def _fx_sensitivity(node_pair, quote_id, shift_type, shift_size, scheme="Central"):
    key = RiskFactorKey("FX_SPOT", f"{node_pair[0]}/{node_pair[1]}")
    registry = RiskFactorRegistry((RiskFactorDefinition(
        key, "spot", "quote_per_base", "EUR", "fx", QuoteKey(quote_id)),),
        (ORELayout("raw-v1", (ORELayoutEntry(
            OREFactorLabel("FXSpot", "".join(node_pair), 0), key),)),))
    xml = f'''<SensitivityAnalysis><FxSpots><FxSpot ccypair="{"".join(node_pair)}">
      <ShiftType>{shift_type}</ShiftType><ShiftSize>{shift_size}</ShiftSize>
      <ShiftScheme>{scheme}</ShiftScheme></FxSpot></FxSpots></SensitivityAnalysis>'''
    return registry, resolve_sensitivity(parse_sensitivity_xml(xml), registry, "raw-v1")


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
    return ore


def _market_rate_case(tmp_path):
    case = tmp_path / "market-rate-case"
    shutil.copytree(OIS.parent, case / "Input")
    ore = case / "Input/ore.xml"
    market_config = case / "Input/todaysmarket.xml"
    market_config.write_text(market_config.read_text(encoding="utf-8").replace(
        "</TodaysMarket>", '<IndexForwardingCurves id="default"><Index name="GBP-SONIA">'
        "Yield/GBP/GBP1D</Index></IndexForwardingCurves></TodaysMarket>"), encoding="utf-8")
    request = read_request(ore)
    snapshot = load_market_snapshot(request)
    quote_id = next(qid for qid, _ in snapshot.curve_quotes["GBP1D"] if qid.endswith("/1Y"))
    key = RiskFactorKey("INDEX_CURVE", "GBP-SONIA", {"tenor": "1Y"})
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
    shifts = resolve_sensitivity(definitions, registry, "raw-v1")
    selected = ("FX_GBP_USD_1Y",)
    result = reprice_raw_request(ore, shifts=shifts, registry=registry, layout_version="raw-v1",
                                 compute_gamma=False, trade_ids=selected)
    base = snapshot.quote_values[quote_id]
    factor = result.result.factors[0]
    assert factor.shift.currency == "GBP"
    assert factor.delta_pnl == pytest.approx(
        _independent_price(ore, quote_id, base + factor.actual_shift, selected)
        - _independent_price(ore, quote_id, base, selected), abs=1e-8)


def test_market_rate_source_rejects_index_curve_currency_mismatch(tmp_path):
    ore, _snapshot, quote_id, key, definitions = _market_rate_case(tmp_path)
    registry = RiskFactorRegistry((RiskFactorDefinition(
        key, "market_rate", "decimal", "CAD", "interest_rate", QuoteKey(quote_id)),),
        (ORELayout("raw-v1", (ORELayoutEntry(OREFactorLabel("IndexCurve", "GBP-SONIA", 0), key),)),))
    shifts = resolve_sensitivity(definitions, registry, "raw-v1")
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
    shifts = resolve_sensitivity(parse_sensitivity_xml(xml), registry, "raw-v1")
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
    up_npv = _independent_price(ore, quote_id, up_source, selected)
    down_npv = _independent_price(ore, quote_id, down_source, selected)
    assert result.result.scenarios[1].npv == pytest.approx(up_npv, abs=1e-10)
    assert result.result.scenarios[2].npv == pytest.approx(down_npv, abs=1e-10)
    assert factor.delta_pnl == pytest.approx((up_npv - down_npv) / 2, abs=1e-10)
    assert factor.gamma_pnl == pytest.approx(up_npv - 2 * result.result.base_npv + down_npv, abs=1e-10)


def test_inverse_fx_source_mapping_must_exist_in_selected_market(tmp_path):
    ore = _synthetic_fx_case(tmp_path)
    market_config = ore.parent / "todaysmarket.xml"
    contents = market_config.read_text(encoding="utf-8")
    selected_mapping = '<FxSpot pair="EURUSD">FX/EUR/USD</FxSpot>'
    assert contents.count(selected_mapping) == 1
    market_config.write_text(contents.replace(selected_mapping, "", 1), encoding="utf-8")
    registry, shifts = _fx_sensitivity(("USD", "EUR"), "FX/RATE/EUR/USD", "Relative", 0.01)

    with pytest.raises(UnsupportedSensitivityError, match="no direct or inverse source mapping"):
        reprice_raw_request(ore, shifts=shifts, registry=registry, layout_version="raw-v1",
                            compute_gamma=False)


def test_selected_direct_fx_mapping_takes_ore_precedence_over_inverse_source(tmp_path):
    ore = _synthetic_fx_case(tmp_path)
    market_config = ore.parent / "todaysmarket.xml"
    contents = market_config.read_text(encoding="utf-8")
    contents = contents.replace(
        "</FxSpots>", '<FxSpot pair="USDEUR">FX/USD/EUR</FxSpot></FxSpots>', 1)
    market_config.write_text(contents, encoding="utf-8")
    market_data = ore.parent / "market_20160205_flat.txt"
    market_data.write_text(market_data.read_text(encoding="utf-8")
                           + "\n20160205 FX/RATE/USD/EUR 0.9259259259259259\n",
                           encoding="utf-8")
    registry, shifts = _fx_sensitivity(("USD", "EUR"), "FX/RATE/EUR/USD", "Relative", 0.01)

    with pytest.raises(UnsupportedSensitivityError, match="selected direct or inverse ORE spot source"):
        reprice_raw_request(ore, shifts=shifts, registry=registry, layout_version="raw-v1",
                            compute_gamma=False)
