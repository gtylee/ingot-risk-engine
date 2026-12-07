from dataclasses import replace
import csv
from pathlib import Path
import shutil

import pytest

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.market.build import build_market_from_snapshot
from ingot.market import compile_cashflow_specs, evaluate_cashflows
from ingot.market import NAMED_INDEX_FORWARD
from ingot.market_graph import MarketBuildCache
from ingot.ore_definitions import parse_sensitivity_xml
from ingot.pricing import price
from ingot.risk_factors import (BuiltNodeKey, OREFactorLabel, ORELayout, ORELayoutEntry,
                                QuoteKey, RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry)
from ingot.sensitivity.coupon_mode import coupon_mode
from ingot.sensitivity.types import UnsupportedSensitivityError
from ingot.adapters.risk_inputs.ore_market import reprice_raw_request
from ingot.adapters.risk_inputs.ore_sensitivity import resolve_sensitivity
from ingot.reports.ore_sensitivity import render_ore_sensitivity_report


ROOT = Path(__file__).resolve().parents[2] / "fixtures"
SWAP = ROOT / "minimal_eur_swap/Input/ore.xml"
FX = ROOT / "fx_gbp_usd/Input/ore.xml"


def registry_for(ore_xml):
    request = read_request(ore_xml)
    snapshot = load_market_snapshot(request)
    if ore_xml == SWAP:
        discount = RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": "1Y"})
        index = RiskFactorKey("INDEX_CURVE", "EUR-EURIBOR-6M", {"tenor": "1Y"})
        discount_qid = snapshot.curve_quotes[snapshot.currency_discount_curves["EUR"]][0][0]
        index_qid = snapshot.curve_quotes[snapshot.index_forward_curves["EUR-EURIBOR-6M"]][0][0]
        registry = RiskFactorRegistry((
            RiskFactorDefinition(discount, "zero_rate", "decimal", "EUR", "interest_rate", QuoteKey(discount_qid)),
            RiskFactorDefinition(index, "zero_rate", "decimal", "EUR", "interest_rate", QuoteKey(index_qid))),
            (ORELayout("raw-v1", (
                ORELayoutEntry(OREFactorLabel("DiscountCurve", "EUR", 0), discount),
                ORELayoutEntry(OREFactorLabel("IndexCurve", "EUR-EURIBOR-6M", 0), index))),))
        xml = '''<SensitivityAnalysis><DiscountCurves><DiscountCurve ccy="EUR">
        <ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize><ShiftScheme>Central</ShiftScheme>
        <ShiftTenors>1Y</ShiftTenors></DiscountCurve></DiscountCurves><IndexCurves>
        <IndexCurve index="EUR-EURIBOR-6M"><ShiftType>Absolute</ShiftType>
        <ShiftSize>0.0001</ShiftSize><ShiftScheme>Central</ShiftScheme>
        <ShiftTenors>1Y</ShiftTenors></IndexCurve></IndexCurves>
        <ComputeGamma>false</ComputeGamma></SensitivityAnalysis>'''
        return registry, resolve_sensitivity(parse_sensitivity_xml(xml), registry, "raw-v1").shifts
    spot = RiskFactorKey("FX_SPOT", "EUR/GBP")
    registry = RiskFactorRegistry((RiskFactorDefinition(spot, "spot", "quote_per_base", "EUR", "fx",
                                                      QuoteKey("FX/RATE/EUR/GBP")),),
                                  (ORELayout("raw-v1", (ORELayoutEntry(OREFactorLabel("FXSpot", "EURGBP", 0), spot),)),))
    xml = '''<SensitivityAnalysis><FxSpots><FxSpot ccypair="EURGBP">
    <ShiftType>Relative</ShiftType><ShiftSize>0.01</ShiftSize>
    <ShiftScheme>Central</ShiftScheme></FxSpot></FxSpots>
    <ComputeGamma>false</ComputeGamma></SensitivityAnalysis>'''
    return registry, resolve_sensitivity(parse_sensitivity_xml(xml), registry, "raw-v1").shifts


def independent_price(ore_xml, qid=None, bumped=None, trade_ids=(), quote_updates=None):
    request = read_request(ore_xml)
    snapshot = load_market_snapshot(request)
    values = dict(snapshot.quote_values)
    if qid is not None:
        values[qid] = bumped
    values.update(quote_updates or {})
    curve_quotes = {name: tuple((quote_id, values[quote_id]) for quote_id, _ in entries)
                    for name, entries in snapshot.curve_quotes.items()}
    fx = {pair: values[f"FX/RATE/{pair[0]}/{pair[1]}"] for pair in snapshot.fx_spots}
    changed = replace(snapshot, quote_values=values, curve_quotes=curve_quotes, fx_spots=fx)
    market = build_market_from_snapshot(request, changed)
    flows = evaluate_cashflows(request, compile_cashflow_specs(request), market)
    priced = price(request.context, request.portfolio, flows, market)
    return sum(priced.npvs[trade_id] for trade_id in trade_ids)


def test_unchanged_raw_swap_source_quote_up_down_and_cache():
    registry, shifts = registry_for(SWAP)
    request = read_request(SWAP)
    original = load_market_snapshot(request)
    discount_curve = original.currency_discount_curves["EUR"]
    projection_curve = original.index_forward_curves["EUR-EURIBOR-6M"]
    assert discount_curve != projection_curve
    assert shifts[0].source_key.value in dict(original.curve_quotes[discount_curve])
    assert shifts[1].source_key.value in dict(original.curve_quotes[projection_curve])
    cache = MarketBuildCache()
    args = dict(shifts=shifts, registry=registry, layout_version="raw-v1", compute_gamma=False,
                trade_ids=(request.portfolio[0].trade_id,))
    cold = reprice_raw_request(SWAP, cache=cache, **args)
    warm = reprice_raw_request(SWAP, cache=cache, **args)
    clean = reprice_raw_request(SWAP, **args)
    assert cold.currency == "EUR" and cold.asof == request.context.asof
    assert [(s.npv, s.fingerprint) for s in cold.result.scenarios] == [
        (s.npv, s.fingerprint) for s in warm.result.scenarios] == [
        (s.npv, s.fingerprint) for s in clean.result.scenarios]
    assert all(s.reused == 1 for s in warm.result.scenarios)
    assert [s.direction for s in cold.result.scenarios] == ["base", "up", "down", "up", "down"]
    for factor in cold.result.factors:
        qid = factor.shift.source_key.value
        base_value = original.quote_values[qid]
        up = independent_price(SWAP, qid, base_value + factor.actual_shift, cold.trade_ids)
        down = independent_price(SWAP, qid, base_value - factor.actual_shift, cold.trade_ids)
        assert factor.delta_pnl == pytest.approx((up - down) / 2, abs=1e-8)
        assert factor.shift.unit == "decimal" and factor.gamma_pnl is None
    assert original.quote_values == load_market_snapshot(request).quote_values


def test_configured_cross_gamma_rebuilds_joint_quotes_and_renders_target_shifts():
    registry, _ = registry_for(SWAP)
    definitions = parse_sensitivity_xml('''<SensitivityAnalysis>
      <DiscountCurves><DiscountCurve ccy="EUR">
        <ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize>
        <ShiftScheme>Forward</ShiftScheme><ShiftTenors>1Y</ShiftTenors>
      </DiscountCurve></DiscountCurves>
      <IndexCurves><IndexCurve index="EUR-EURIBOR-6M">
        <ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize>
        <ShiftScheme>Forward</ShiftScheme><ShiftTenors>1Y</ShiftTenors>
      </IndexCurve></IndexCurves>
      <CrossGammaFilter><Pair>DiscountCurve/EUR,IndexCurve/EUR</Pair></CrossGammaFilter>
      <ComputeGamma>true</ComputeGamma>
    </SensitivityAnalysis>''')
    resolved = resolve_sensitivity(definitions, registry, "raw-v1")
    assert resolved.compute_gamma
    assert len(resolved.shifts) == 2
    assert resolved.cross_pairs == ((resolved.shifts[0].key, resolved.shifts[1].key),)
    selected = (read_request(SWAP).portfolio[0].trade_id,)
    priced = reprice_raw_request(
        SWAP, shifts=resolved.shifts, registry=registry, layout_version="raw-v1",
        compute_gamma=resolved.compute_gamma, trade_ids=selected,
        cross_pairs=resolved.cross_pairs)

    first, second = resolved.shifts
    q1, q2 = first.source_key.value, second.source_key.value
    snapshot = load_market_snapshot(read_request(SWAP))
    h1, h2 = (priced.result.factors[0].actual_shift,
              priced.result.factors[1].actual_shift)
    base = independent_price(SWAP, trade_ids=selected)
    up1 = independent_price(SWAP, q1, snapshot.quote_values[q1] + h1, selected)
    up2 = independent_price(SWAP, q2, snapshot.quote_values[q2] + h2, selected)
    joint = independent_price(SWAP, trade_ids=selected,
                              quote_updates={q1: snapshot.quote_values[q1] + h1,
                                             q2: snapshot.quote_values[q2] + h2})
    cross, = priced.result.crosses
    assert cross.cross_gamma_pnl == pytest.approx(joint - up1 - up2 + base, abs=1e-10)

    rows = list(csv.reader(render_ore_sensitivity_report(priced.result, "EUR").splitlines()))
    assert len(rows) == 4
    cross_row = rows[-1]
    assert cross_row[2] == "DiscountCurve/EUR/0/1Y"
    assert cross_row[4] == "IndexCurve/EUR-EURIBOR-6M/0/1Y"
    assert float(cross_row[3]) == pytest.approx(first.size)
    assert float(cross_row[5]) == pytest.approx(second.size)
    assert cross_row[8] == "#N/A"
    assert float(cross_row[9]) == pytest.approx(cross.cross_gamma_pnl)


def test_unchanged_raw_fx_source_quote_report_units_and_reprice():
    registry, shifts = registry_for(FX)
    request = read_request(FX)
    selected = (request.portfolio[0].trade_id,)
    result = reprice_raw_request(FX, shifts=shifts, registry=registry, layout_version="raw-v1",
                                 compute_gamma=False, trade_ids=selected)
    factor = result.result.factors[0]
    qid = factor.shift.source_key.value
    base = load_market_snapshot(request).quote_values[qid]
    assert result.currency == "EUR" and result.trade_ids == selected
    assert factor.shift.unit == "quote_per_base"
    assert factor.actual_shift == pytest.approx(0.0075)
    assert factor.delta_pnl == pytest.approx((
        independent_price(FX, qid, base + factor.actual_shift, selected)
        - independent_price(FX, qid, base - factor.actual_shift, selected)) / 2, abs=1e-10)


def test_raw_fx_reprice_renders_ore_aggregate_record():
    registry, shifts = registry_for(FX)
    request = read_request(FX)
    selected = (request.portfolio[0].trade_id,)
    priced = reprice_raw_request(FX, shifts=shifts, registry=registry,
                                 layout_version="raw-v1", compute_gamma=True,
                                 trade_ids=selected)
    factor = priced.result.factors[0]
    quote_id = factor.shift.source_key.value
    base_quote = load_market_snapshot(request).quote_values[quote_id]
    up = independent_price(FX, quote_id, base_quote + factor.actual_shift, selected)
    down = independent_price(FX, quote_id, base_quote - factor.actual_shift, selected)

    rows = list(csv.reader(render_ore_sensitivity_report(
        priced.result, priced.currency).splitlines()))
    assert rows[0] == ["#TradeId", "IsPar", "Factor_1", "ShiftSize_1", "Factor_2",
                       "ShiftSize_2", "Currency", "Base NPV", "Delta", "Gamma"]
    row, = rows[1:]
    assert row[:3] == ["", "false", "FXSpot/EURGBP/0/spot"]
    assert row[6] == "EUR"
    assert float(row[3]) == pytest.approx(factor.actual_shift)
    assert float(row[7]) == pytest.approx(priced.result.base_npv)
    assert float(row[8]) == pytest.approx((up - down) / 2, abs=1e-10)
    assert float(row[9]) == pytest.approx(up - 2 * priced.result.base_npv + down, abs=1e-10)


def _discount_sensitivity(ore_xml, currency, quote_id):
    key = RiskFactorKey("DISCOUNT_CURVE", currency, {"pillar": "1Y"})
    registry = RiskFactorRegistry((RiskFactorDefinition(
        key, "zero_rate", "decimal", currency, "interest_rate", QuoteKey(quote_id)),),
        (ORELayout("raw-v1", (ORELayoutEntry(OREFactorLabel("DiscountCurve", currency, 0), key),)),))
    xml = f'''<SensitivityAnalysis><DiscountCurves><DiscountCurve ccy="{currency}">
    <ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize><ShiftScheme>Central</ShiftScheme>
    <ShiftTenors>1Y</ShiftTenors></DiscountCurve></DiscountCurves>
    <ComputeGamma>false</ComputeGamma></SensitivityAnalysis>'''
    return registry, resolve_sensitivity(parse_sensitivity_xml(xml), registry, "raw-v1").shifts


def test_alternate_currency_discount_quote_uses_selected_ore_role():
    request = read_request(FX)
    snapshot = load_market_snapshot(request)
    usd_curve = snapshot.currency_discount_curves["USD"]
    quote_id = snapshot.curve_quotes[usd_curve][0][0]
    registry, shifts = _discount_sensitivity(FX, "USD", quote_id)
    assert shifts[0].source_role == "DiscountingCurves"
    assert shifts[0].currency == "USD"
    selected = (request.portfolio[0].trade_id,)
    result = reprice_raw_request(FX, shifts=shifts, registry=registry, layout_version="raw-v1",
                                 compute_gamma=False, trade_ids=selected)
    factor = result.result.factors[0]
    base = snapshot.quote_values[quote_id]
    assert factor.actual_shift == pytest.approx(0.0001)
    assert factor.delta_pnl == pytest.approx((
        independent_price(FX, quote_id, base + factor.actual_shift, selected)
        - independent_price(FX, quote_id, base - factor.actual_shift, selected)) / 2, abs=1e-10)


def test_missing_currency_role_and_forged_role_fail_closed():
    request = read_request(FX)
    snapshot = load_market_snapshot(request)
    eur_quote = snapshot.curve_quotes[snapshot.currency_discount_curves["EUR"]][0][0]
    registry, unconfigured = _discount_sensitivity(FX, "JPY", eur_quote)
    with pytest.raises(UnsupportedSensitivityError, match="configured ORE market role"):
        reprice_raw_request(FX, shifts=unconfigured, registry=registry, layout_version="raw-v1",
                            compute_gamma=False)

    registry, usd = _discount_sensitivity(
        FX, "USD", snapshot.curve_quotes[snapshot.currency_discount_curves["USD"]][0][0])
    with pytest.raises(UnsupportedSensitivityError, match="source role"):
        reprice_raw_request(FX, shifts=(replace(usd[0], source_role="IndexForwardingCurves"),),
                            registry=registry, layout_version="raw-v1", compute_gamma=False)


def test_raw_source_mismatch_and_built_node_rejected_before_pricing():
    registry, shifts = registry_for(SWAP)
    with pytest.raises(UnsupportedSensitivityError, match="built-node"):
        reprice_raw_request(SWAP, shifts=(replace(shifts[0], source_key=BuiltNodeKey("curve")),),
                            registry=registry, layout_version="raw-v1", compute_gamma=False)
    with pytest.raises(UnsupportedSensitivityError, match="differs from registered"):
        reprice_raw_request(SWAP, shifts=(replace(shifts[0], source_key=QuoteKey("ZERO/MISSING")),),
                            registry=registry, layout_version="raw-v1", compute_gamma=False)


@pytest.mark.parametrize("forged", (
    OREFactorLabel("DiscountCurve", "USD", 99),
    OREFactorLabel("DiscountCurve", "EUR", 99),
    OREFactorLabel("IndexCurve", "EUR", 0),
    OREFactorLabel("FXSpot", "EURGBP", 0),
))
def test_forged_ore_label_rejected_before_market_build(forged):
    registry, shifts = registry_for(SWAP)
    cache = MarketBuildCache()
    with pytest.raises(UnsupportedSensitivityError, match="ORE factor"):
        reprice_raw_request(SWAP, shifts=(replace(shifts[0], label=forged),),
                            registry=registry, layout_version="raw-v1",
                            compute_gamma=False, cache=cache)
    assert cache.misses == 0


def test_layout_version_is_mandatory_and_bucket_semantics_checked():
    registry, shifts = registry_for(SWAP)
    with pytest.raises(TypeError, match="layout_version"):
        reprice_raw_request(SWAP, shifts=shifts, registry=registry, compute_gamma=False)
    with pytest.raises(UnsupportedSensitivityError, match="requested ORE layout"):
        reprice_raw_request(SWAP, shifts=shifts, registry=registry,
                            layout_version="wrong", compute_gamma=False)
    mismatched = replace(shifts[0], key=RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": "2Y"}))
    with pytest.raises(UnsupportedSensitivityError, match="requested ORE layout"):
        reprice_raw_request(SWAP, shifts=(mismatched,), registry=registry,
                            layout_version="raw-v1", compute_gamma=False)


def test_raw_false_coupon_policy_reprices_base_and_bumps_from_named_index(tmp_path):
    import QuantLib as ql
    case = tmp_path / "case"
    shutil.copytree(SWAP.parent, case / "Input")
    ore = case / "Input/ore.xml"
    ore.write_text(ore.read_text().replace("</Setup>",
                         '<Parameter name="useAtParCouponsTrades">false</Parameter></Setup>'))
    registry, shifts = registry_for(SWAP)
    request = read_request(ore)
    snapshot = load_market_snapshot(request)
    original_mode = ql.IborCoupon.usingAtParCoupons()
    try:
        results = []
        for hostile in (True, False):
            (ql.IborCoupon.createAtParCoupons() if hostile else ql.IborCoupon.createIndexedCoupons())
            results.append(reprice_raw_request(ore, shifts=shifts, registry=registry,
                         layout_version="raw-v1", compute_gamma=False))
            assert ql.IborCoupon.usingAtParCoupons() == hostile
        assert results[0].result == results[1].result
        market = build_market_from_snapshot(request, snapshot)
        flows = evaluate_cashflows(request, compile_cashflow_specs(request), market,
                                   projection_mode=NAMED_INDEX_FORWARD)
        independently = price(request.context, request.portfolio, flows, market)
        trade_id = request.portfolio[0].trade_id
        assert results[0].result.base_npv == pytest.approx(independently.npvs[trade_id], abs=1e-10)
        default = reprice_raw_request(SWAP, shifts=shifts, registry=registry,
                                      layout_version="raw-v1", compute_gamma=False)
        assert abs(default.result.base_npv - results[0].result.base_npv) > 1
    finally:
        (ql.IborCoupon.createAtParCoupons() if original_mode else ql.IborCoupon.createIndexedCoupons())


def test_unresolved_coupon_policy_rejected(tmp_path):
    case = tmp_path / "case"
    shutil.copytree(SWAP.parent, case / "Input")
    ore = case / "Input/ore.xml"
    ore.write_text(ore.read_text().replace("</Setup>",
                         '<Parameter name="useAtParCouponsTrades">maybe</Parameter></Setup>'))
    registry, shifts = registry_for(SWAP)
    with pytest.raises(ValueError, match="unsupported useAtParCouponsTrades setting"):
        reprice_raw_request(ore, shifts=shifts, registry=registry,
                            layout_version="raw-v1", compute_gamma=False)


def test_coupon_policies_change_valuation_identity_and_curve_cache(tmp_path):
    case = tmp_path / "case"
    shutil.copytree(SWAP.parent, case / "Input")
    ore = case / "Input/ore.xml"
    original = ore.read_text()
    registry, shifts = registry_for(SWAP)
    cache = MarketBuildCache()
    args = dict(shifts=shifts, registry=registry, layout_version="raw-v1",
                compute_gamma=False, cache=cache)
    default = reprice_raw_request(ore, **args)
    repeated = reprice_raw_request(ore, **args)
    assert [s.fingerprint for s in repeated.result.scenarios] == [
        s.fingerprint for s in default.result.scenarios]
    assert all(s.reused == 1 for s in repeated.result.scenarios)
    ore.write_text(original.replace("</Setup>",
                   '<Parameter name="useAtParCouponsTrades">false</Parameter></Setup>'))
    indexed = reprice_raw_request(ore, **args)
    assert all(s.reused == 1 for s in indexed.result.scenarios)
    assert indexed.result.base_npv != default.result.base_npv
    assert indexed.result.scenarios[0].fingerprint != default.result.scenarios[0].fingerprint
    ore.write_text(original.replace("</Setup>",
                   '<Parameter name="useAtParCouponsCurves">false</Parameter></Setup>'))
    alternate_curve = reprice_raw_request(ore, **args)
    assert all(s.rebuilt == 1 for s in alternate_curve.result.scenarios)
    assert alternate_curve.result.scenarios[0].fingerprint != default.result.scenarios[0].fingerprint


def test_coupon_mode_restores_after_failure():
    import QuantLib as ql
    original = ql.IborCoupon.usingAtParCoupons()
    try:
        with pytest.raises(RuntimeError, match="injected"):
            with coupon_mode(not original):
                assert ql.IborCoupon.usingAtParCoupons() != original
                raise RuntimeError("injected")
        assert ql.IborCoupon.usingAtParCoupons() == original
    finally:
        (ql.IborCoupon.createAtParCoupons() if original else ql.IborCoupon.createIndexedCoupons())
