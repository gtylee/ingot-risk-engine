from dataclasses import replace
from datetime import date

import pytest

from ingot.domain import EvaluatedFXForward, FXForward, Swap, SwapLeg
from ingot.market_builders import IborQuote
from ingot.market_graph import MarketBuildCache
from ingot.ore_definitions import parse_sensitivity_xml
from ingot.risk_factors import (BuiltNodeKey, OREFactorLabel, ORELayout, ORELayoutEntry,
                                QuoteKey, RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry)
from ingot.sensitivity.orchestration import eur_fx_forward_pricer
from ingot.sensitivity.raw import euribor_dual_curve_swap_pricer, reprice_raw_dual_curve
from ingot.sensitivity.resolver import UnsupportedSensitivityError, resolve_sensitivity


ASOF = date(2016, 2, 5)
INDEX = "EUR-EURIBOR-6M"
DISCOUNT = RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": "1Y"})
LONG = RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": "4Y"})
FX = RiskFactorKey("FX_SPOT", "USD/EUR")


def fixture():
    quotes = tuple(IborQuote(qid, kind, tenor, rate, RiskFactorKey("INDEX_CURVE", INDEX,
                        {"instrument": kind, "tenor": tenor, "source": qid}))
                   for qid, kind, tenor, rate in (("D", "deposit", "6M", 0.02),
                                                  ("F", "fra", "6x12", 0.022),
                                                  ("S", "swap", "2Y", 0.024)))
    definitions = [RiskFactorDefinition(DISCOUNT, "zero_rate", "decimal", "EUR", "interest_rate", QuoteKey("ZERO/1Y")),
                   RiskFactorDefinition(LONG, "zero_rate", "decimal", "EUR", "interest_rate", QuoteKey("ZERO/4Y")),
                   RiskFactorDefinition(FX, "spot", "quote_per_base", "EUR", "fx", QuoteKey("FX/USD/EUR"))]
    definitions.extend(RiskFactorDefinition(q.factor, "market_rate", "decimal", "EUR",
                                            "interest_rate", QuoteKey(q.quote_id)) for q in quotes)
    labels = [ORELayoutEntry(OREFactorLabel("DiscountCurve", "EUR", 0), DISCOUNT),
              ORELayoutEntry(OREFactorLabel("DiscountCurve", "EUR", 1), LONG),
              ORELayoutEntry(OREFactorLabel("FXSpot", "USDEUR", 0), FX)]
    labels.extend(ORELayoutEntry(OREFactorLabel("IndexCurve", INDEX, i), q.factor)
                  for i, q in enumerate(quotes))
    registry = RiskFactorRegistry(definitions, (ORELayout("v1", labels),))
    base = {DISCOUNT: 0.015, LONG: 0.016, FX: 0.9,
            **{q.factor: q.rate for q in quotes}}
    return registry, quotes, base


def shifts(registry):
    xml = '''<SensitivityAnalysis><DiscountCurves><DiscountCurve ccy="EUR">
    <ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize><ShiftScheme>Forward</ShiftScheme>
    <ShiftTenors>1Y</ShiftTenors></DiscountCurve></DiscountCurves><IndexCurves>
    <IndexCurve index="EUR-EURIBOR-6M"><ShiftType>Absolute</ShiftType>
    <ShiftSize>0.0001</ShiftSize><ShiftScheme>Forward</ShiftScheme>
    <ShiftTenors>6M</ShiftTenors></IndexCurve></IndexCurves><FxSpots>
    <FxSpot ccypair="USDEUR"><ShiftType>Relative</ShiftType>
    <ShiftSize>0.01</ShiftSize><ShiftScheme>Forward</ShiftScheme></FxSpot></FxSpots>
    <ComputeGamma>false</ComputeGamma></SensitivityAnalysis>'''
    return resolve_sensitivity(parse_sensitivity_xml(xml), registry, "v1")


def swap():
    fixed = SwapLeg(True, "EUR", 1_000_000, "fixed", date(2016, 2, 15), date(2018, 2, 8),
                    "1Y", "TARGET", "ModifiedFollowing", "ModifiedFollowing", "30/360", fixed_rate=0.024)
    floating = SwapLeg(False, "EUR", 1_000_000, "float", fixed.start, fixed.end,
                       "6M", "TARGET", "ModifiedFollowing", "ModifiedFollowing", "A360",
                       index=INDEX)
    return Swap("S", "CP", "NET", (fixed, floating))


def test_named_index_quote_rebuild_swap_convergence_and_cache_equality():
    registry, quotes, base = fixture()
    selected = shifts(registry)[:2]
    assert [(s.label.ore_type, s.label.index, s.unit) for s in selected] == [
        ("DiscountCurve", 0, "decimal"), ("IndexCurve", 0, "decimal")]
    callback = euribor_dual_curve_swap_pricer(swap())
    cache = MarketBuildCache()
    params = dict(asof=ASOF, base_quotes=base, ibor_quotes=quotes, registry=registry,
                  price=callback, compute_gamma=False)
    warm = reprice_raw_dual_curve(shifts=selected, cache=cache, **params)
    clean = reprice_raw_dual_curve(shifts=selected, **params)
    assert [(s.npv, s.fingerprint) for s in warm.scenarios] == [
        (s.npv, s.fingerprint) for s in clean.scenarios]
    assert [s.rebuilt for s in warm.scenarios] == [2, 2, 1]
    assert [s.reused for s in warm.scenarios] == [0, 0, 1]
    assert base == fixture()[2]
    smaller = reprice_raw_dual_curve(shifts=tuple(replace(s, size=s.size / 2) for s in selected),
                                     cache=cache, **params)
    for full, half in zip(warm.factors, smaller.factors):
        assert abs(full.delta_pnl / full.actual_shift - half.delta_pnl / half.actual_shift) < 1
    assert any(abs(f.delta_pnl) > 0 for f in warm.factors)
    import QuantLib as ql
    index = ql.Euribor6M()
    index.addFixing(ql.Date(5, 2, 2016), 0.9, True)
    try:
        with pytest.raises(UnsupportedSensitivityError, match="ambient EURIBOR fixing history"):
            reprice_raw_dual_curve(shifts=selected, **params)
    finally:
        index.clearFixings()


def test_resolved_fx_forward_uses_raw_spot_and_unrelated_projection_reuse():
    registry, quotes, base = fixture()
    selected = shifts(registry)[2:]
    trade = FXForward("F", "CP", "NET", date(2017, 2, 6), "USD", 100, "EUR", 92)
    evaluated = EvaluatedFXForward("F", 0.98, 0.98, 0.9, 1.0,
                                  "EUR", "EUR", 92, date(2017, 2, 6))
    fx_price = eur_fx_forward_pricer(trade, evaluated, FX, ASOF)
    callback = lambda discount, _projection, spots: fx_price(discount, spots)
    result = reprice_raw_dual_curve(asof=ASOF, shifts=selected, base_quotes=base,
        ibor_quotes=quotes, registry=registry, price=callback, compute_gamma=False)
    assert result.factors[0].delta_pnl == pytest.approx(0.882, abs=1e-10)
    assert [s.rebuilt for s in result.scenarios] == [2, 0]
    assert result.valuation_mode == "pricing_only_no_model"


def test_built_node_and_ambiguous_or_unregistered_quote_fail_closed():
    registry, quotes, base = fixture()
    selected = shifts(registry)
    with pytest.raises(UnsupportedSensitivityError, match="exact raw quote"):
        reprice_raw_dual_curve(asof=ASOF, shifts=(replace(selected[1], source_key=BuiltNodeKey("projection")),),
            base_quotes=base, ibor_quotes=quotes, registry=registry,
            price=lambda *_: 0.0, compute_gamma=False)
    duplicate = IborQuote("D2", "fra", "6M", 0.021,
                          RiskFactorKey("INDEX_CURVE", INDEX,
                                        {"instrument": "fra", "tenor": "6M", "source": "D2"}))
    extra = RiskFactorDefinition(duplicate.factor, "market_rate", "decimal", "EUR",
                                 "interest_rate", QuoteKey("D2"))
    ambiguous = RiskFactorRegistry((*registry.definitions.values(), extra),
                                   (ORELayout("v1", (*registry._select_layout("v1").entries,
                                                       ORELayoutEntry(OREFactorLabel("IndexCurve", INDEX, 3), duplicate.factor))),))
    xml = '''<SensitivityAnalysis><IndexCurves><IndexCurve index="EUR-EURIBOR-6M">
    <ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize><ShiftTenors>6M</ShiftTenors>
    </IndexCurve></IndexCurves></SensitivityAnalysis>'''
    with pytest.raises(UnsupportedSensitivityError, match="unresolved"):
        resolve_sensitivity(parse_sensitivity_xml(xml), ambiguous, "v1")


def test_optional_deposit_omission_cannot_create_false_zero_sensitivity():
    registry, quotes, base = fixture()
    selected = shifts(registry)[1:2]
    missing = (replace(quotes[0], rate=None, optional=True), *quotes[1:])
    calls = []
    def price(*args):
        calls.append(True)
        return 0.0
    params = dict(asof=ASOF, shifts=selected, ibor_quotes=missing,
                  registry=registry, price=price, compute_gamma=False)
    with pytest.raises(UnsupportedSensitivityError, match="omitted optional IBOR helper"):
        reprice_raw_dual_curve(base_quotes=base, **params)
    with pytest.raises(UnsupportedSensitivityError, match="omitted optional IBOR helper"):
        reprice_raw_dual_curve(base_quotes=base, **dict(params, compute_gamma=True))
    without_deposit = dict(base)
    del without_deposit[quotes[0].factor]
    with pytest.raises(UnsupportedSensitivityError, match="exact raw quote"):
        reprice_raw_dual_curve(base_quotes=without_deposit, **params)
    assert calls == []

    zero = (replace(quotes[0], rate=0.0, optional=True), *quotes[1:])
    zero_base = dict(base)
    zero_base[quotes[0].factor] = 0.0
    valid = dict(params, ibor_quotes=zero, base_quotes=zero_base,
                 price=euribor_dual_curve_swap_pricer(swap()))
    cache = MarketBuildCache()
    cached = reprice_raw_dual_curve(cache=cache, **valid)
    warm = reprice_raw_dual_curve(cache=cache, **valid)
    clean = reprice_raw_dual_curve(**valid)
    assert cached.factors[0].actual_shift == pytest.approx(0.0001)
    assert cached.factors[0].delta_pnl != 0.0
    assert [(s.npv, s.fingerprint) for s in cached.scenarios] == [
        (s.npv, s.fingerprint) for s in clean.scenarios]
    assert [(s.npv, s.fingerprint) for s in warm.scenarios] == [
        (s.npv, s.fingerprint) for s in clean.scenarios]
    assert all(s.reused == 2 for s in warm.scenarios)
