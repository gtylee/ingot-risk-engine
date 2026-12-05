from datetime import date
from math import exp

import pytest

from ingot.market_graph import MarketBuildCache
from ingot.market_graph.eur_curve import runtime_eur_discount_curve
from ingot.ore_definitions import parse_sensitivity_xml
from ingot.risk_factors import (BuiltNodeKey, OREFactorLabel, ORELayout, ORELayoutEntry,
                                QuoteKey, RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry)
from ingot.sensitivity.resolver import UnsupportedSensitivityError, resolve_sensitivity
from ingot.sensitivity.orchestration import reprice_sensitivities
from ingot.sensitivity.orchestration import eur_fx_forward_pricer, euribor_swap_pricer
from ingot.domain import EvaluatedFXForward, FXForward, Swap, SwapLeg


ASOF = date(2025, 2, 26)
RATE = RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": "1Y"})
FX = RiskFactorKey("FX_SPOT", "USD/EUR")
XML = '''<SensitivityAnalysis><DiscountCurves><DiscountCurve ccy="EUR">
<ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize><ShiftScheme>Forward</ShiftScheme>
<ShiftTenors>1Y</ShiftTenors></DiscountCurve></DiscountCurves><FxSpots>
<FxSpot ccypair="USDEUR"><ShiftType>Relative</ShiftType><ShiftSize>0.01</ShiftSize>
<ShiftScheme>Forward</ShiftScheme></FxSpot></FxSpots><ComputeGamma>false</ComputeGamma></SensitivityAnalysis>'''


def registry(source=QuoteKey("ZERO/EUR/1Y")):
    return RiskFactorRegistry((RiskFactorDefinition(RATE, "zero_rate", "decimal", "EUR", "interest_rate", source),
                               RiskFactorDefinition(FX, "spot", "quote_per_base", "EUR", "fx", QuoteKey("FX/USD/EUR"))),
                              (ORELayout("v1", (ORELayoutEntry(OREFactorLabel("DiscountCurve", "EUR", 0), RATE),
                                                 ORELayoutEntry(OREFactorLabel("FXSpot", "USDEUR", 0), FX))),))


def test_resolve_labels_rebuilds_and_analytic_bond_fx_pnl():
    definitions = parse_sensitivity_xml(XML)
    shifts = resolve_sensitivity(definitions, registry(), "v1")
    assert [(s.label.ore_type, s.label.name, s.label.index) for s in shifts] == [
        ("DiscountCurve", "EUR", 0), ("FXSpot", "USDEUR", 0)]
    base = {RATE: 0.02, FX: 0.9}
    original = dict(base)
    def price(curve, fx):
        runtime = runtime_eur_discount_curve(curve)
        end = curve["knots"][-1][0]
        import QuantLib as ql
        maturity = ql.Date(end.day, end.month, end.year)
        return 100 * runtime.discount(maturity) + 10 * fx[FX]
    cache = MarketBuildCache()
    result = reprice_sensitivities(asof=ASOF, shifts=shifts, base_quotes=base,
        eur_convention="A365F", price=price, compute_gamma=definitions.compute_gamma, cache=cache)
    assert base == original
    assert len(result.scenarios) == 3
    assert all(s.direction != "down" for s in result.scenarios)
    import QuantLib as ql
    start = ql.Date(ASOF.day, ASOF.month, ASOF.year)
    end = ql.TARGET().advance(start, ql.Period(1, ql.Years))
    t = ql.Actual365Fixed().yearFraction(start, end)
    assert result.factors[0].delta_pnl == pytest.approx(100 * (exp(-0.0201 * t) - exp(-0.02 * t)), abs=1e-11)
    assert result.factors[1].delta_pnl == pytest.approx(0.09, abs=1e-12)
    assert all(f.gamma_pnl is None for f in result.factors)
    assert [s.rebuilt for s in result.scenarios] == [1, 1, 0]
    fresh = reprice_sensitivities(asof=ASOF, shifts=shifts, base_quotes=base,
        eur_convention="A365F", price=price, compute_gamma=False)
    assert [(s.npv, s.fingerprint) for s in result.scenarios] == [(s.npv, s.fingerprint) for s in fresh.scenarios]


def test_fail_closed_unresolved_par_and_built_node():
    definitions = parse_sensitivity_xml(XML)
    with pytest.raises(UnsupportedSensitivityError, match="unresolved"):
        resolve_sensitivity(definitions, RiskFactorRegistry(), "v1")
    with pytest.raises(UnsupportedSensitivityError, match="bound model snapshot"):
        resolve_sensitivity(definitions, registry(), "v1", model_policy="recalibrated")
    with pytest.raises(UnsupportedSensitivityError, match="bound model snapshot"):
        resolve_sensitivity(definitions, registry(), "v1", model_policy="frozen")
    with pytest.raises(UnsupportedSensitivityError, match="representation"):
        resolve_sensitivity(definitions, registry(BuiltNodeKey("curve:EUR")), "v1")
    par = XML.replace("</DiscountCurve>", "<ParConversion><Instruments>DEP</Instruments>"
                      "<SingleCurve>true</SingleCurve><Conventions><Convention id='D'>D</Convention>"
                      "</Conventions></ParConversion></DiscountCurve>")
    with pytest.raises(UnsupportedSensitivityError, match="par conversion"):
        resolve_sensitivity(parse_sensitivity_xml(par), registry(), "v1")


def test_alternate_currency_requires_explicit_currency_and_source_profile():
    xml = '''<SensitivityAnalysis><DiscountCurves><DiscountCurve ccy="USD">
    <ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize><ShiftScheme>Forward</ShiftScheme>
    <ShiftTenors>1Y</ShiftTenors></DiscountCurve></DiscountCurves></SensitivityAnalysis>'''
    key = RiskFactorKey("DISCOUNT_CURVE", "USD", {"pillar": "1Y"})
    layout = ORELayout("usd-v1", (ORELayoutEntry(OREFactorLabel("DiscountCurve", "USD", 0), key),))
    source_registry = RiskFactorRegistry((RiskFactorDefinition(
        key, "zero_rate", "decimal", "USD", "interest_rate", QuoteKey("ZERO/RATE/USD/USD1D/A360/1Y")),),
        (layout,))
    shifts = resolve_sensitivity(parse_sensitivity_xml(xml), source_registry, "usd-v1")
    assert len(shifts) == 1
    assert shifts[0].source_role == "DiscountingCurves"
    assert shifts[0].currency == "USD"

    wrong_currency = RiskFactorRegistry((RiskFactorDefinition(
        key, "zero_rate", "decimal", "EUR", "interest_rate", QuoteKey("ZERO/RATE/USD/USD1D/A360/1Y")),),
        (layout,))
    with pytest.raises(UnsupportedSensitivityError, match="currency"):
        resolve_sensitivity(parse_sensitivity_xml(xml), wrong_currency, "usd-v1")
    with pytest.raises(UnsupportedSensitivityError, match="unresolved"):
        resolve_sensitivity(parse_sensitivity_xml(xml), RiskFactorRegistry(), "usd-v1")


def test_gamma_central_uses_two_bumps_and_fx_orientation_is_exact():
    xml = XML.replace("<ShiftScheme>Forward</ShiftScheme>", "<ShiftScheme>Central</ShiftScheme>")
    definitions = parse_sensitivity_xml(xml.replace("<ComputeGamma>false</ComputeGamma>",
                                                    "<ComputeGamma>true</ComputeGamma>"))
    shifts = resolve_sensitivity(definitions, registry(), "v1")
    base = {RATE: 0.02, FX: 0.9}
    def price(curve, fx):
        return 100 * curve["knots"][-1][1] + 10 * fx[FX]
    result = reprice_sensitivities(asof=ASOF, shifts=shifts, base_quotes=base,
        eur_convention="A365F", price=price, compute_gamma=True)
    assert [s.direction for s in result.scenarios] == ["base", "up", "down", "up", "down"]
    assert result.factors[0].gamma_pnl is not None and result.factors[0].gamma_pnl > 0
    assert result.factors[1].gamma_pnl == pytest.approx(0, abs=1e-12)
    assert result.factors[1].actual_shift == pytest.approx(0.009)
    opposite = XML.replace("USDEUR", "EURUSD")
    with pytest.raises(UnsupportedSensitivityError, match="unresolved"):
        resolve_sensitivity(parse_sensitivity_xml(opposite), registry(), "v1")


@pytest.mark.parametrize("scheme,gamma", [("Forward", False), ("Backward", False),
                                          ("Central", False), ("Forward", True)])
def test_nonpositive_fx_scenarios_rejected_before_pricer(scheme, gamma):
    xml = XML.replace("<ShiftScheme>Forward</ShiftScheme>", f"<ShiftScheme>{scheme}</ShiftScheme>")
    xml = xml.replace("<ShiftSize>0.01</ShiftSize>", "<ShiftSize>1.01</ShiftSize>")
    xml = xml.replace("<ComputeGamma>false</ComputeGamma>",
                      f"<ComputeGamma>{str(gamma).lower()}</ComputeGamma>")
    shifts = resolve_sensitivity(parse_sensitivity_xml(xml), registry(), "v1")
    called = []
    def price(*args):
        called.append(True)
        return 0.0
    if scheme == "Forward" and not gamma:
        # Up-only relative FX bump remains positive.
        result = reprice_sensitivities(asof=ASOF, shifts=shifts, base_quotes={RATE: 0.02, FX: 0.9},
            eur_convention="A365F", price=price, compute_gamma=False)
        assert len(result.scenarios) == 3
    else:
        with pytest.raises(UnsupportedSensitivityError, match="FX spot bumped"):
            reprice_sensitivities(asof=ASOF, shifts=shifts, base_quotes={RATE: 0.02, FX: 0.9},
                eur_convention="A365F", price=price, compute_gamma=gamma)
        assert called == []
    with pytest.raises(ValueError, match="FX spot base"):
        reprice_sensitivities(asof=ASOF, shifts=shifts, base_quotes={RATE: 0.02, FX: 0.0},
            eur_convention="A365F", price=price, compute_gamma=False)


def test_typed_fx_forward_exact_pnl_and_cached_rebuild():
    shifts = resolve_sensitivity(parse_sensitivity_xml(XML), registry(), "v1")
    trade = FXForward("F1", "CP", "NET", date(2026, 2, 26), "USD", 100,
                      "EUR", 92)
    evaluated = EvaluatedFXForward("F1", 0.98, 0.98, 0.9, 1.0,
                                  "EUR", "EUR", 92, date(2026, 2, 27))
    price = eur_fx_forward_pricer(trade, evaluated, FX, ASOF)
    second = RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": "2Y"})
    result = reprice_sensitivities(asof=ASOF, shifts=shifts, base_quotes={RATE: 0.02, second: 0.02, FX: 0.9},
        eur_convention="A365F", price=price, compute_gamma=False)
    assert result.valuation_mode == "pricing_only_no_model"
    assert result.factors[1].delta_pnl == pytest.approx(100 * 0.98 * 0.009, abs=1e-12)
    assert [s.rebuilt for s in result.scenarios] == [1, 1, 0]
    with pytest.raises(UnsupportedSensitivityError, match="unsettled"):
        eur_fx_forward_pricer(trade, evaluated, FX, evaluated.maturity)
    with pytest.raises(UnsupportedSensitivityError, match="unsettled"):
        eur_fx_forward_pricer(trade, __import__("dataclasses").replace(evaluated,
            maturity=date(2026, 2, 25)), FX, ASOF)


def test_future_euribor_swap_discount_fd_converges_and_clean_equals_incremental():
    second = RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": "2Y"})
    projection = {"asof": ASOF, "currency": "EUR", "index_name": "EUR-EURIBOR-6M",
                  "day_counter": "A360", "knots": ((ASOF, 1.0),
                  (date(2026, 2, 26), exp(-0.025)), (date(2027, 2, 26), exp(-0.05)))}
    fixed = SwapLeg(True, "EUR", 1_000_000, "fixed", date(2025, 3, 4), date(2026, 3, 4),
                    "1Y", "TARGET", "ModifiedFollowing", "ModifiedFollowing", "30/360", fixed_rate=0.025)
    floating = SwapLeg(False, "EUR", 1_000_000, "float", fixed.start, fixed.end,
                       "6M", "TARGET", "ModifiedFollowing", "ModifiedFollowing", "A360",
                       index="EUR-EURIBOR-6M")
    price = euribor_swap_pricer(Swap("S1", "CP", "NET", (fixed, floating)), projection)
    early_fixed = __import__("dataclasses").replace(fixed, start=date(2025, 2, 28))
    early_float = __import__("dataclasses").replace(floating, start=date(2025, 2, 28))
    with pytest.raises(UnsupportedSensitivityError, match="swap coupon fixing"):
        euribor_swap_pricer(Swap("S2", "CP", "NET", (early_fixed, early_float)), projection)
    shifts = resolve_sensitivity(parse_sensitivity_xml(XML), registry(), "v1")[:1]
    base = {RATE: 0.02, second: 0.025}
    cache = MarketBuildCache()
    large = reprice_sensitivities(asof=ASOF, shifts=shifts, base_quotes=base,
        eur_convention="A365F", price=price, compute_gamma=False, cache=cache)
    small = reprice_sensitivities(asof=ASOF, shifts=(__import__("dataclasses").replace(shifts[0], size=0.00005),),
        base_quotes=base, eur_convention="A365F", price=price, compute_gamma=False, cache=cache)
    clean = reprice_sensitivities(asof=ASOF, shifts=shifts, base_quotes=base,
        eur_convention="A365F", price=price, compute_gamma=False)
    assert [(s.npv, s.fingerprint) for s in large.scenarios] == [(s.npv, s.fingerprint) for s in clean.scenarios]
    import QuantLib as ql
    original_mode = ql.IborCoupon.usingAtParCoupons()
    try:
        for hostile in (True, False):
            (ql.IborCoupon.createAtParCoupons() if hostile else ql.IborCoupon.createIndexedCoupons())
            repeated = reprice_sensitivities(asof=ASOF, shifts=shifts, base_quotes=base,
                eur_convention="A365F", price=price, compute_gamma=False)
            assert [s.npv for s in repeated.scenarios] == pytest.approx(
                [s.npv for s in clean.scenarios], abs=1e-10)
            assert ql.IborCoupon.usingAtParCoupons() == hostile
        indexed_price = euribor_swap_pricer(Swap("S1", "CP", "NET", (fixed, floating)),
                                            projection, use_at_par_coupons=False)
        indexed = reprice_sensitivities(asof=ASOF, shifts=shifts, base_quotes=base,
            eur_convention="A365F", price=indexed_price, compute_gamma=False)
        ql.IborCoupon.createAtParCoupons()
        indexed_again = reprice_sensitivities(asof=ASOF, shifts=shifts, base_quotes=base,
            eur_convention="A365F", price=indexed_price, compute_gamma=False)
        assert [s.npv for s in indexed.scenarios] == pytest.approx(
            [s.npv for s in indexed_again.scenarios], abs=1e-10)
    finally:
        (ql.IborCoupon.createAtParCoupons() if original_mode else ql.IborCoupon.createIndexedCoupons())
    assert small.base_npv == pytest.approx(large.base_npv, abs=1e-10)
    assert abs(small.factors[0].delta_pnl / 0.00005 - large.factors[0].delta_pnl / 0.0001) < 10
    index = ql.Euribor6M()
    fixing = ql.Date(26, 2, 2025)
    index.addFixing(fixing, 0.9, True)
    try:
        contaminated = reprice_sensitivities(asof=ASOF, shifts=shifts, base_quotes=base,
            eur_convention="A365F", price=price, compute_gamma=False)
        assert [s.npv for s in contaminated.scenarios] == pytest.approx(
            [s.npv for s in clean.scenarios], abs=1e-10)
    finally:
        index.clearFixings()


def test_adjusted_march_schedule_rejects_ambient_asof_fixing():
    import QuantLib as ql
    asof = date(2024, 3, 26)
    projection = {"asof": asof, "currency": "EUR", "index_name": "EUR-EURIBOR-6M",
                  "day_counter": "A360", "knots": ((asof, 1.0),
                  (date(2025, 3, 26), exp(-0.025)), (date(2026, 3, 26), exp(-0.05)))}
    fixed = SwapLeg(True, "EUR", 1_000_000, "fixed", date(2024, 3, 31), date(2025, 3, 31),
                    "1Y", "TARGET", "ModifiedFollowing", "ModifiedFollowing", "30/360", fixed_rate=0.025)
    floating = SwapLeg(False, "EUR", 1_000_000, "float", fixed.start, fixed.end,
                       "6M", "TARGET", "ModifiedFollowing", "ModifiedFollowing", "A360",
                       index="EUR-EURIBOR-6M")
    trade = Swap("S3", "CP", "NET", (fixed, floating))
    start, end = ql.Date(31, 3, 2024), ql.Date(31, 3, 2025)
    schedule = ql.Schedule(start, end, ql.Period(6, ql.Months), ql.TARGET(),
                           ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
    assert schedule[0] == ql.Date(28, 3, 2024)
    assert ql.Euribor6M().fixingDate(schedule[0]) == ql.Date(26, 3, 2024)
    with pytest.raises(UnsupportedSensitivityError, match="swap coupon fixing"):
        euribor_swap_pricer(trade, projection)
    old_date = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = ql.Date(26, 3, 2024)
    index = ql.Euribor6M()
    try:
        discount = ql.FlatForward(ql.Date(26, 3, 2024), 0.02, ql.Actual365Fixed())
        forward = ql.FlatForward(ql.Date(26, 3, 2024), 0.025, ql.Actual365Fixed())
        priced_index = ql.Euribor6M(ql.YieldTermStructureHandle(forward))
        fixed_schedule = ql.Schedule(start, end, ql.Period(1, ql.Years), ql.TARGET(),
                                     ql.ModifiedFollowing, ql.ModifiedFollowing,
                                     ql.DateGeneration.Forward, False)
        vanilla = ql.VanillaSwap(ql.VanillaSwap.Payer, 1_000_000, fixed_schedule, 0.025,
                                 ql.Thirty360(ql.Thirty360.USA), schedule, priced_index,
                                 0.0, ql.Actual360())
        vanilla.setPricingEngine(ql.DiscountingSwapEngine(ql.YieldTermStructureHandle(discount)))
        clean_npv = vanilla.NPV()
        index.addFixing(ql.Date(26, 3, 2024), 0.9, True)
        contaminated_npv = vanilla.NPV()
        assert abs(contaminated_npv - clean_npv) > 10_000
        with pytest.raises(UnsupportedSensitivityError, match="swap coupon fixing"):
            euribor_swap_pricer(trade, projection)
    finally:
        index.clearFixings()
        ql.Settings.instance().evaluationDate = old_date
