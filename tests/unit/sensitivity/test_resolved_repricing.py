from datetime import date
from math import exp

import pytest

from ingot.market_graph import MarketBuildCache, runtime_eur_discount_curve
from ingot.ore_definitions import parse_sensitivity_xml
from ingot.risk_factors import (BuiltNodeKey, OREFactorLabel, ORELayout, ORELayoutEntry,
                                QuoteKey, RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry)
from ingot.sensitivity.resolver import UnsupportedSensitivityError, resolve_sensitivity
from ingot.sensitivity.orchestration import reprice_sensitivities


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
    with pytest.raises(UnsupportedSensitivityError, match="recalibration"):
        resolve_sensitivity(definitions, registry(), "v1", model_policy="recalibrated")
    with pytest.raises(UnsupportedSensitivityError, match="representation"):
        resolve_sensitivity(definitions, registry(BuiltNodeKey("curve:EUR")), "v1")
    par = XML.replace("</DiscountCurve>", "<ParConversion><Instruments>DEP</Instruments>"
                      "<SingleCurve>true</SingleCurve><Conventions><Convention id='D'>D</Convention>"
                      "</Conventions></ParConversion></DiscountCurve>")
    with pytest.raises(UnsupportedSensitivityError, match="par conversion"):
        resolve_sensitivity(parse_sensitivity_xml(par), registry(), "v1")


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
