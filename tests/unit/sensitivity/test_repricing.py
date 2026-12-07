import ast
import csv
from pathlib import Path

import pytest

from ingot.ore_definitions import parse_sensitivity_xml
from ingot.risk_factors import (BuiltNodeKey, OREFactorLabel, ORELayout,
                                ORELayoutEntry, QuoteKey, RiskFactorDefinition,
                                RiskFactorKey, RiskFactorRegistry)
from ingot.sensitivity.repricing import ScenarioValuation, reprice_factor_sensitivities
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError
from ingot.adapters.risk_inputs.ore_sensitivity import resolve_sensitivity
from ingot.reports.ore_sensitivity import render_ore_sensitivity_report


def shift(*, key=None, source=None, scheme="central", kind="absolute", size=0.001,
          target_size=None):
    key = key or RiskFactorKey("DISCOUNT_CURVE", "CAD", {"pillar": "2Y"})
    return ResolvedShift(key, OREFactorLabel("DiscountCurve", key.qualifier, 0),
                         source or QuoteKey("ZERO/RATE/CAD/CAD_DISC/ACT/2Y"),
                         "DiscountingCurves", "zero_rate", "decimal", "CAD",
                         "interest_rate", size, kind, scheme, target_size=target_size)


def test_generic_quote_repricing_preserves_finite_difference_results_and_units():
    key = RiskFactorKey("DISCOUNT_CURVE", "CAD", {"pillar": "2Y"})
    spec = shift(key=key)
    base = {key: 0.02}
    seen = []

    def evaluate(quotes):
        seen.append(quotes)
        rate = quotes[key]
        return ScenarioValuation(100 * rate + 10_000 * rate**2,
                                 f"CAD-discount:{rate:.6f}", rebuilt=1)

    result = reprice_factor_sensitivities(shifts=(spec,), base_values=base,
                                         compute_gamma=True, evaluate=evaluate)
    h = 0.001
    expected = lambda rate: 100 * rate + 10_000 * rate**2
    assert result.base_npv == pytest.approx(expected(0.02))
    assert result.factors[0].actual_shift == h
    assert result.factors[0].delta_pnl == pytest.approx((expected(0.021) - expected(0.019)) / 2)
    assert result.factors[0].gamma_pnl == pytest.approx(2 * 10_000 * h**2)
    assert [scenario.direction for scenario in result.scenarios] == ["base", "up", "down"]
    assert all(scenario.fingerprint.startswith("CAD-discount:") for scenario in result.scenarios)
    assert all(scenario.rebuilt == 1 for scenario in result.scenarios)
    assert base[key] == 0.02
    with pytest.raises(TypeError):
        seen[0][key] = 0.03


@pytest.mark.parametrize("scheme", ["forward", "backward", "central"])
def test_quote_repricing_scales_delta_and_gamma_to_target_shift_without_changing_npvs(scheme):
    key = RiskFactorKey("DISCOUNT_CURVE", "CAD", {"pillar": "2Y"})
    base = 0.02
    actual, target = 0.001, 0.002
    price = lambda rate: 100 * rate + 10_000 * rate**2
    seen = []

    def evaluate(quotes):
        seen.append(quotes[key])
        return ScenarioValuation(price(quotes[key]), f"rate:{quotes[key]:.6f}")

    result = reprice_factor_sensitivities(
        shifts=(shift(key=key, scheme=scheme, size=actual, target_size=target),),
        base_values={key: base}, compute_gamma=True, evaluate=evaluate)
    factor = result.factors[0]
    up, down = price(base + actual), price(base - actual)
    raw_delta = {"forward": up - price(base), "backward": price(base) - down,
                 "central": (up - down) / 2}[scheme]
    assert factor.actual_shift == pytest.approx(actual)
    assert factor.target_shift == pytest.approx(target)
    assert factor.delta_pnl == pytest.approx(raw_delta * target / actual)
    assert factor.gamma_pnl == pytest.approx(
        (up - 2 * price(base) + down) * (target / actual) ** 2)
    assert result.base_npv == pytest.approx(price(base))
    assert [scenario.npv for scenario in result.scenarios] == pytest.approx(
        [price(base), up, down])
    assert seen == [base, base + actual, base - actual]


def test_cross_gamma_uses_up_up_inclusion_exclusion_and_ore_target_scaling():
    first = RiskFactorKey("DISCOUNT_CURVE", "CAD", {"pillar": "2Y"})
    second = RiskFactorKey("DISCOUNT_CURVE", "CAD", {"pillar": "5Y"})
    base = {first: 0.02, second: 0.03}
    h1, h2, t1, t2 = 0.001, 0.002, 0.003, 0.004

    def npv(values):
        x, y = values[first], values[second]
        return 7 * x * y + 2 * x - 3 * y

    result = reprice_factor_sensitivities(
        shifts=(shift(key=first, size=h1, target_size=t1, scheme="forward"),
                shift(key=second, source=QuoteKey("ZERO/RATE/CAD/CAD_DISC/ACT/5Y"),
                      size=h2, target_size=t2, scheme="forward")),
        base_values=base, compute_gamma=False,
        evaluate=lambda values: ScenarioValuation(npv(values), repr(sorted(values.items(), key=str))),
        cross_pairs=((second, first),))

    cross = result.crosses[0]
    assert cross.factors == (first, second)
    assert cross.actual_shifts == pytest.approx((h1, h2))
    assert cross.target_shifts == pytest.approx((t1, t2))
    assert cross.cross_gamma_pnl == pytest.approx(7 * t1 * t2, abs=1e-15)
    assert [scenario.direction for scenario in result.scenarios] == [
        "base", "up", "up", "joint_up"]
    assert [scenario.factors for scenario in result.scenarios] == [
        (), (first,), (second,), (first, second)]
    # Scenario diagnostics stay at the actual raw quote values; normalization
    # applies only to the reported sensitivity amounts.
    expected_points = [base, {**base, first: base[first] + h1},
                       {**base, second: base[second] + h2},
                       {first: base[first] + h1, second: base[second] + h2}]
    assert [scenario.npv for scenario in result.scenarios] == pytest.approx(
        [npv(point) for point in expected_points])
    rows = list(csv.reader(render_ore_sensitivity_report(result, "CAD").splitlines()))
    assert [float(rows[1][3]), float(rows[2][3])] == pytest.approx([t1, t2])
    assert rows[3][2:6] == ["DiscountCurve/CAD/0/2Y", format(t1, ".15g"),
                            "DiscountCurve/CAD/0/5Y", format(t2, ".15g")]
    assert rows[3][8] == "#N/A"
    assert float(rows[3][9]) == pytest.approx(cross.cross_gamma_pnl)


def test_invalid_cross_pair_is_rejected_before_valuation():
    first = RiskFactorKey("DISCOUNT_CURVE", "CAD", {"pillar": "2Y"})
    second = RiskFactorKey("DISCOUNT_CURVE", "CAD", {"pillar": "5Y"})
    called = []
    with pytest.raises(UnsupportedSensitivityError, match="duplicate cross"):
        reprice_factor_sensitivities(
            shifts=(shift(key=first), shift(key=second)),
            base_values={first: 0.02, second: 0.03}, compute_gamma=False,
            evaluate=lambda quotes: called.append(True),
            cross_pairs=((first, second), (second, first)))
    assert called == []


def test_invalid_target_shift_is_rejected_at_resolved_boundary():
    with pytest.raises(ValueError, match="target shift size"):
        shift(target_size=0)


@pytest.mark.parametrize(("scheme", "expected_delta", "scenario_count"), [
    ("forward", 0.1, 2),
    ("backward", 0.1, 3),
    ("central", 0.1, 3),
])
def test_generic_quote_repricing_respects_ore_shift_scheme(scheme, expected_delta, scenario_count):
    key = RiskFactorKey("DISCOUNT_CURVE", "CAD", {"pillar": "2Y"})
    result = reprice_factor_sensitivities(
        shifts=(shift(key=key, scheme=scheme),), base_values={key: 0.02},
        compute_gamma=False,
        evaluate=lambda quotes: ScenarioValuation(100 * quotes[key], str(quotes[key])))
    assert result.factors[0].delta_pnl == pytest.approx(expected_delta)
    assert result.factors[0].gamma_pnl is None
    assert len(result.scenarios) == scenario_count


def test_quote_repricing_rejects_missing_semantic_source_before_valuation():
    key = RiskFactorKey("DISCOUNT_CURVE", "CAD", {"pillar": "2Y"})
    spec = shift(key=RiskFactorKey("DISCOUNT_CURVE", "CAD", {"pillar": "3Y"}))
    called = []
    with pytest.raises(UnsupportedSensitivityError, match="supported quote or built node"):
        reprice_factor_sensitivities(
            shifts=(spec,), base_values={key: 0.02}, compute_gamma=False,
            evaluate=lambda _: called.append(True))
    assert called == []


def test_quote_repricing_accepts_a_typed_discount_curve_node():
    key = RiskFactorKey("DISCOUNT_CURVE", "CAD", {"pillar": "2Y"})
    spec = shift(key=key, source=BuiltNodeKey("discount-curve/CAD_DISC/CAD/2Y"),
                 size=0.001, scheme="forward")
    result = reprice_factor_sensitivities(
        shifts=(spec,), base_values={key: 0.02}, compute_gamma=False,
        evaluate=lambda values: ScenarioValuation(values[key] * 100.0, "discount-node"))
    assert result.factors[0].delta_pnl == pytest.approx(0.1)


def test_pure_repricing_module_has_no_source_or_market_parsing_dependencies():
    sensitivity_dir = Path(__file__).parents[3] / "src/ingot/sensitivity"
    forbidden = ("xml", "ingot.ore_definitions", "ingot.market", "ingot.adapters",
                 "ingot.pricing", "ingot.sensitivity.resolver")
    for source in sensitivity_dir.glob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
            elif isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
        assert not any(module.startswith(forbidden) for module in imports), source.name


def test_index_currency_comes_from_typed_definition_not_index_name():
    key = RiskFactorKey("INDEX_CURVE", "OVERNIGHT-RATE", {"tenor": "1Y"})
    registry = RiskFactorRegistry(
        (RiskFactorDefinition(key, "zero_rate", "decimal", "CAD", "interest_rate",
                              QuoteKey("ZERO/RATE/CAD/CAD_FWD/ACT/1Y")),),
        (ORELayout("layout-v1", (ORELayoutEntry(OREFactorLabel("IndexCurve", "OVERNIGHT-RATE", 0),
                                                key),)),))
    definitions = parse_sensitivity_xml('''<SensitivityAnalysis><IndexCurves>
      <IndexCurve index="OVERNIGHT-RATE"><ShiftType>Absolute</ShiftType>
      <ShiftSize>0.0001</ShiftSize><ShiftScheme>Forward</ShiftScheme>
      <ShiftTenors>1Y</ShiftTenors></IndexCurve></IndexCurves></SensitivityAnalysis>''')
    resolved = resolve_sensitivity(definitions, registry, "layout-v1")
    assert resolved.shifts[0].currency == "CAD"
    assert resolved.shifts[0].source_role == "IndexForwardingCurves"


def test_ore_cross_gamma_prefix_selects_distinct_buckets_of_the_same_curve():
    keys = (RiskFactorKey("DISCOUNT_CURVE", "CAD", {"pillar": tenor})
            for tenor in ("1Y", "5Y"))
    first, second = keys
    registry = RiskFactorRegistry(
        tuple(RiskFactorDefinition(key, "zero_rate", "decimal", "CAD", "interest_rate",
                                   QuoteKey(f"ZERO/RATE/CAD/CAD_DISC/ACT/{tenor}"))
              for key, tenor in zip((first, second), ("1Y", "5Y"))),
        (ORELayout("layout-v1", (
            ORELayoutEntry(OREFactorLabel("DiscountCurve", "CAD", 0), first),
            ORELayoutEntry(OREFactorLabel("DiscountCurve", "CAD", 1), second))),))
    definitions = parse_sensitivity_xml('''<SensitivityAnalysis><DiscountCurves>
      <DiscountCurve ccy="CAD"><ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize>
      <ShiftScheme>Forward</ShiftScheme><ShiftTenors>1Y,5Y</ShiftTenors></DiscountCurve>
      </DiscountCurves><CrossGammaFilter>
      <Pair>DiscountCurve/CAD,DiscountCurve/CAD</Pair>
      </CrossGammaFilter></SensitivityAnalysis>''')
    resolved = resolve_sensitivity(definitions, registry, "layout-v1")
    assert resolved.cross_pairs == ((first, second),)


def test_ore_cross_gamma_prefix_with_no_resolved_factor_fails_closed():
    key = RiskFactorKey("DISCOUNT_CURVE", "CAD", {"pillar": "1Y"})
    registry = RiskFactorRegistry((RiskFactorDefinition(
        key, "zero_rate", "decimal", "CAD", "interest_rate",
        QuoteKey("ZERO/RATE/CAD/CAD_DISC/ACT/1Y")),),
        (ORELayout("layout-v1", (ORELayoutEntry(
            OREFactorLabel("DiscountCurve", "CAD", 0), key),)),))
    definitions = parse_sensitivity_xml('''<SensitivityAnalysis><DiscountCurves>
      <DiscountCurve ccy="CAD"><ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize>
      <ShiftScheme>Forward</ShiftScheme><ShiftTenors>1Y</ShiftTenors></DiscountCurve>
      </DiscountCurves><CrossGammaFilter><Pair>DiscountCurve/USD,DiscountCurve/USD</Pair>
      </CrossGammaFilter></SensitivityAnalysis>''')
    with pytest.raises(UnsupportedSensitivityError, match="matched no resolved factors"):
        resolve_sensitivity(definitions, registry, "layout-v1")
