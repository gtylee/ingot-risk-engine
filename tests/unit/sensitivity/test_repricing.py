import ast
from pathlib import Path

import pytest

from ingot.ore_definitions import parse_sensitivity_xml
from ingot.risk_factors import (BuiltNodeKey, OREFactorLabel, ORELayout,
                                ORELayoutEntry, QuoteKey, RiskFactorDefinition,
                                RiskFactorKey, RiskFactorRegistry)
from ingot.sensitivity.repricing import ScenarioValuation, reprice_quote_sensitivities
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError
from ingot.adapters.risk_inputs.ore_sensitivity import resolve_sensitivity


def shift(*, key=None, source=None, scheme="central", kind="absolute", size=0.001):
    key = key or RiskFactorKey("DISCOUNT_CURVE", "CAD", {"pillar": "2Y"})
    return ResolvedShift(key, OREFactorLabel("DiscountCurve", key.qualifier, 0),
                         source or QuoteKey("ZERO/RATE/CAD/CAD_DISC/ACT/2Y"),
                         "DiscountingCurves", "zero_rate", "decimal", "CAD",
                         "interest_rate", size, kind, scheme)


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

    result = reprice_quote_sensitivities(shifts=(spec,), base_quotes=base,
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


@pytest.mark.parametrize(("scheme", "expected_delta", "scenario_count"), [
    ("forward", 0.1, 2),
    ("backward", 0.1, 3),
    ("central", 0.1, 3),
])
def test_generic_quote_repricing_respects_ore_shift_scheme(scheme, expected_delta, scenario_count):
    key = RiskFactorKey("DISCOUNT_CURVE", "CAD", {"pillar": "2Y"})
    result = reprice_quote_sensitivities(
        shifts=(shift(key=key, scheme=scheme),), base_quotes={key: 0.02},
        compute_gamma=False,
        evaluate=lambda quotes: ScenarioValuation(100 * quotes[key], str(quotes[key])))
    assert result.factors[0].delta_pnl == pytest.approx(expected_delta)
    assert result.factors[0].gamma_pnl is None
    assert len(result.scenarios) == scenario_count


@pytest.mark.parametrize("invalid", ["built-node", "missing-key"])
def test_quote_repricing_rejects_non_quote_or_missing_semantic_source_before_valuation(invalid):
    key = RiskFactorKey("DISCOUNT_CURVE", "CAD", {"pillar": "2Y"})
    spec = shift(key=(RiskFactorKey("DISCOUNT_CURVE", "CAD", {"pillar": "3Y"})
                      if invalid == "missing-key" else key),
                 source=BuiltNodeKey("constructed:discount") if invalid == "built-node" else None)
    called = []
    with pytest.raises(UnsupportedSensitivityError, match="raw quote"):
        reprice_quote_sensitivities(
            shifts=(spec,), base_quotes={key: 0.02}, compute_gamma=False,
            evaluate=lambda _: called.append(True))
    assert called == []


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
    assert resolved[0].currency == "CAD"
    assert resolved[0].source_role == "IndexForwardingCurves"
