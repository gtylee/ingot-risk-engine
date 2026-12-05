"""Selected active EUR1D/EUR3M pillars from the pinned capfloor source config."""
from datetime import date
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import QuantLib as ql
import pytest

from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.market_graph import DependencyEdge, DependencyNode, MarketDependencyGraph
from ingot.risk_factors import BuiltNodeKey, QuoteKey, RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry
from ingot.sensitivity.par_conversion import ParConversionError, convert_zero_to_par, extract_par_jacobian


ROOT = Path(__file__).resolve().parents[3]
ASOF = ql.Date(5, 2, 2016)
D1 = RiskFactorKey("DISCOUNT_CURVE", "EUR", {"tenor": "1Y"})
D3 = RiskFactorKey("DISCOUNT_CURVE", "EUR", {"tenor": "3Y"})
F3M = RiskFactorKey("INDEX_CURVE", "EUR-EURIBOR-3M", {"tenor": "3M"})
F2Y = RiskFactorKey("INDEX_CURVE", "EUR-EURIBOR-3M", {"tenor": "2Y"})
KEYS = (D1, D3, F3M, F2Y)
SOURCE = {
    D1: "IR_SWAP/RATE/EUR/2D/1D/1Y",
    D3: "IR_SWAP/RATE/EUR/2D/1D/3Y",
    F3M: "MM/RATE/EUR/2D/3M",
    F2Y: "IR_SWAP/RATE/EUR/2D/3M/2Y",
}


def _registry(source_type=BuiltNodeKey):
    return RiskFactorRegistry(RiskFactorDefinition(k, "zero_rate", "decimal", "EUR",
                                               "interest_rate", source_type(
                                                   f"node:{'EUR1D' if k in (D1, D3) else 'EUR3M'}:{k.coordinate_value('tenor')}"))
                              for k in KEYS)


def _instruments(nodes):
    previous = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = ASOF
    try:
        cal = ql.TARGET()
        spot = cal.advance(ASOF, 2, ql.Days)
        dates_d = [ASOF, cal.advance(spot, 1, ql.Years), cal.advance(spot, 3, ql.Years)]
        dates_f = [ASOF, cal.advance(spot, 3, ql.Months), cal.advance(spot, 2, ql.Years)]
        def curve(dates, keys, counter):
            dfs = [1.0] + [np.exp(-nodes[k] * counter.yearFraction(ASOF, d))
                           for k, d in zip(keys, dates[1:])]
            return ql.DiscountCurve(dates, dfs, counter)
        discount = ql.YieldTermStructureHandle(curve(dates_d, (D1, D3), ql.Actual365Fixed()))
        forward = ql.YieldTermStructureHandle(curve(dates_f, (F3M, F2Y), ql.Actual360()))
        overnight = ql.Eonia(discount)
        ois_1 = ql.MakeOIS(ql.Period(1, ql.Years), overnight, .02,
                            discountingTermStructure=discount)
        ois_3 = ql.MakeOIS(ql.Period(3, ql.Years), overnight, .02,
                            discountingTermStructure=discount)
        index = ql.Euribor3M(forward)
        fixing = cal.advance(ASOF, 5, ql.Days)
        maturity = cal.advance(spot, 2, ql.Years)
        fixed = ql.Schedule(spot, maturity, ql.Period(1, ql.Years), cal,
                            ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
        floating = ql.Schedule(spot, maturity, ql.Period(3, ql.Months), cal,
                               ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
        swap = ql.VanillaSwap(ql.VanillaSwap.Payer, 1_000_000, fixed, .025,
                              ql.Thirty360(ql.Thirty360.USA), floating, index, 0, ql.Actual360())
        swap.setPricingEngine(ql.DiscountingSwapEngine(discount))
        return {D1: ois_1.fairRate(), D3: ois_3.fairRate(),
                F3M: index.fixing(fixing), F2Y: swap.fairRate()}, swap.NPV()
    finally:
        ql.Settings.instance().evaluationDate = previous


def test_source_selected_four_pillar_jacobian_and_independent_repricing():
    source_root = ROOT / "tests/fixtures/fast_validation/pythonore_ported/capfloor_collar/Input"
    config = ET.parse(source_root / "curveconfig.xml")
    selected_market = resolve_pricing_configuration(source_root / "todaysmarket.xml", "default")
    for curve_id, selected in (("EUR1D", (D1, D3)), ("EUR3M", (F3M, F2Y))):
        curve = next(c for c in config.findall(".//YieldCurve") if c.findtext("CurveId") == curve_id)
        active = {q.text.strip() for q in curve.findall(".//Quote") if q.text}
        assert all(SOURCE[k] in active for k in selected)
    nodes = {D1: .018, D3: .021, F3M: .023, F2Y: .025}
    graph = MarketDependencyGraph(
        (DependencyNode("EUR1D", "default", "v1", "discount"),
         DependencyNode("EUR3M", "default", "v1", "forward")),
        (DependencyEdge("EUR1D", "EUR3M"),))
    assert graph.affected_nodes("EUR1D") == ("EUR1D", "EUR3M")
    assert graph.affected_nodes("EUR3M") == ("EUR3M",)
    h = {k: 1e-5 for k in KEYS}
    jac = extract_par_jacobian(nodes, KEYS, h, lambda x: _instruments(x)[0], _registry(),
                               selected_market=selected_market)
    matrix = np.asarray(jac.values)
    assert np.linalg.matrix_rank(matrix) == 4
    # EUR1D shocks rebuild EUR3M-dependent swap pricing; forwarding shocks leave OIS unchanged.
    assert abs(matrix[0, 3]) > 1e-5 and abs(matrix[1, 3]) > 1e-5
    assert np.max(np.abs(matrix[2:, :2])) < 1e-10
    zero_pnl = {}
    for key in KEYS:
        up, down = dict(nodes), dict(nodes)
        up[key] += h[key]
        down[key] -= h[key]
        zero_pnl[key] = (_instruments(up)[1] - _instruments(down)[1]) / 2
    converted = convert_zero_to_par(jac, _registry(), zero_pnl, h,
                                    {k: 1e-5 for k in KEYS}, selected_market=selected_market)
    base_quotes, base_npv = _instruments(nodes)
    for key in KEYS:
        target = dict(base_quotes)
        target[key] += 1e-5
        trial = dict(nodes)
        for _ in range(8):
            quotes, _ = _instruments(trial)
            residual = np.asarray([target[k] - quotes[k] for k in KEYS])
            if np.max(np.abs(residual)) < 1e-13:
                break
            change = np.linalg.solve(matrix.T, residual)
            trial = {k: trial[k] + change[i] for i, k in enumerate(KEYS)}
        assert np.max(np.abs(residual)) < 1e-13
        assert converted[key] == pytest.approx(_instruments(trial)[1] - base_npv, abs=3e-4)


def test_source_quotes_cannot_masquerade_as_built_nodes():
    selected_market = resolve_pricing_configuration(
        ROOT / "tests/fixtures/fast_validation/pythonore_ported/capfloor_collar/Input/todaysmarket.xml",
        "default")
    nodes = {D1: .018, D3: .021, F3M: .023, F2Y: .025}
    with pytest.raises(ParConversionError, match="unsupported node representation"):
        extract_par_jacobian(nodes, KEYS, {k: 1e-5 for k in KEYS},
                             lambda x: _instruments(x)[0], _registry(QuoteKey),
                             selected_market=selected_market)
    forged = RiskFactorRegistry(RiskFactorDefinition(k, "zero_rate", "decimal", "EUR",
                                                    "interest_rate", BuiltNodeKey(SOURCE[k])) for k in KEYS)
    with pytest.raises(ParConversionError, match="unsupported node representation"):
        extract_par_jacobian(nodes, KEYS, {k: 1e-5 for k in KEYS},
                             lambda x: _instruments(x)[0], forged,
                             selected_market=selected_market)


def test_wrong_built_curve_id_is_rejected_before_par_repricing():
    selected_market = resolve_pricing_configuration(
        ROOT / "tests/fixtures/fast_validation/pythonore_ported/capfloor_collar/Input/todaysmarket.xml",
        "default")
    nodes = {D1: .018, D3: .021, F3M: .023, F2Y: .025}
    bad = RiskFactorRegistry(
        RiskFactorDefinition(
            key, "zero_rate", "decimal", "EUR", "interest_rate",
            BuiltNodeKey(f"node:{'WRONG' if key == D1 else 'EUR1D' if key == D3 else 'EUR3M'}:{key.coordinate_value('tenor')}"))
        for key in KEYS)
    with pytest.raises(ParConversionError, match="source curve ID differs"):
        extract_par_jacobian(nodes, KEYS, {key: 1e-5 for key in KEYS},
                             lambda _: pytest.fail("repricing must not start for a wrong curve ID"),
                             bad, selected_market=selected_market)


@pytest.mark.parametrize("bad", (
    RiskFactorKey("DISCOUNT_CURVE", "EUR-EURIBOR-3M", {"tenor": "1Y"}),
    RiskFactorKey("INDEX_CURVE", "EUR", {"tenor": "1Y"}),
))
def test_invalid_kind_qualifier_pair_rejected(bad):
    with pytest.raises(ParConversionError, match="unsupported built curve node"):
        extract_par_jacobian({bad: .02}, (bad,), {bad: 1e-5},
                             lambda n: {bad: n[bad]},
                             RiskFactorRegistry((RiskFactorDefinition(
                                 bad, "zero_rate", "decimal", "EUR", "interest_rate",
                                 BuiltNodeKey("node:EUR1D:1Y")),)),
                             selected_market=resolve_pricing_configuration(
                                 ROOT / "tests/fixtures/fast_validation/pythonore_ported/capfloor_collar/Input/todaysmarket.xml",
                                 "default"))
