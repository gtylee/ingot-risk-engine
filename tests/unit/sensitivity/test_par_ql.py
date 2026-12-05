from datetime import date
from pathlib import Path

import numpy as np
import QuantLib as ql
import pytest

from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.risk_factors import BuiltNodeKey, RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry
from ingot.sensitivity.par_conversion import (ParConversionError, convert_zero_to_par,
                                              extract_par_jacobian)


ASOF = date(2025, 2, 26)
D = RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": "1Y"})
P = RiskFactorKey("INDEX_CURVE", "EUR-EURIBOR-6M", {"tenor": "2Y"})


def registry():
    return RiskFactorRegistry(RiskFactorDefinition(k, "zero_rate", "decimal", "EUR",
                                               "interest_rate", BuiltNodeKey(
                                                   f"node:{'EUR1D' if k == D else 'EUR6M'}:{'1Y' if k == D else '2Y'}"))
                              for i, k in enumerate((D, P)))


def selected_market():
    root = Path(__file__).resolve().parents[3]
    return resolve_pricing_configuration(
        root / "tests/fixtures/fast_validation/pythonore_ported/capfloor_collar/Input/todaysmarket.xml",
        "default")


def ql_instruments(nodes):
    """Rebuild independent QL deposit-index and two-curve swap instruments."""
    asof = ql.Date(ASOF.day, ASOF.month, ASOF.year)
    previous = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = asof
    try:
        discount = ql.FlatForward(asof, nodes[D], ql.Actual365Fixed())
        projection = ql.FlatForward(asof, nodes[P], ql.Actual360())
        deposit_index = ql.Euribor(ql.Period(1, ql.Years), ql.YieldTermStructureHandle(discount))
        fixing = ql.TARGET().advance(asof, 5, ql.Days)
        deposit_quote = deposit_index.fixing(fixing)
        start = ql.TARGET().advance(asof, 1, ql.Months)
        end = ql.TARGET().advance(start, 2, ql.Years)
        fixed = ql.Schedule(start, end, ql.Period(1, ql.Years), ql.TARGET(),
                            ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
        floating = ql.Schedule(start, end, ql.Period(6, ql.Months), ql.TARGET(),
                               ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
        index = ql.Euribor6M(ql.YieldTermStructureHandle(projection))
        swap = ql.VanillaSwap(ql.VanillaSwap.Payer, 1_000_000, fixed, 0.025,
                              ql.Thirty360(ql.Thirty360.USA), floating, index, 0,
                              ql.Actual360())
        swap.setPricingEngine(ql.DiscountingSwapEngine(ql.YieldTermStructureHandle(discount)))
        return {D: deposit_quote, P: swap.fairRate()}, swap.NPV()
    finally:
        ql.Settings.instance().evaluationDate = previous


def test_quantlib_coupled_par_quotes_and_direct_bump_conversion():
    nodes = {D: .02, P: .024}
    h = {D: 1e-5, P: 1e-5}
    market = selected_market()
    jac = extract_par_jacobian(nodes, (D, P), h, lambda n: ql_instruments(n)[0], registry(),
                               selected_market=market)
    assert jac.values[0][0] > 0 and abs(jac.values[0][1]) > 1e-5
    assert abs(jac.values[1][0]) < 1e-10 and jac.values[1][1] > 0
    zero_pnl = {}
    for key in (D, P):
        up, down = dict(nodes), dict(nodes)
        up[key] += h[key]
        down[key] -= h[key]
        zero_pnl[key] = (ql_instruments(up)[1] - ql_instruments(down)[1]) / 2
    base_quotes = ql_instruments(nodes)[0]
    # Independently solve each one-factor par quote bump by repeated QL rebuilds.
    for key in (D, P):
        errors = []
        for shift in (1e-4, 1e-5):
            converted = convert_zero_to_par(jac, registry(), zero_pnl, h,
                                            {D: shift, P: shift}, selected_market=market)
            target = dict(base_quotes)
            target[key] += shift
            trial = dict(nodes)
            for _ in range(8):
                observed = ql_instruments(trial)[0]
                residual = [target[k] - observed[k] for k in (D, P)]
                if max(abs(v) for v in residual) < 1e-13:
                    break
                correction = np.linalg.solve(np.asarray(jac.values).T, residual)
                trial[D] += correction[0]
                trial[P] += correction[1]
            assert max(abs(v) for v in residual) < 1e-13
            direct = ql_instruments(trial)[1] - ql_instruments(nodes)[1]
            errors.append(abs(converted[key] - direct))
        assert errors[0] < 3e-5
        assert errors[1] < 3e-7
        if key == D:
            assert errors[1] < errors[0] / 50


def test_missing_par_instrument_fails_closed():
    with pytest.raises(ParConversionError, match="par instrument quote set"):
        extract_par_jacobian({D: .02, P: .024}, (D, P), {D: 1e-5, P: 1e-5},
                             lambda _: {D: .02}, registry(), selected_market=selected_market())


def test_node_identity_and_shift_guards():
    other = RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": "2Y"})
    with pytest.raises(ParConversionError, match="key sets must be equal"):
        extract_par_jacobian({D: .02, P: .024}, (other, P), {D: 1e-5, P: 1e-5},
                             lambda n: ql_instruments(n)[0], registry(),
                             selected_market=selected_market())
    with pytest.raises(ParConversionError, match="shifts complete"):
        extract_par_jacobian({D: .02, P: .024}, (D, P), {D: 1e-5},
                             lambda n: ql_instruments(n)[0], registry(),
                             selected_market=selected_market())
