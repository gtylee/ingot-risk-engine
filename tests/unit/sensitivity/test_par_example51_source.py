"""Selected source-built Example 51 EUR1D/EUR6M node-to-par comparison."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
from datetime import date
from math import exp, log
from pathlib import Path

import numpy as np
import QuantLib as ql
import pytest

from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.ore_eur_swap_curves import EurSwapMarketSources, build_eur_swap_curve_closure
from ingot.risk_factors import BuiltNodeKey, RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry
from ingot.sensitivity.par_conversion import convert_zero_to_par, extract_par_jacobian


SOURCE = NATIVE_ROOT / 'Examples/Input'
ASOF = date(2016, 2, 5)
QIDS = ("IR_SWAP/RATE/EUR/2D/1D/1Y", "IR_SWAP/RATE/EUR/2D/1D/3Y",
        "MM/RATE/EUR/2D/6M", "IR_SWAP/RATE/EUR/2D/6M/2Y")
KEYS = (RiskFactorKey("DISCOUNT_CURVE", "EUR", {"tenor": "1Y"}),
        RiskFactorKey("DISCOUNT_CURVE", "EUR", {"tenor": "3Y"}),
        RiskFactorKey("INDEX_CURVE", "EUR-EURIBOR-6M", {"tenor": "6M"}),
        RiskFactorKey("INDEX_CURVE", "EUR-EURIBOR-6M", {"tenor": "2Y"}))


def _qdate(day):
    return ql.Date(day.day, day.month, day.year)


def _selected(closure):
    asof = _qdate(ASOF)
    snapshots = (closure.discount, closure.discount, closure.euribor_6m, closure.euribor_6m)
    selected = {}
    selected_dates = {}
    for key, qid, snapshot in zip(KEYS, QIDS, snapshots):
        # Helper pillar dates include OIS payment lag; use the source build's
        # quote-to-knot ordering instead of an approximated tenor date.
        day = snapshot.knots[snapshot.quote_ids.index(qid) + 1][0]
        knot = dict(snapshot.knots)
        t = ql.Actual365Fixed().yearFraction(asof, _qdate(day))
        selected[key] = -log(knot[day]) / t
        selected_dates[key] = day
    return selected, selected_dates


def _price(nodes, closure, dates):
    previous = ql.Settings.instance().evaluationDate
    asof = _qdate(ASOF)
    ql.Settings.instance().evaluationDate = asof
    try:
        counter = ql.Actual365Fixed()
        def curve(snapshot):
            knots = dict(snapshot.knots)
            for key, day in dates.items():
                if (snapshot is closure.discount) == (key.kind == "DISCOUNT_CURVE"):
                    t = counter.yearFraction(asof, _qdate(day))
                    knots[day] = exp(-nodes[key] * t)
            curve = ql.DiscountCurve([_qdate(d) for d in knots], list(knots.values()), counter)
            curve.enableExtrapolation()  # The source EUR6M strip extends past EUR1D.
            return ql.YieldTermStructureHandle(curve)
        discount = curve(closure.discount)
        forward = curve(closure.euribor_6m)
        cal = ql.TARGET()
        spot = cal.advance(asof, 2, ql.Days)
        eonia = ql.Eonia(discount)
        quotes = {}
        for key, years in ((KEYS[0], 1), (KEYS[1], 3)):
            end = spot + ql.Period(years, ql.Years)
            schedule = ql.Schedule(spot, end, ql.Period(1, ql.Years), cal,
                                   ql.Following, ql.Following, ql.DateGeneration.Backward, False)
            swap = ql.OvernightIndexedSwap(ql.OvernightIndexedSwap.Payer, 1.0,
                  schedule, .01, ql.Actual360(), eonia, 0.0, 1, ql.Following,
                  cal, False, ql.RateAveraging.Compound, ql.nullInt(), 0)
            swap.setPricingEngine(ql.DiscountingSwapEngine(discount))
            quotes[key] = swap.fairRate()
        index = ql.Euribor6M(forward)
        start = spot
        maturity = cal.advance(start, 6, ql.Months)
        quotes[KEYS[2]] = ((forward.discount(start) / forward.discount(maturity) - 1) /
                           index.dayCounter().yearFraction(start, maturity))
        end = spot + ql.Period(2, ql.Years)
        fixed = ql.Schedule(spot, end, ql.Period(1, ql.Years), cal,
                            ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Backward, False)
        floating = ql.Schedule(spot, end, ql.Period(6, ql.Months), cal,
                               ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Backward, False)
        portfolio = ql.VanillaSwap(ql.VanillaSwap.Payer, 1_000_000, fixed, .01,
                                    ql.Thirty360(ql.Thirty360.USA), floating, index,
                                    0.0, index.dayCounter(), ql.ModifiedFollowing, False)
        portfolio.setPricingEngine(ql.DiscountingSwapEngine(discount))
        quotes[KEYS[3]] = portfolio.fairRate()
        return quotes, portfolio.NPV()
    finally:
        ql.Settings.instance().evaluationDate = previous


def test_source_market_selected_nodes_to_par_bump():
    if not SOURCE.is_dir():
        pytest.skip("pinned original Example 51 source unavailable")
    sources = EurSwapMarketSources(
        SOURCE / "curveconfig.xml", SOURCE / "conventions.xml",
        SOURCE / "market_20160205.txt", SOURCE / "todaysmarket.xml")
    role = resolve_pricing_configuration(SOURCE / "todaysmarket.xml", "default")
    closure = build_eur_swap_curve_closure(
        sources, ASOF, role, required_indices=("EUR-EONIA", "EUR-EURIBOR-6M"))
    assert closure.asof == ASOF
    assert set(QIDS[:2]) <= set(closure.discount.quote_ids)
    assert set(QIDS[2:]) <= set(closure.euribor_6m.quote_ids)
    market = {fields[1]: float(fields[2]) for line in (SOURCE / "market_20160205.txt").read_text().splitlines()
              if len(fields := line.split()) == 3 and fields[0] == "20160205" and fields[1] in QIDS}
    assert set(market) == set(QIDS)
    nodes, dates = _selected(closure)
    base_quotes, base_npv = _price(nodes, closure, dates)
    for key, qid in zip(KEYS, QIDS):
        assert base_quotes[key] == pytest.approx(market[qid], abs=1e-10)
    registry = RiskFactorRegistry(RiskFactorDefinition(k, "zero_rate", "decimal", "EUR",
                    "interest_rate", BuiltNodeKey(f"node:{'EUR1D' if i < 2 else 'EUR6M'}:{k.coordinate_value('tenor')}"))
                    for i, k in enumerate(KEYS))
    shifts = {k: 1e-6 for k in KEYS}
    jac = extract_par_jacobian(nodes, KEYS, shifts,
                               lambda n: _price(n, closure, dates)[0], registry,
                               selected_market=role)
    matrix = np.asarray(jac.values)
    assert np.linalg.matrix_rank(matrix) == 4
    assert np.max(np.abs(matrix[2:, :2])) < 1e-10
    assert abs(matrix[0, 3]) > 1e-6
    pnl = {}
    for key in KEYS:
        up, down = dict(nodes), dict(nodes)
        up[key] += shifts[key]
        down[key] -= shifts[key]
        pnl[key] = (_price(up, closure, dates)[1] - _price(down, closure, dates)[1]) / 2
    converted = convert_zero_to_par(jac, registry, pnl, shifts, shifts,
                                    selected_market=role)
    for key in KEYS:
        target = dict(base_quotes)
        target[key] += shifts[key]
        trial = dict(nodes)
        for _ in range(8):
            observed = _price(trial, closure, dates)[0]
            residual = np.asarray([target[k] - observed[k] for k in KEYS])
            if np.max(np.abs(residual)) < 1e-13:
                break
            correction = np.linalg.solve(matrix.T, residual)
            trial = {k: trial[k] + correction[i] for i, k in enumerate(KEYS)}
        assert np.max(np.abs(residual)) < 1e-13
        assert converted[key] == pytest.approx(_price(trial, closure, dates)[1] - base_npv, abs=1e-4)
