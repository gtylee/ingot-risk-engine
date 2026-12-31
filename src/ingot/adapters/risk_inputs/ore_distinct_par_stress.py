"""Invert a triangular discount and forwarding par shock on distinct sources."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log

from ingot.adapters.risk_inputs.ore_node_stress import spreaded_node_curve
from ingot.adapters.risk_inputs.ore_par_stress_inverse_private import solve_bracketed_par_rate
from ingot.adapters.risk_inputs.ore_sensitivity_market import ORESensitivityMarket
from ingot.market_types import BuiltMarket
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.par_instruments import RateParInstrument, par_rate_and_pillar
from ingot.sensitivity.types import UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class DistinctParRepricing:
    discount_shifts: tuple[float, ...]
    forward_shifts: tuple[float, ...]
    rates: tuple[tuple[RiskFactorKey, float, float], ...]


def invert_distinct_par_stress(
    simulation: ORESensitivityMarket, discount_helpers: tuple[RateParInstrument, ...],
    forward_helpers: tuple[RateParInstrument, ...], shifts, *, at_par: bool,
) -> DistinctParRepricing:
    """Solve domestic single-curve helpers first, then dual-curve term helpers.

    Each axis uses its own aligned grid and discounts. All previously solved
    targets are checked again on the final two-curve market.
    """
    market: BuiltMarket = simulation.market
    currency, index = discount_helpers[0].key.qualifier, forward_helpers[0].key.qualifier
    discount = market.discount_curves[currency]
    forward = market.forwarding_curves[index]
    dgrid, fgrid = simulation.curve_grids[currency], simulation.index_curve_grids[index]
    asof = discount.referenceDate()

    def quote(helper, dc, fc):
        # Native removes today's fixing for the dependency-analysis pass and
        # restores it before converting the scenario against live fair rates.
        observed = market.fixings.get((helper.index_name, market.asof))
        return par_rate_and_pillar(helper, asof, dc, fc, at_par=at_par, todays_fixing=observed)[0]

    inputs = ((discount_helpers, dgrid, discount), (forward_helpers, fgrid, forward))
    bases = {helper.key: quote(helper, discount, discount if helper.single_curve else forward)
             for helper in (*discount_helpers, *forward_helpers)}
    conversion = []
    shocked_discount = discount
    for helpers, grid, source in inputs:
        single_curve = helpers[0].single_curve
        ratios = [1.0] * len(helpers)
        for i, (helper, base_df) in enumerate(zip(helpers, grid.discounts, strict=True)):
            key = helper.key
            target = bases[key] + shifts[key]
            low, high = 1e-8 / base_df, 10.0 / base_df
            if not isfinite(target) or not low < 1 < high:
                raise UnsupportedSensitivityError(f"invalid distinct par stress target or discount bracket for {key}")

            def residual(trial):
                ratios[i] = trial
                curve = spreaded_node_curve(simulation, grid, source, tuple(ratios))
                dc = curve if single_curve else shocked_discount
                return quote(helper, dc, curve) - target

            ratios[i] = solve_bracketed_par_rate(
                residual, key, low=low, high=high, guess=1.0, accuracy=1e-8)
        shocked = spreaded_node_curve(simulation, grid, source, tuple(ratios))
        if single_curve:
            shocked_discount = shocked
        conversion.append((tuple(-log(ratio) / time for ratio, time in zip(ratios, grid.times, strict=True)), shocked))

    (discount_shifts, shocked_discount), (forward_shifts, shocked_forward) = conversion
    results = []
    for helper in (*discount_helpers, *forward_helpers):
        key = helper.key
        shocked = quote(helper, shocked_discount, shocked_discount if helper.single_curve else shocked_forward)
        if not isfinite(shocked) or abs(shocked - bases[key] - shifts[key]) > 1e-8:
            raise UnsupportedSensitivityError(f"distinct par stress failed final helper repricing for {key}")
        results.append((key, bases[key], shocked))
    return DistinctParRepricing(discount_shifts, forward_shifts, tuple(results))
