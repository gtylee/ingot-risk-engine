"""Bounded scalar bootstrap for genuine ORE source subperiod swaps."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import exp, isfinite, log

import QuantLib as ql

from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _day_counter, _period
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.helper_pillars import select_helper_groups, segment_policy
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup
from ingot.market_builders.root_finding import solve_bisection
from ingot.market_builders.subperiod_swap import prepare_subperiod_swap


@dataclass(frozen=True, slots=True)
class SubperiodSwapCurveClosure:
    curve: ql.YieldTermStructure
    pillars: tuple[HelperPillar, ...]
    cashflows: tuple[RateHelperCashflowGroup, ...]


def has_subperiod_swap(spec):
    return any(segment.swap is not None and segment.swap.float_frequency
               for segment in spec.helper_segments)


def build_subperiod_swap_curve(asof, spec, quotes, dependencies, *, prefix_builder):
    """Build short native QL helpers then one nonoverlapping subperiod segment.

    Other source geometries (mixed solver, lower-priority overlapping prefix,
    off-pillar fixing maturity, historical fixings) fail explicitly.
    """
    segments = spec.helper_segments
    terminal = segments[-1]
    prefix = segments[:-1]
    if (terminal.swap is None or not terminal.swap.float_frequency
            or any(s.segment_type not in {"Deposit", "FRA"} for s in prefix)
            or any(segment_policy(s).pillar_choice != "LastRelevantDate" or s.priority != terminal.priority
                   for s in prefix)
            or terminal.projection_curve not in {None, spec.curve_id}
            or spec.interpolation_variable.casefold() != "discount"
            or spec.interpolation_method.casefold() != "loglinear"
            or spec.extrapolation_method != "ContinuousForward"):
        raise UnsupportedInputError(
            "subperiod swap requires an optional nonoverlapping deposit/FRA prefix and one terminal segment"
        )
    discount_id = spec.discount_curve_id
    external = None
    if discount_id not in {None, spec.curve_id}:
        if set(dependencies) != {discount_id}:
            raise UnsupportedInputError("subperiod swap requires exact selected external discount curve")
        external = dependencies[discount_id]
    elif dependencies:
        raise UnsupportedInputError("self-discounting subperiod swap cannot use an external curve")
    q_asof = ql.Date.from_date(asof)
    if external is not None and external.referenceDate() != q_asof:
        raise UnsupportedInputError("subperiod swap discount curve has different as-of")
    definition = {item.quote_id: item for item in spec.quote_specs}
    declared = tuple(key for segment in segments for key in segment.quote_ids)
    if (set(definition) != set(declared) or len(declared) != len(set(declared))
            or not set(quotes) <= set(declared)
            or any(key not in quotes and not item.optional for key, item in definition.items())
            or any(not isfinite(value) for value in quotes.values())):
        raise UnsupportedInputError("subperiod swap source quotes are incomplete or invalid")
    if prefix:
        prefix_ids = {key for segment in prefix for key in segment.quote_ids}
        prefix_spec = replace(spec, helper_segments=prefix, discount_curve_id=None,
                              quote_specs=tuple(item for item in spec.quote_specs if item.quote_id in prefix_ids))
        built = prefix_builder(asof, prefix_spec, {key: quotes[key] for key in prefix_ids if key in quotes}, {})
        dates = list(built.curve.dates())
        dfs = [float(built.curve.discount(day)) for day in dates]
        pillars, cashflows = list(built.pillars), list(built.cashflows)
    else:
        dates, dfs, pillars, cashflows = [q_asof], [1.], [], []
    policy = segment_policy(terminal)
    rows = []
    for key in terminal.quote_ids:
        if key not in quotes:
            continue
        instrument = prepare_subperiod_swap(
            q_asof, _period(definition[key].tenor), terminal.swap, spec.index_overrides,
            pillar_choice=policy.pillar_choice,
        )
        if instrument.currency != spec.currency:
            raise UnsupportedInputError("subperiod swap index currency differs from source curve")
        rows.append((key, quotes[key], instrument))
    selected = sorted(select_helper_groups(((policy, rows),)), key=lambda row: row[2].pillarDate())
    if not selected:
        raise UnsupportedInputError("subperiod swap has no available helper quotes")
    day_counter = _day_counter(spec.day_counter)

    def curve(days, values, extrapolate=True):
        return DiscountCurveNodes.from_quantlib(days, values).to_quantlib(day_counter, extrapolate=extrapolate)

    for key, quote, instrument in selected:
        pillar = instrument.pillarDate()
        if pillar <= dates[-1]:
            raise UnsupportedInputError("subperiod swap overlaps existing scalar bootstrap pillars")

        def objective(log_df):
            projection = curve(dates + [pillar], dfs + [exp(log_df)])
            return instrument.implied_quote(projection, external or projection) - quote

        center, radius = log(dfs[-1]), .25
        for _ in range(8):
            lo, hi = center - radius, center + radius
            if objective(lo) * objective(hi) <= 0:
                break
            radius *= 2.
        else:
            raise ArithmeticError(f"subperiod swap helper {key} has no bracketed root")
        solved, residual = solve_bisection(objective, lo, hi, iterations=72)
        if abs(residual) > 1e-10:
            raise ArithmeticError(f"subperiod swap helper {key} failed quote repricing")
        dates.append(pillar)
        dfs.append(exp(solved))

    result = curve(dates, dfs, spec.extrapolate)
    discount = external or result
    for key, quote, instrument in selected:
        implied = instrument.implied_quote(result, discount)
        if abs(implied - quote) > 1e-10:
            raise ArithmeticError(f"final subperiod swap curve failed independent repricing at {key}")
        pillars.append(HelperPillar(key, quote, instrument.pillarDate().to_date(), implied, implied - quote))
        cashflows.append(instrument.cashflows(spec.curve_id, key, quote, result, discount))
    return SubperiodSwapCurveClosure(result, tuple(pillars), tuple(cashflows))
