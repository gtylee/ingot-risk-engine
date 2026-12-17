"""Bootstrap a projection curve with a compounded receive-leg tenor basis."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from datetime import date
from math import exp, log
from typing import Mapping

import QuantLib as ql

from ingot.market.ql_conventions import _day_counter, _period
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.helper_pillars import HelperPillarPolicy, segment_policy
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.market_builders.helper_curve_cashflows import build_helper_curve_with_cashflows
from ingot.market.curves import build_helper_curve_with_evidence
from ingot.market_builders.root_finding import solve_bisection, solve_discount_pillar_ore_style
from ingot.market_builders.future_helper import _exact_history
from ingot.market_builders.tenor_basis import (
    fair_overnight_tenor_basis_quote, prepare_tenor_basis_quote,
    tenor_basis_helper_cashflows,
)
from ingot.conventions.indices import make_index, resolve_index
from ingot.market_types import SelectedCurveSpec


def build_compounded_tenor_basis_curve(asof: date, spec: SelectedCurveSpec,
                                      quotes: Mapping[str, float],
                                      dependencies: Mapping[str, ql.YieldTermStructure],
                                      *, capture_cashflows: bool = False,
                                      use_ore_brent: bool = True):
    """Use resolved short pillars and one external receive curve.

    The bounded recipe solves the projection curve named on the pay side of
    the source tenor basis convention. For overnight legs, daily observations
    compound to the configured payment frequency and the spread remains outside
    that product. No currencies, market IDs, or stored curve values are inferred.
    """
    basis = [segment for segment in spec.helper_segments if segment.segment_type == "Tenor Basis Swap"]
    short = tuple(segment for segment in spec.helper_segments if segment.segment_type != "Tenor Basis Swap")
    if (len(basis) != 1 or not short or any(
            segment.segment_type not in {"Deposit", "OIS", "FRA"} for segment in short)
            or spec.interpolation_variable.casefold() != "discount"
            or spec.interpolation_method.casefold() != "loglinear"):
        raise ValueError("compounded tenor basis requires deposit/FRA then one basis segment")
    segment = basis[0]
    if any(segment_policy(s) != HelperPillarPolicy() for s in spec.helper_segments):
        raise ValueError("compounded tenor basis has unsupported special pillar policy")
    terms = segment.tenor_basis
    pay_is_overnight = bool(terms and resolve_index(terms.pay_index).overnight)
    receive_is_overnight = bool(terms and resolve_index(terms.receive_index).overnight)
    if (terms is None or not terms.spread_on_receive or terms.include_spread
            or terms.subperiod_coupon_type.casefold() != "compounding"
            or segment.projection_curve_pay != spec.curve_id
            or not segment.projection_curve_receive or segment.projection_curve_receive == spec.curve_id
            or pay_is_overnight != receive_is_overnight
            or (not pay_is_overnight and not spec.discount_curve_id)
            or (spec.discount_curve_id == spec.curve_id)
            or set(dependencies) != ({segment.projection_curve_receive} |
                ({spec.discount_curve_id} if spec.discount_curve_id else set()))):
        raise ValueError("compounded tenor basis source roles are unsupported")
    short_keys = {key for row in short for key in row.quote_ids}
    basis_keys = set(segment.quote_ids)
    declared = {item.quote_id for item in spec.quote_specs}
    if not set(quotes) <= declared or (short_keys | basis_keys) != declared:
        raise ValueError("compounded tenor basis quote identities differ from source")
    short_spec = replace(spec, helper_segments=short, discount_curve_id=None,
                         quote_specs=tuple(item for item in spec.quote_specs if item.quote_id in short_keys))
    short_quote_values = {k: v for k, v in quotes.items() if k in short_keys}
    if capture_cashflows:
        short_result = build_helper_curve_with_cashflows(
            asof, short_spec, short_quote_values, dependency_curves={})
        short_curve, short_pillars, short_cashflows = (
            short_result.curve, short_result.pillars, short_result.cashflows)
    else:
        short_curve, short_pillars = build_helper_curve_with_evidence(
            asof, short_spec, short_quote_values, dependency_curves={})
        short_cashflows = ()
    counter = _day_counter(spec.day_counter)
    dates = list(short_curve.dates())
    discounts = [float(short_curve.discount(day)) for day in dates]
    pillars = list(short_pillars)
    receive = dependencies[segment.projection_curve_receive]
    discount = dependencies.get(spec.discount_curve_id) if spec.discount_curve_id else None
    asof_q = ql.Date.from_date(asof)
    if any(curve.referenceDate() != asof_q for curve in dependencies.values()):
        raise ValueError("tenor basis dependencies differ from valuation date")

    def curve(days, dfs, extrapolate=True):
        return DiscountCurveNodes.from_quantlib(days, dfs).to_quantlib(counter, extrapolate=extrapolate)

    with (source_curve_ql_state(asof, at_par_coupons=spec.at_par_coupons),
          ExitStack() as histories):
        # Overnight basis coupons can start today (zero fixing lag). Native
        # ORE uses an available same-day fixing rather than forecasting it.
        # Install only the selected file's observation for each index and
        # restore the caller state after this curve's complete bootstrap.
        if pay_is_overnight:
            for name in dict.fromkeys((terms.pay_index, terms.receive_index)):
                index = make_index(name, override=spec.index_overrides.get(name))
                value = spec.calibration_fixings.get((name, asof))
                values = {asof_q: value} if value is not None and index.isValidFixingDate(asof_q) else {}
                histories.enter_context(_exact_history(index, values))
        by_quote = {item.quote_id: item for item in spec.quote_specs}
        products = sorted(((_period(by_quote[key].tenor), key) for key in segment.quote_ids if key in quotes),
                          key=lambda row: row[0])
        if not products or any(k not in quotes and not by_quote[k].optional for k in basis_keys):
            raise ValueError("compounded tenor basis source quotes are incomplete")
        for tenor, key in products:
            trial = curve(dates, discounts)
            active_discount = discount or trial
            if pay_is_overnight:
                maturity, _ = fair_overnight_tenor_basis_quote(
                    tenor, trial, receive, active_discount, asof_q,
                    terms, spec.index_overrides)
            else:
                assert discount is not None
                prepared = prepare_tenor_basis_quote(
                    tenor, trial, receive, discount, asof_q, terms, spec.index_overrides)
                maturity = prepared.maturity
            if maturity <= dates[-1]:
                raise ValueError("compounded tenor basis pillars do not increase")

            def implied(log_df):
                trial_curve = curve(dates + [maturity], discounts + [exp(log_df)])
                if pay_is_overnight:
                    return fair_overnight_tenor_basis_quote(
                        tenor, trial_curve, receive, discount or trial_curve, asof_q,
                        terms, spec.index_overrides)[1]
                return prepared.implied_quote(trial_curve)

            target = quotes[key]
            def quote_residual(discount_factor: float) -> float:
                if discount_factor <= 0.0:
                    raise ValueError("compounded tenor basis discount root is non-positive")
                return implied(log(discount_factor)) - target

            if use_ore_brent:
                solved_df, _ = solve_discount_pillar_ore_style(
                    quote_residual, dates, discounts, maturity)
                solved = log(solved_df)
            else:
                # Keep the established Exposure projection numerics stable.
                center = log(discounts[-1])
                radius = 0.5
                for _ in range(8):
                    lower, upper = center - radius, center + radius
                    if (implied(lower) - target) * (implied(upper) - target) <= 0:
                        break
                    radius *= 2
                else:
                    raise ValueError("compounded tenor basis quote has no bracketed discount root")
                solved, _ = solve_bisection(
                    lambda x: implied(x) - target, lower, upper, iterations=72)
            quote = implied(solved)
            if abs(quote-target) > 1e-9:
                raise ArithmeticError("compounded tenor basis failed source quote repricing")
            dates.append(maturity)
            discounts.append(exp(solved))
            pillars.append(HelperPillar(key, target, maturity.to_date(), quote, quote-target))
        result_curve = curve(dates, discounts, spec.extrapolate)
        if capture_cashflows and pay_is_overnight:
            basis_cashflows = tuple(tenor_basis_helper_cashflows(
                spec.curve_id, key, quotes[key], _period(by_quote[key].tenor),
                result_curve, receive, discount or result_curve, asof_q,
                terms, spec.index_overrides) for _, key in products)
            return result_curve, tuple(pillars), tuple(short_cashflows) + basis_cashflows
        if capture_cashflows:
            return result_curve, tuple(pillars), tuple(short_cashflows)
        return result_curve, tuple(pillars)
