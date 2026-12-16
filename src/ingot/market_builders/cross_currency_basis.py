"""Pricing and scalar solving kernels for nonresettable cross-currency basis quotes."""
from __future__ import annotations

from math import exp, isfinite, log
from typing import Callable

import QuantLib as ql

from ingot.market_builders.root_finding import solve_bisection, solve_discount_pillar_ore_style


def fair_cross_currency_basis_spread(
    *, flat_leg: ql.Leg, spread_leg: ql.Leg,
    flat_discount: ql.YieldTermStructure,
    spread_discount: ql.YieldTermStructure,
    spot: float, settlement_date: ql.Date, asof: ql.Date,
    flat_is_domestic: bool, quote: float,
) -> float:
    """Price the source spread convention from resolved legs and curves."""
    if flat_is_domestic:
        conversion = spot * flat_discount.discount(settlement_date) / \
            spread_discount.discount(settlement_date)
        npv = (
            ql.CashFlows.npv(flat_leg, flat_discount, False, asof, asof)
            - conversion * ql.CashFlows.npv(spread_leg, spread_discount, False, asof, asof)
        )
        payer_bps = -conversion * ql.CashFlows.bps(
            spread_leg, spread_discount, False, asof, asof)
    else:
        conversion = spot * spread_discount.discount(settlement_date) / \
            flat_discount.discount(settlement_date)
        npv = (
            -ql.CashFlows.npv(spread_leg, spread_discount, False, asof, asof)
            + conversion * ql.CashFlows.npv(flat_leg, flat_discount, False, asof, asof)
        )
        payer_bps = -ql.CashFlows.bps(
            spread_leg, spread_discount, False, asof, asof)
    if not isfinite(payer_bps) or abs(payer_bps) <= 1e-18:
        raise ArithmeticError("cross-currency basis spread leg has zero sensitivity")
    return quote - npv / (payer_bps / 1e-4)


def solve_monotone_discount_pillar(
    *, anchor_discount: float, quote: float,
    implied_quote: Callable[[float], float], quote_key: str,
    product_name: str = "cross-currency basis",
    bootstrap_dates: list[ql.Date] | None = None,
    bootstrap_discounts: list[float] | None = None,
    maturity: ql.Date | None = None,
) -> tuple[float, float, float]:
    """Solve one uniquely bracketed, monotone discount pillar.

    Candidate-curve construction and configured instrument pricing stay in the
    source adapter. This kernel owns only the common positive-discount bracket,
    monotonicity check, bisection and quote residual contract.
    """
    if not isfinite(anchor_discount) or anchor_discount <= 0:
        raise ArithmeticError(f"{product_name} extrapolation has an invalid initial discount")
    lower, upper = anchor_discount * exp(-0.25), anchor_discount * exp(0.25)
    lower_value, upper_value = implied_quote(lower) - quote, implied_quote(upper) - quote
    expansion = 0
    while lower_value * upper_value > 0 and expansion < 5:
        lower *= exp(-0.25)
        upper *= exp(0.25)
        lower_value, upper_value = implied_quote(lower) - quote, implied_quote(upper) - quote
        expansion += 1
    if lower_value * upper_value > 0:
        raise ArithmeticError(
            f"{product_name} root is not economically bracketed for {quote_key}")
    samples = [lower * exp(log(upper / lower) * index / 16) for index in range(17)]
    sample_values = [implied_quote(value) - quote for value in samples]
    monotone = all(right <= left + 1e-10
                   for left, right in zip(sample_values, sample_values[1:]))
    monotone = monotone or all(right >= left - 1e-10
                               for left, right in zip(sample_values, sample_values[1:]))
    sign_changes = sum(left * right < 0
                       for left, right in zip(sample_values, sample_values[1:]))
    if not monotone or sign_changes != 1:
        raise ArithmeticError(f"{product_name} root is ambiguous for {quote_key}")
    if bootstrap_dates is not None or bootstrap_discounts is not None or maturity is not None:
        if bootstrap_dates is None or bootstrap_discounts is None or maturity is None:
            raise ArithmeticError(f"{product_name} bootstrap state is incomplete for {quote_key}")
        try:
            root, solver_error = solve_discount_pillar_ore_style(
                lambda value: implied_quote(value) - quote,
                bootstrap_dates, bootstrap_discounts, maturity)
        except (ValueError, RuntimeError) as exc:
            raise ArithmeticError(f"{product_name} native bootstrap failed for {quote_key}: {exc}") from exc
    else:
        root, solver_error = solve_bisection(
            lambda value: implied_quote(value) - quote, lower, upper, iterations=100)
    implied = implied_quote(root)
    residual = implied - quote
    if abs(residual) > 1e-8 or abs(solver_error) > 1e-10:
        raise ArithmeticError(f"{product_name} quote failed repricing for {quote_key}")
    return root, implied, residual


__all__ = ["fair_cross_currency_basis_spread", "solve_monotone_discount_pillar"]
