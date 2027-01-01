"""Reusable LGM swaption reduction for ORE's ``FloatSpreadMapping=proRata``."""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from math import erfc, exp, isfinite, sqrt

from ingot.calibration.lgm.coupon_projection import projected_coupon_amount
from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.calibration.lgm.types import SwaptionInstrument
from ingot.simulation.lgm import LGM1F, LGMParams


@dataclass(frozen=True, slots=True)
class ProRataCashflows:
    settlement_discount: float
    fixed_discounts: tuple[float, ...]
    fixed_amount_corrections: tuple[float, ...]
    settlement_correction: float
    floating_to_fixed_ratio: int


@dataclass(frozen=True, slots=True)
class _ProRataPricingTerms:
    expiry: float
    loadings: tuple[float, ...]
    coefficients: tuple[float, ...]
    constant: float
    payer: bool


def _compile_pricing_terms(inst: SwaptionInstrument, cashflows: ProRataCashflows,
                           *, model_clock: str, kappa: float) -> _ProRataPricingTerms:
    if model_clock not in {"ACT/360", "ACT/365F"}:
        raise ValueError("unsupported explicit proRata LGM model clock")
    if not isfinite(kappa) or kappa < 0:
        raise ValueError("invalid explicit proRata LGM reversion or alpha grid")
    if (len(cashflows.fixed_discounts) != len(inst.schedule.payment_dates)
            or len(cashflows.fixed_amount_corrections) != len(inst.schedule.payment_dates)):
        raise ValueError("proRata cashflows differ from the resolved fixed schedule")
    denominator = 360.0 if model_clock == "ACT/360" else 365.0

    def time(day: date) -> float:
        return (day - inst.asof).days / denominator

    # H depends on kappa and the payment dates, but not on the trial alpha
    # bucket. Compile this schedule once instead of rebuilding LGM for every
    # alpha-bisection evaluation.
    model = LGM1F(LGMParams((), (0.0,), (), (kappa,),
        model_reference_date=inst.asof, model_day_counter=model_clock,
        provenance="ore-prorata-swaption"))
    expiry = time(inst.quote.expiry)
    h0 = model.H(time(inst.floating_schedule[0].accrual_start))
    loadings = tuple(model.H(time(day)) - h0 for day in inst.schedule.payment_dates)
    coefficients = tuple((inst.quote.strike * accrual - correction) * discount
        for accrual, correction, discount in zip(inst.schedule.accrual_fractions,
            cashflows.fixed_amount_corrections, cashflows.fixed_discounts))
    coefficients = coefficients[:-1] + (coefficients[-1] + cashflows.fixed_discounts[-1],)
    constant = (1.0 + cashflows.settlement_correction) * cashflows.settlement_discount
    if (not isfinite(constant) or constant <= 0
            or any(not isfinite(value) for value in coefficients)
            or any(not isfinite(value) for value in loadings)):
        raise ValueError("proRata exercise payoff requires finite bond coefficients and positive settlement value")
    return _ProRataPricingTerms(expiry, loadings, coefficients, constant,
                                inst.quote.payer)


def _alpha_zeta(expiry: float, alpha_times: tuple[float, ...],
                alpha_values: tuple[float, ...]) -> float:
    """Use the same ordered piecewise integral as ``LGM1F.zeta``."""
    edges = sorted({0.0, expiry,
        *(knot for knot in alpha_times if 0 < knot < expiry)})
    total = 0.0
    for left, right in zip(edges, edges[1:]):
        if right <= left:
            continue
        bucket = bisect_right(alpha_times, left)
        total += alpha_values[bucket] ** 2 * (right - left)
    return total


def _exercise_objective(
    terms: _ProRataPricingTerms, zeta: float,
) -> Callable[[float], float]:
    # Only the state changes during the root search. Keep multiplication
    # and summation in their original order, including mixed-sign coupons.
    terms_at_zeta = tuple((c, -h, 0.5 * h * h * zeta)
                          for c, h in zip(terms.coefficients, terms.loadings))
    constant = terms.constant

    def signed_swap(state: float) -> float:
        return sum(c * exp(negative_h * state - drift)
                   for c, negative_h, drift in terms_at_zeta) - constant

    return signed_swap


def _exercise_boundary(terms: _ProRataPricingTerms, zeta: float) -> float:
    coefficients, loadings, constant = terms.coefficients, terms.loadings, terms.constant
    signed_swap = _exercise_objective(terms, zeta)

    def value_and_derivative(state: float) -> tuple[float, float]:
        total = derivative = 0.0
        for coefficient, loading in zip(coefficients, loadings):
            term = coefficient * exp(
                -loading * state - 0.5 * loading * loading * zeta)
            total += term
            derivative -= loading * term
        return total - constant, derivative

    # Preserve the established safeguarded-bisection bracket when it works.
    # Mixed-sign multi-curve corrections can violate that global monotonicity
    # assumption, so fall back to ORE's central Brent-search neighbourhood.
    width = max(0.1, 10.0 * sqrt(zeta))
    left, right = -width, width
    f_left, f_right = signed_swap(left), signed_swap(right)
    bracketed = f_left > 0.0 > f_right
    source_bracket = bracketed
    for _ in range(24):
        if bracketed:
            break
        left *= 2.0
        right *= 2.0
        f_left, f_right = signed_swap(left), signed_swap(right)
        bracketed = f_left > 0.0 > f_right
        source_bracket = bracketed
    if not bracketed:
        origin, f_origin = 0.0, signed_swap(0.0)
        if f_origin == 0.0:
            return origin
        bracket = None
        step = 0.01
        for _ in range(20):
            candidates = ((-step, signed_swap(-step)), (step, signed_swap(step)))
            crossings = [(x, value) for x, value in candidates
                         if (value > 0) != (f_origin > 0) or value == 0.0]
            if crossings:
                bracket = (crossings[0] if len(crossings) == 1 else
                           min(crossings, key=lambda item: abs(item[0])))
                break
            step *= 2.0
        if bracket is None:
            raise ArithmeticError("proRata exercise boundary is unbracketed")
        if bracket[0] < 0.0:
            left, right, f_left, f_right = bracket[0], origin, bracket[1], f_origin
        else:
            left, right, f_left, f_right = origin, bracket[0], f_origin, bracket[1]

    # Positive bond coefficients and loadings guarantee a monotone decreasing
    # exercise function. Use safeguarded Newton only in that provable case;
    # mixed-sign or unusual terms retain the original bisection root choice.
    monotone = (all(c >= 0.0 and h >= 0.0 for c, h in zip(coefficients, loadings))
                and any(c > 0.0 and h > 0.0
                        for c, h in zip(coefficients, loadings)))
    if monotone:
        state = 0.5 * (left + right)
        for _ in range(12):
            value, derivative = value_and_derivative(state)
            if value == 0.0:
                return state
            if (value > 0) == (f_left > 0):
                left = state
                f_left = value
            else:
                right = state
                f_right = value
            if not isfinite(derivative) or derivative >= 0.0:
                break
            candidate = state - value / derivative
            if not isfinite(candidate) or not left < candidate < right:
                candidate = 0.5 * (left + right)
            if candidate == state:
                break
            state = candidate

    # Refine to floating-point adjacency, using the exact sign choices from
    # the fixed-step reference solver. No price or volatility tolerance is
    # introduced by the accelerated root solve.
    for _ in range(96):
        middle = 0.5 * (left + right)
        f_middle = signed_swap(middle)
        if source_bracket:
            if f_middle > 0.0:
                left = middle
            else:
                right = middle
        elif (f_middle > 0) == (f_left > 0):
            left = middle
            f_left = f_middle
        else:
            right = middle
            f_right = f_middle
    return 0.5 * (left + right)


def _price_from_terms(
    terms: _ProRataPricingTerms, zeta: float, *,
    exercise_boundary: Callable[[Callable[[float], float]], float] | None = None,
) -> float:
    coefficients, loadings, constant = terms.coefficients, terms.loadings, terms.constant
    if zeta <= 1e-24:
        sign = -1.0 if terms.payer else 1.0
        return max(sign * (sum(coefficients) - constant), 0.0)
    if exercise_boundary is None:
        root = _exercise_boundary(terms, zeta)
    else:
        root = exercise_boundary(_exercise_objective(terms, zeta))
    scale = sqrt(zeta)
    if terms.payer:
        price = (constant * _normal_cdf(-root / scale)
                 - sum(c * _normal_cdf(-(root + h * zeta) / scale)
                       for c, h in zip(coefficients, loadings)))
    else:
        price = (sum(c * _normal_cdf((root + h * zeta) / scale)
                     for c, h in zip(coefficients, loadings))
                 - constant * _normal_cdf(root / scale))
    if not isfinite(price) or price < -1e-12:
        raise ArithmeticError("invalid proRata swaption price")
    return max(price, 0.0)


def _discount(curve, day: date) -> float:
    value = float(curve.discount_date(day))
    if not isfinite(value) or value <= 0:
        raise ValueError("proRata source discount must be finite and positive")
    return value


def compile_pro_rata_cashflows(inst: SwaptionInstrument, discount_curve,
                               projection_curve) -> ProRataCashflows:
    """Compile the ORE pro-rata floating-spread adjustment into fixed bonds.

    The coupon amount uses the explicitly resolved index period and coupon
    accrual ratio. Spread corrections are assigned to adjacent fixed coupons
    by ``(float-coupon index + 1) / float-to-fixed ratio``, as in QuantExt.
    """
    if (not isinstance(inst, SwaptionInstrument)
            or inst.source_curve_digest != source_curve_digest(discount_curve)
            or inst.projection_curve_digest != source_curve_digest(projection_curve)
            or inst.asof != discount_curve.reference_date
            or inst.asof != projection_curve.reference_date):
        raise ValueError("proRata instrument and both dated source curves must match")
    if (any(abs(_discount(discount_curve, day) - value) > 1e-13
            for day, value in zip(inst.curve_dates, inst.curve_discounts))
            or any(abs(_discount(projection_curve, day) - value) > 1e-13
                   for day, value in zip(inst.curve_dates, inst.projection_discounts))):
        raise ValueError("dated source curves differ from the resolved proRata instrument")
    fixed_count = len(inst.schedule.payment_dates)
    floating = inst.floating_schedule
    if fixed_count <= 0 or not floating:
        raise ValueError("proRata mapping requires nonempty fixed and floating schedules")
    ratio_real = len(floating) / fixed_count
    ratio = int(ratio_real + 0.5)
    if ratio < 1:
        raise ValueError("proRata floating payment frequency must be at least fixed frequency")
    # QuantExt AnalyticLgmSwaptionEngine rounds the ratio and walks only
    # the available floating coupons, allowing an incomplete final group
    # on exact-date coterminal calibration helpers. Unrepresented excess
    # coupons still fail closed rather than losing their spread correction.
    if len(floating) > ratio * fixed_count:
        raise ValueError("proRata rounded frequency would leave floating coupons unrepresented")

    settlement = _discount(discount_curve, floating[0].accrual_start)
    fixed_dfs = tuple(_discount(discount_curve, day) for day in inst.schedule.payment_dates)
    corrections = [0.0] * fixed_count
    settlement_correction = 0.0
    index = 0
    for j in range(fixed_count):
        previous = current = 0.0
        for rr in range(ratio):
            if index >= len(floating):
                break
            coupon = floating[index]
            index += 1
            amount = projected_coupon_amount(coupon, projection_curve)
            flat = (_discount(discount_curve, coupon.accrual_start)
                    / _discount(discount_curve, coupon.accrual_end) - 1.0)
            correction = (amount - flat) * _discount(discount_curve, coupon.payment_date)
            next_weight = (rr + 1.0) / ratio
            previous += (1.0 - next_weight) * correction
            current += next_weight * correction
        if j:
            corrections[j - 1] += previous / fixed_dfs[j - 1]
        else:
            settlement_correction += previous / settlement
        corrections[j] += current / fixed_dfs[j]
    if not all(isfinite(value) for value in (*fixed_dfs, *corrections, settlement_correction)):
        raise ArithmeticError("proRata cashflow reduction is nonfinite")
    return ProRataCashflows(settlement, fixed_dfs, tuple(corrections),
                            settlement_correction, ratio)


def price_pro_rata_swaption(inst: SwaptionInstrument, cashflows: ProRataCashflows,
                            alpha_times: tuple[float, ...], alpha_values: tuple[float, ...],
                            *, model_clock: str, kappa: float) -> float:
    """Price the compiled one-factor Gaussian bond payoff at physical exercise."""
    if model_clock not in {"ACT/360", "ACT/365F"}:
        raise ValueError("unsupported explicit proRata LGM model clock")
    if (not isfinite(kappa) or kappa < 0 or len(alpha_values) != len(alpha_times) + 1
            or any(not isfinite(value) or value < 0 for value in alpha_values)
            or any(not isfinite(value) or value <= 0 for value in alpha_times)
            or any(b <= a for a, b in zip(alpha_times, alpha_times[1:]))):
        raise ValueError("invalid explicit proRata LGM reversion or alpha grid")
    if (len(cashflows.fixed_discounts) != len(inst.schedule.payment_dates)
            or len(cashflows.fixed_amount_corrections) != len(inst.schedule.payment_dates)):
        raise ValueError("proRata cashflows differ from the resolved fixed schedule")
    terms = _compile_pricing_terms(inst, cashflows,
        model_clock=model_clock, kappa=kappa)
    return _price_from_terms(terms,
        _alpha_zeta(terms.expiry, tuple(alpha_times), tuple(alpha_values)))


def _normal_cdf(value: float) -> float:
    return 0.5 * erfc(-value / sqrt(2.0))


__all__ = [
    "ProRataCashflows", "compile_pro_rata_cashflows", "price_pro_rata_swaption",
]
