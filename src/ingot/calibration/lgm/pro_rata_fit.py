"""Source-configured proRata alpha bootstrap over resolved swaption helpers."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping

from ingot.calibration.lgm.pro_rata import (
    _alpha_zeta, _compile_pricing_terms, _price_from_terms,
    compile_pro_rata_cashflows,
)
from ingot.calibration.lgm.swaption import DateDiscountCurve, source_curve_digest
from ingot.calibration.lgm.types import SwaptionInstrument
from ingot.scenario_identity import canonical_day_counter


@dataclass(frozen=True, slots=True)
class ProRataFitResult:
    alpha_times: tuple[float, ...]
    alpha_values: tuple[float, ...]
    market_prices: tuple[float, ...]
    model_prices: tuple[float, ...]
    price_residuals: tuple[float, ...]
    model_clock: str
    kappa: float


def fit_pro_rata_lgm(
    instruments: tuple[SwaptionInstrument, ...],
    discount_curve: DateDiscountCurve,
    projection_curve: DateDiscountCurve | None = None,
    *,
    model_clock: str,
    kappa: float,
    max_alpha: float,
    bracket_steps: int,
    projection_curves: Mapping[str, DateDiscountCurve] | None = None,
    float_spread_mapping: str = "proRata",
) -> ProRataFitResult:
    """Bootstrap a piecewise alpha schedule from the configured mapping."""
    instruments = tuple(instruments)
    if (not isinstance(float_spread_mapping, str)
            or float_spread_mapping.strip().casefold() != "prorata"):
        raise ValueError(f"unsupported source FloatSpreadMapping {float_spread_mapping!r}")
    if projection_curve is not None and projection_curves is not None:
        raise ValueError("supply one projection curve or per-instrument projection curves")
    if (not instruments or not isfinite(max_alpha) or max_alpha <= 0
            or isinstance(bracket_steps, bool) or not isinstance(bracket_steps, int)
            or bracket_steps < 24):
        raise ValueError("proRata calibration requires instruments and positive solver bounds")
    if len({inst.quote.quote_id for inst in instruments}) != len(instruments):
        raise ValueError("proRata calibration quote identities must be unique")
    if len({inst.asof for inst in instruments}) != 1:
        raise ValueError("proRata calibration instruments require one valuation date")
    projection_for = _projection_resolver(
        instruments, discount_curve, projection_curve, projection_curves,
    )
    if any(b.quote.expiry <= a.quote.expiry for a, b in zip(instruments, instruments[1:])):
        raise ValueError("proRata calibration expiries must increase")
    cashflows = tuple(
        compile_pro_rata_cashflows(inst, discount_curve, projection_for(inst))
        for inst in instruments
    )
    clock_days = 360.0 if model_clock == "ACT/360" else 365.0 if model_clock == "ACT/365F" else None
    if clock_days is None:
        raise ValueError("unsupported explicit proRata model clock")
    times = tuple((inst.quote.expiry - inst.asof).days / clock_days for inst in instruments)
    if any(time <= 0 for time in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("proRata expiry times must be positive and unique")
    terms = tuple(
        _compile_pricing_terms(inst, flow, model_clock=model_clock, kappa=kappa)
        for inst, flow in zip(instruments, cashflows, strict=True)
    )
    values: list[float] = []
    for index, (inst, compiled) in enumerate(zip(instruments, terms, strict=True)):
        def price(alpha: float) -> float:
            alpha_values = tuple(values + [alpha])
            return _price_from_terms(
                compiled, _alpha_zeta(compiled.expiry, times[:index], alpha_values),
            )

        low = price(0.0)
        if low > inst.target_price + 1e-10:
            raise ValueError(f"proRata alpha root is unbracketed at {inst.quote.quote_id}")
        left, right = 0.0, max_alpha
        try:
            high = price(right)
        except (ArithmeticError, FloatingPointError, OverflowError, ValueError):
            high = None
        if high is None or high < inst.target_price - 1e-10:
            previous_alpha = 0.0
            candidate_alpha = min(max_alpha, max(1e-6, max_alpha / 1024.0))
            bracket_found = False
            for _ in range(24):
                try:
                    candidate_price = price(candidate_alpha)
                except (ArithmeticError, FloatingPointError, OverflowError, ValueError):
                    break
                if candidate_price >= inst.target_price - 1e-10:
                    left, right = previous_alpha, candidate_alpha
                    bracket_found = True
                    break
                previous_alpha = candidate_alpha
                if candidate_alpha >= max_alpha:
                    break
                candidate_alpha = min(max_alpha, candidate_alpha * 2.0)
            if not bracket_found:
                raise ValueError(f"proRata alpha root is unbracketed at {inst.quote.quote_id}")
        for _ in range(bracket_steps):
            middle = 0.5 * (left + right)
            if price(middle) < inst.target_price:
                left = middle
            else:
                right = middle
        values.append(0.5 * (left + right))

    alpha_times = times[:-1]
    prices = tuple(
        _price_from_terms(compiled, _alpha_zeta(compiled.expiry, alpha_times, tuple(values)))
        for compiled in terms
    )
    targets = tuple(inst.target_price for inst in instruments)
    residuals = tuple(model - target for model, target in zip(prices, targets, strict=True))
    if (not all(isfinite(value) for value in (*values, *prices, *residuals))
            or max(map(abs, residuals)) > 1e-8):
        raise ArithmeticError("proRata calibration price residual exceeds 1e-8")
    return ProRataFitResult(alpha_times, tuple(values), targets, prices, residuals,
                            model_clock, kappa)


def _projection_resolver(
    instruments: tuple[SwaptionInstrument, ...],
    discount_curve: DateDiscountCurve,
    projection_curve: DateDiscountCurve | None,
    projection_curves: Mapping[str, DateDiscountCurve] | None,
):
    if projection_curves is None:
        if projection_curve is None:
            raise ValueError("proRata calibration requires selected projection curves")
        return lambda _instrument: projection_curve

    curves = dict(projection_curves)
    if (not curves
            or any(not isinstance(key, str) or len(key) != 64 for key in curves)
            or any(source_curve_digest(curve) != key for key, curve in curves.items())):
        raise ValueError("per-instrument projections require a nonempty digest-keyed mapping")
    required = {inst.projection_curve_digest for inst in instruments}
    if None in required or required != set(curves):
        raise ValueError("per-instrument projections must cover exactly the resolved helper curves")
    asof = instruments[0].asof
    if any(curve.reference_date != asof
           or canonical_day_counter(curve.day_counter)
                != canonical_day_counter(discount_curve.day_counter)
           for curve in curves.values()):
        raise ValueError("per-instrument projections must share the basket date and model clock")
    return lambda instrument: curves[instrument.projection_curve_digest]


__all__ = ["ProRataFitResult", "fit_pro_rata_lgm"]
