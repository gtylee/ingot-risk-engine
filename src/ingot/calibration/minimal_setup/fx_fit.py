"""Generic domestic-measure Gaussian FX option calibration kernels."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import erf, exp, isfinite, log, sqrt

import numpy as np

from ingot.calibration.lgm.swaption import DateDiscountCurve, source_curve_digest
from ingot.conventions.daycounts import year_fraction
from ingot.scenario_identity import canonical_day_counter
from ingot.simulation.domestic_transition import (
    DomesticGaussianSpec, GaussianRateIntegralMemo, domestic_transition,
)
from ingot.simulation.lgm import LGMParams


@dataclass(frozen=True, slots=True)
class FxOptionMarketTarget:
    """Explicit market premium for a dated FX option in domestic currency."""

    expiry: date
    spot: float
    strike: float
    target_price: float
    quote_id: str
    expected_forward: float | None = None
    call: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.expiry, date) or not isinstance(self.quote_id, str) or not self.quote_id.strip():
            raise ValueError("FX target needs an expiry date and quote identifier")
        if (not all(isfinite(value) for value in (self.spot, self.strike, self.target_price))
                or self.spot <= 0 or self.strike <= 0 or self.target_price < 0):
            raise ValueError("FX spot, strike and target premium must be finite and valid")
        if self.expected_forward is not None and (
            not isfinite(self.expected_forward) or self.expected_forward <= 0
        ):
            raise ValueError("expected FX forward must be finite and positive")
        if not isinstance(self.call, bool):
            raise ValueError("FX option direction must be explicit")


@dataclass(frozen=True, slots=True)
class FxCalibrationInput:
    asof: date
    model_day_counter: str
    targets: tuple[FxOptionMarketTarget, ...]
    correlation: tuple[tuple[float, ...], ...]
    source_hashes: tuple[tuple[str, str], ...] = ()
    curve_digests: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if (not isinstance(self.asof, date) or not self.targets
                or any(not isinstance(target, FxOptionMarketTarget) for target in self.targets)):
            raise ValueError("FX calibration needs an asof date and non-empty resolved targets")
        clock = canonical_day_counter(self.model_day_counter)
        if clock not in {"ACT/360", "ACT/365F"}:
            raise ValueError("unsupported FX calibration model clock")
        object.__setattr__(self, "model_day_counter", clock)
        times = tuple(year_fraction(clock, self.asof, x.expiry)
                      for x in self.targets)
        if any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("FX market target expiries must increase")
        if len({target.quote_id for target in self.targets}) != len(self.targets):
            raise ValueError("FX target identifiers must be unique")
        names = [name for name, _ in self.source_hashes]
        if len(names) != len(set(names)):
            raise ValueError("FX source hash names must be unique")
        if any(len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
               for _, digest in self.source_hashes):
            raise ValueError("FX source provenance values must be SHA-256 digests")
        curve_names = [name for name, _ in self.curve_digests]
        if len(curve_names) != len(set(curve_names)) or set(curve_names) - {"domestic", "foreign"}:
            raise ValueError("FX curve digests must uniquely identify domestic and foreign inputs")
        if any(len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
               for _, digest in self.curve_digests):
            raise ValueError("FX curve provenance values must be SHA-256 digests")


@dataclass(frozen=True, slots=True)
class GaussianFxCalibrationFit:
    expiry_times: tuple[float, ...]
    sigma_times: tuple[float, ...]
    sigma_values: tuple[float, ...]
    model_prices: tuple[float, ...]
    price_residuals: tuple[float, ...]
    integrated_variances: tuple[float, ...]
    discount_errors: tuple[float, ...]
    forward_errors: tuple[float, ...]
    correlation: tuple[tuple[float, ...], ...]
    source_hashes: tuple[tuple[str, str], ...]
    curve_digests: tuple[tuple[str, str], ...]
    model_day_counter: str
    tail_policy: str = "flat sigma beyond final quoted expiry"
    scope: str = "domestic-bank-account Gaussian FX fit"


def _normal(x: float) -> float:
    return .5 * (1.0 + erf(x / sqrt(2.0)))


def gaussian_fx_option_price(
    spec: DomesticGaussianSpec,
    expiry: float,
    spot: float,
    strike: float,
    *,
    call: bool = True,
    integral_memo: GaussianRateIntegralMemo | None = None,
) -> tuple[float, float, float, float]:
    """Return domestic PV, integrated log variance, discount and FX forward."""
    if not all(isfinite(x) and x > 0 for x in (expiry, spot, strike)):
        raise ValueError("positive finite expiry, spot and strike required")
    moments = domestic_transition(spec, 0., expiry, 0., 0., integral_memo=integral_memo)
    mean = np.asarray(moments.mean)
    cov = np.asarray(moments.covariance)
    discount_weights = np.array((0., 0., -1., 0., 0.))
    fx_weights = np.array((0., 0., 1., -1., 1.))
    variance = float(fx_weights @ cov @ fx_weights)
    if variance < -1e-12 or not isfinite(variance):
        raise ValueError("FX log covariance is invalid")
    variance = max(variance, 0.)
    log_discount = float(discount_weights @ mean + .5 * discount_weights @ cov @ discount_weights)
    compound = discount_weights + fx_weights
    log_converted = (log(spot) - .5 * cov[4, 4] + float(compound @ mean)
                     + .5 * float(compound @ cov @ compound))
    discount = exp(log_discount)
    forward = exp(log_converted - log_discount)
    std = sqrt(variance)
    signed = 1. if call else -1.
    if std <= 1e-14:
        price = discount * max(signed * (forward - strike), 0.)
    else:
        d1 = (log(forward / strike) + .5 * variance) / std
        d2 = d1 - std
        price = discount * signed * (
            forward * _normal(signed * d1) - strike * _normal(signed * d2)
        )
    if not all(isfinite(x) for x in (price, variance, discount, forward)) or price < -1e-12:
        raise ArithmeticError("non-finite Gaussian FX option result")
    return max(price, 0.), variance, discount, forward


def bootstrap_gaussian_fx_sigmas(
    targets: tuple[FxOptionMarketTarget, ...],
    asof: date,
    model_day_counter: str,
    domestic_params: LGMParams,
    foreign_params: LGMParams,
    domestic_curve: DateDiscountCurve,
    foreign_curve: DateDiscountCurve,
    correlation: tuple[tuple[float, ...], ...],
    *,
    max_sigma: float,
    bracket_steps: int = 48,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[tuple[float, float, float, float], ...]]:
    """Bootstrap positive FX sigma buckets at explicit dated option expiries."""
    if (not targets or any(not isinstance(x, FxOptionMarketTarget) for x in targets)
            or not isfinite(max_sigma) or max_sigma <= 0
            or isinstance(bracket_steps, bool) or not isinstance(bracket_steps, int)
            or bracket_steps < 24):
        raise ValueError("non-empty targets, positive sigma bound and at least 24 steps required")
    times = tuple(year_fraction(model_day_counter, asof, target.expiry) for target in targets)
    if any(t <= 0 for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("FX target model expiry times must increase")
    integral_memo = GaussianRateIntegralMemo()
    sigmas: list[float] = []
    for i, target in enumerate(targets):
        def evaluate(value: float) -> float:
            spec = DomesticGaussianSpec(
                domestic_params, foreign_params, domestic_curve, foreign_curve,
                times[:i], tuple(sigmas + [value]), correlation,
            )
            return gaussian_fx_option_price(
                spec, times[i], target.spot, target.strike, call=target.call,
                integral_memo=integral_memo,
            )[0]

        lo, hi = 0., max_sigma
        low_price, high_price = evaluate(lo), evaluate(hi)
        if not all(isfinite(value) for value in (low_price, high_price)):
            raise ArithmeticError(f"nonfinite FX model price at {target.quote_id}")
        if low_price - target.target_price > 1e-10 or high_price - target.target_price < -1e-10:
            raise ValueError(f"FX sigma root unbracketed at {target.quote_id}")
        for _ in range(bracket_steps):
            mid = (lo + hi) / 2.
            mid_price = evaluate(mid)
            if not isfinite(mid_price):
                raise ArithmeticError(f"nonfinite FX model price at {target.quote_id}")
            if mid_price < target.target_price:
                lo = mid
            else:
                hi = mid
        sigmas.append((lo + hi) / 2.)
    if any(not isfinite(sigma) or sigma < 0 for sigma in sigmas):
        raise ArithmeticError("nonfinite or negative calibrated FX sigma")
    spec = DomesticGaussianSpec(
        domestic_params, foreign_params, domestic_curve, foreign_curve,
        times[:-1], tuple(sigmas), correlation,
    )
    priced = tuple(
        gaussian_fx_option_price(spec, time, target.spot, target.strike, call=target.call,
                                 integral_memo=integral_memo)
        for time, target in zip(times, targets, strict=True)
    )
    if any(not all(isfinite(value) for value in row) for row in priced):
        raise ArithmeticError("nonfinite calibrated FX price or diagnostic")
    return times, tuple(sigmas), priced


def fit_gaussian_fx_calibration(
    inputs: FxCalibrationInput,
    domestic_params: LGMParams,
    foreign_params: LGMParams,
    domestic_curve: DateDiscountCurve,
    foreign_curve: DateDiscountCurve,
    *,
    max_sigma: float,
    bracket_steps: int = 48,
) -> GaussianFxCalibrationFit:
    """Fit a resolved generic FX market basket under domestic measure dynamics."""
    if not isinstance(inputs, FxCalibrationInput):
        raise TypeError("resolved FxCalibrationInput required")
    for params, curve in ((domestic_params, domestic_curve), (foreign_params, foreign_curve)):
        if (params.model_reference_date != inputs.asof
                or params.model_day_counter != inputs.model_day_counter
                or curve.reference_date != inputs.asof
                or curve.day_counter != inputs.model_day_counter):
            raise ValueError("FX rate parameters and curves must match the resolved model clock")
    expected_curves = dict(inputs.curve_digests)
    if ((expected_curves.get("domestic") is not None
         and expected_curves["domestic"] != source_curve_digest(domestic_curve))
            or (expected_curves.get("foreign") is not None
                and expected_curves["foreign"] != source_curve_digest(foreign_curve))):
        raise ValueError("FX input curve provenance differs from resolved rate curves")
    times, sigmas, priced = bootstrap_gaussian_fx_sigmas(
        inputs.targets, inputs.asof, inputs.model_day_counter,
        domestic_params, foreign_params, domestic_curve, foreign_curve,
        inputs.correlation, max_sigma=max_sigma, bracket_steps=bracket_steps,
    )
    prices = tuple(row[0] for row in priced)
    residuals = tuple(price - target.target_price
                      for price, target in zip(prices, inputs.targets, strict=True))
    discount_errors = tuple(row[2] - domestic_curve.discount(time)
                            for row, time in zip(priced, times, strict=True))
    forward_errors = tuple(
        row[3] - target.expected_forward
        for row, target in zip(priced, inputs.targets, strict=True)
        if target.expected_forward is not None
    )
    if (not all(isfinite(x) for x in (*sigmas, *prices, *residuals,
                                     *discount_errors, *forward_errors,
                                     *(row[1] for row in priced)))
            or max(map(abs, residuals)) > 1e-8
            or max(map(abs, discount_errors)) > 1e-10
            or forward_errors and max(map(abs, forward_errors)) > 1e-10):
        raise ArithmeticError("FX target, discount, or forward fails independent reprice")
    return GaussianFxCalibrationFit(
        times, times[:-1], sigmas, prices, residuals,
        tuple(row[1] for row in priced), discount_errors, forward_errors,
        inputs.correlation, inputs.source_hashes, inputs.curve_digests,
        inputs.model_day_counter,
    )


__all__ = [
    "FxCalibrationInput", "FxOptionMarketTarget", "GaussianFxCalibrationFit",
    "bootstrap_gaussian_fx_sigmas", "fit_gaussian_fx_calibration",
    "gaussian_fx_option_price",
]
