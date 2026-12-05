"""Domestic-measure Gaussian EURGBP FX fit to pinned MinimalSetup Black premiums."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import erf, exp, isfinite, log, sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from ingot.calibration.minimal_setup.lgm_fit import MinimalSetupIngotFit
from ingot.calibration.minimal_setup.gbp import MinimalGbpIngotFit, MinimalGbpSwaptionBasket
from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.market.minimal_setup import MinimalSetupActualCurveBasket
from ingot.market.minimal_setup_fx_vol import MinimalFxTarget, MinimalFxVolClosure
from ingot.simulation.domestic_transition import DomesticGaussianSpec, domestic_transition
from ingot.simulation.lgm import LGMParams


@dataclass(frozen=True, slots=True)
class MinimalFxGaussianFit:
    expiry_times: tuple[float, ...]
    sigma_times: tuple[float, ...]
    sigma_values: tuple[float, ...]
    model_prices: tuple[float, ...]
    price_residuals: tuple[float, ...]
    integrated_variances: tuple[float, ...]
    domestic_discount_errors: tuple[float, ...]
    converted_forward_errors: tuple[float, ...]
    correlation: tuple[tuple[float, ...], ...]
    domestic_calibration_digest: str
    foreign_calibration_digest: str
    model_clock: str = "ACT/365F"
    tail_policy: str = "flat sigma beyond final quoted expiry"
    scope: str = "INGOT domestic-bank-account Gaussian fit; ORE CrossCcyLGM parity unclaimed"


def _parameters(result) -> LGMParams:
    if not result.success or result.status != "converged":
        raise ValueError("both rate LGM calibrations must be successful")
    return LGMParams(result.alpha_times, result.alpha_values, (), (result.kappa,),
        model_reference_date=result.model_reference_date,
        model_day_counter=result.model_day_counter,
        provenance=f"minimal-fx-rate-fit:{result.calibration_digest}")


def _normal(x: float) -> float:
    return .5 * (1.0 + erf(x / sqrt(2.0)))


def gaussian_fx_option_price(spec: DomesticGaussianSpec, expiry: float, spot: float,
                             strike: float, *, call: bool = True) -> tuple[float, float, float, float]:
    """Return domestic PV, integrated log variance, discount and FX forward.

    The discounted Gaussian payoff is evaluated by exponential tilting of
    (-Jd, Jd-Jf+ZX). This preserves stochastic discount/FX correlation.
    """
    if not all(isfinite(x) and x > 0 for x in (expiry, spot, strike)):
        raise ValueError("positive finite expiry, spot and strike required")
    moments = domestic_transition(spec, 0., expiry, 0., 0.)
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
        price = discount * signed * (forward * _normal(signed * d1)
                                      - strike * _normal(signed * d2))
    if not all(isfinite(x) for x in (price, variance, discount, forward)) or price < -1e-12:
        raise ArithmeticError("non-finite Gaussian FX option result")
    return max(price, 0.), variance, discount, forward


def _source_correlation(source_input: str | Path) -> tuple[tuple[float, ...], ...]:
    path = Path(source_input) / "simulation.xml"
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular pinned simulation.xml required")
    root = ET.fromstring(path.read_bytes())
    node = root.find("./CrossAssetModel/InstantaneousCorrelations")
    if node is None:
        raise ValueError("MinimalSetup instantaneous correlations missing")
    selected = {}
    factors = ("IR:EUR", "IR:GBP", "FX:GBPEUR")
    for row in node.findall("Correlation"):
        pair = (row.attrib.get("factor1"), row.attrib.get("factor2"))
        if pair[0] in factors and pair[1] in factors:
            if pair in selected or len(row.attrib) != 2:
                raise ValueError("duplicate or unsupported FX correlation declaration")
            selected[pair] = float((row.text or "").strip())
    if (selected != {("IR:EUR", "IR:GBP"): .3,
                     ("IR:EUR", "FX:GBPEUR"): 0.,
                     ("IR:GBP", "FX:GBPEUR"): 0.}):
        raise ValueError("selected EURGBP Gaussian correlations differ from pinned source")
    return ((1., .3, 0.), (.3, 1., 0.), (0., 0., 1.))


def bootstrap_gaussian_fx_sigmas(
    targets: tuple[MinimalFxTarget, ...], asof: date,
    domestic_params: LGMParams, foreign_params: LGMParams,
    domestic_curve, foreign_curve, correlation: tuple[tuple[float, ...], ...],
    *, max_sigma: float, bracket_steps: int = 48,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[tuple[float, float, float, float], ...]]:
    """Bootstrap positive sigma buckets at dated expiries and reprice them."""
    if not targets or not isfinite(max_sigma) or max_sigma <= 0 or bracket_steps < 24:
        raise ValueError("nonempty FX targets, positive sigma bound and at least 24 steps required")
    for target in targets:
        fields = (target.gbpeur_spot, target.strike_atmf, target.target_eur_per_gbp,
                  target.date_forward, target.helper_forward, target.quoted_vol,
                  target.eur_time, target.independent_eur_per_gbp,
                  target.residual_eur_per_gbp)
        if (not all(isfinite(value) for value in fields)
                or any(value <= 0 for value in fields[:2])
                or target.target_eur_per_gbp < 0
                or any(value <= 0 for value in (target.date_forward,
                    target.helper_forward, target.quoted_vol, target.eur_time))
                or target.independent_eur_per_gbp < 0):
            raise ValueError(f"FX target {target.tenor} has nonfinite or invalid market inputs")
    times = tuple((target.expiry - asof).days / 365. for target in targets)
    if any(t <= 0 for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("FX target model expiry times must increase")
    sigmas: list[float] = []
    for i, target in enumerate(targets):
        def evaluate(value: float) -> float:
            spec = DomesticGaussianSpec(domestic_params, foreign_params,
                domestic_curve, foreign_curve,
                times[:i], tuple(sigmas + [value]), correlation)
            return gaussian_fx_option_price(spec, times[i], target.gbpeur_spot,
                target.strike_atmf)[0]
        lo, hi = 0., max_sigma
        low_price, high_price = evaluate(lo), evaluate(hi)
        if not all(isfinite(value) for value in (low_price, high_price)):
            raise ArithmeticError(f"nonfinite FX model price at {target.tenor}")
        if low_price - target.target_eur_per_gbp > 1e-10 or high_price - target.target_eur_per_gbp < -1e-10:
            raise ValueError(f"FX sigma root unbracketed at {target.tenor}")
        for _ in range(bracket_steps):
            mid = (lo + hi) / 2.
            mid_price = evaluate(mid)
            if not isfinite(mid_price):
                raise ArithmeticError(f"nonfinite FX model price at {target.tenor}")
            if mid_price < target.target_eur_per_gbp:
                lo = mid
            else:
                hi = mid
        sigmas.append((lo + hi) / 2.)
    if any(not isfinite(sigma) or sigma < 0 for sigma in sigmas):
        raise ArithmeticError("nonfinite or negative calibrated FX sigma")
    spec = DomesticGaussianSpec(domestic_params, foreign_params,
        domestic_curve, foreign_curve, times[:-1], tuple(sigmas), correlation)
    priced = tuple(gaussian_fx_option_price(spec, time, target.gbpeur_spot,
        target.strike_atmf) for time, target in zip(times, targets))
    if any(not all(isfinite(value) for value in row) for row in priced):
        raise ArithmeticError("nonfinite calibrated FX price or diagnostic")
    return times, tuple(sigmas), priced


def fit_minimal_eurgbp_fx_sigma(
    fx_targets: MinimalFxVolClosure, eur_actual: MinimalSetupActualCurveBasket,
    gbp_basket: MinimalGbpSwaptionBasket, eur_fit: MinimalSetupIngotFit,
    gbp_fit: MinimalGbpIngotFit, *, simulation_input: str | Path,
    max_sigma: float, bracket_steps: int = 48,
) -> MinimalFxGaussianFit:
    """Fit six priced FX options conditional on separately calibrated rates.

    One sigma is fitted over each interval ending at a quoted expiry; the
    final sigma is flat beyond 10Y. ORE's FxBsBuilder also replaces the
    declared input grid with option-expiry buckets when bootstrapping, but
    uses its own domestic curve time mapping.
    """
    if (not isinstance(fx_targets, MinimalFxVolClosure)
            or not isinstance(eur_actual, MinimalSetupActualCurveBasket)
            or not isinstance(gbp_basket, MinimalGbpSwaptionBasket)
            or not isinstance(eur_fit, MinimalSetupIngotFit)
            or not isinstance(gbp_fit, MinimalGbpIngotFit)):
        raise TypeError("source-backed FX, EUR and GBP rate calibration inputs required")
    if not isfinite(max_sigma) or max_sigma <= 0 or bracket_steps < 24:
        raise ValueError("positive finite sigma bound and at least 24 bracket steps required")
    asof = fx_targets.asof
    er, gr = eur_fit.result, gbp_fit.result
    fx_hashes = dict(fx_targets.source_hashes)
    if (any(fx_hashes.get(name) != digest for name, digest in eur_actual.closure.source_hashes)
            or fx_hashes.get("gbp_pin_ore.xml") != dict(gbp_basket.source_hashes).get("ore.xml")):
        raise ValueError("FX target and rate market source hashes differ")
    if (asof != eur_actual.closure.snapshot.asof or asof != gbp_basket.instruments[0].asof
            or fx_targets.calibration_pair != "GBPEUR" or len(fx_targets.targets) != 6
            or er.model_reference_date != asof or gr.model_reference_date != asof
            or er.model_day_counter != "ACT/365F" or gr.model_day_counter != "ACT/365F"
            or er.source_curve_digest != source_curve_digest(eur_actual.discount)
            or gr.source_curve_digest != source_curve_digest(gbp_basket.discount_curve)
            or er.projection_curve_digest != source_curve_digest(eur_actual.projection)
            or gr.projection_curve_digest != source_curve_digest(gbp_basket.projection_curve)):
        raise ValueError("FX target/rate calibration clock or source curves differ")
    if eur_actual.discount.reference_date != gbp_basket.discount_curve.reference_date:
        raise ValueError("EUR and GBP model reference dates differ")
    # The target builder pins the source simulation XML hash. Verify the
    # correlation source read here is that same source, not another config.
    source = Path(simulation_input) / "simulation.xml"
    from hashlib import sha256
    if sha256(source.read_bytes()).hexdigest() != dict(fx_targets.source_hashes).get("simulation.xml"):
        raise ValueError("FX correlation simulation source differs from target source")
    correlation = _source_correlation(simulation_input)
    eur_params, gbp_params = _parameters(er), _parameters(gr)
    times, sigmas, priced = bootstrap_gaussian_fx_sigmas(
        fx_targets.targets, asof, eur_params, gbp_params,
        eur_actual.discount, gbp_basket.discount_curve, correlation,
        max_sigma=max_sigma, bracket_steps=bracket_steps)
    prices = tuple(row[0] for row in priced)
    residuals = tuple(price - target.target_eur_per_gbp
        for price, target in zip(prices, fx_targets.targets))
    discount_errors = tuple(row[2] - eur_actual.discount.discount(time)
        for row, time in zip(priced, times))
    forward_errors = tuple(row[3] - target.date_forward
        for row, target in zip(priced, fx_targets.targets))
    if (not all(isfinite(x) for x in (*sigmas, *prices, *residuals,
                                    *discount_errors, *forward_errors,
                                    *(row[1] for row in priced)))
            or max(abs(x) for x in residuals) > 1e-8
            or max(abs(x) for x in discount_errors) > 1e-10
            or max(abs(x) for x in forward_errors) > 1e-10):
        raise ArithmeticError("FX target, domestic discount, or converted forward fails reprice")
    return MinimalFxGaussianFit(times, times[:-1], sigmas, prices,
        residuals, tuple(row[1] for row in priced), discount_errors, forward_errors,
        correlation, er.calibration_digest, gr.calibration_digest)


MinimalFxGaussianFit.__module__ = "ingot.calibration.minimal_setup_fx_fit"
for _function in (gaussian_fx_option_price, bootstrap_gaussian_fx_sigmas, fit_minimal_eurgbp_fx_sigma):
    _function.__module__ = "ingot.calibration.minimal_setup_fx_fit"
