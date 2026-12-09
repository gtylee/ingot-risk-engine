"""Native LGM calibration over typed ATM swaption surface targets.

The source surface determines market volatility. The premium convention
determines its target price, and the explicit model clock determines alpha
times. The same resolved coupon and proRata/conditional kernels serve native
and ORE sources; this module does not parse XML or construct an adapter.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
from math import isfinite, sqrt
from typing import Mapping

import QuantLib as ql

from ingot.calibration.lgm.fit import calibrate_lgm
from ingot.calibration.lgm.pro_rata_fit import fit_pro_rata_lgm
from ingot.calibration.lgm.swaption import (
    DateDiscountCurve, normal_vol_from_price, source_curve_digest,
)
from ingot.calibration.lgm.types import LGMCalibrationSpec, SwaptionInstrument
from ingot.calibration.swaption_surface import SwaptionVolRecipe
from ingot.calibration.swaption_targets import (
    SwaptionCalibrationTarget, resolve_helper_geometry, resolve_swaption_instrument,
    surface_target_volatility, surface_target_shift,
)
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.scenario_identity import canonical_day_counter
from ingot.simulation.lgm import LGMParams


@dataclass(frozen=True, slots=True)
class LgmFitRecipe:
    """One explicit native model basket; one discounting measure per fit."""

    model_id: str
    surface: SwaptionVolRecipe
    targets: tuple[SwaptionCalibrationTarget, ...]
    kappa: float
    model_day_count: str
    premium_day_count: str = "ACT/365F"
    float_spread_mapping: str = "proRata"
    max_alpha: float = 0.5
    bracket_steps: int = 60
    quadrature_order: int = 64

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be nonempty")
        if not isinstance(self.surface, SwaptionVolRecipe):
            raise TypeError("LGM fit requires a typed SwaptionVolRecipe")
        targets = tuple(self.targets)
        if (not targets or any(not isinstance(t, SwaptionCalibrationTarget) for t in targets)
                or len({t.target_id for t in targets}) != len(targets)):
            raise ValueError("fit requires unique typed calibration targets")
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "model_id", self.model_id.strip())
        for name in ("model_day_count", "premium_day_count"):
            clock = canonical_day_counter(getattr(self, name))
            if clock not in {"ACT/360", "ACT/365F"}:
                raise ValueError(f"unsupported {name}")
            object.__setattr__(self, name, clock)
        mapping = {"prorata": "proRata", "conditional": "conditional"}.get(
            self.float_spread_mapping.casefold() if isinstance(self.float_spread_mapping, str) else "")
        if mapping is None:
            raise ValueError("LGM mapping must be proRata or conditional")
        if mapping == "conditional" and self.surface.short_index.averaging_method is not None:
            raise ValueError("overnight helper calibration requires proRata")
        object.__setattr__(self, "float_spread_mapping", mapping)
        if (not isfinite(self.kappa) or self.kappa < 0
                or not isfinite(self.max_alpha) or self.max_alpha <= 0
                or type(self.bracket_steps) is not int or self.bracket_steps < 24
                or type(self.quadrature_order) is not int or self.quadrature_order < 32):
            raise ValueError("invalid LGM solver configuration")

    @property
    def surface_id(self) -> str:
        return self.surface.surface_id


@dataclass(frozen=True, slots=True)
class ResolvedSwaptionTarget:
    target_id: str
    instrument: SwaptionInstrument
    surface_expiry: date
    surface_term_years: float
    swap_index_name: str
    discount_curve_id: str
    projection_curve_id: str
    source_volatility: float
    quote_type: str
    source_shift: float = 0.0


@dataclass(frozen=True, slots=True)
class SwaptionFitResidual:
    target: ResolvedSwaptionTarget
    market_price: float
    model_price: float
    price_residual: float
    model_implied_volatility: float | None
    volatility_residual: float | None


@dataclass(frozen=True, slots=True)
class NativeLgmFit:
    """Immutable unit-notional fit receipt, with original source vol units."""

    model_id: str
    surface_id: str
    surface_digest: str
    parameters: LGMParams
    float_spread_mapping: str
    curve_dependencies: tuple[tuple[str, str], ...]
    residuals: tuple[SwaptionFitResidual, ...]
    calibration_digest: str

    @property
    def alpha_times(self) -> tuple[float, ...]:
        return self.parameters.alpha_times

    @property
    def alpha_values(self) -> tuple[float, ...]:
        return self.parameters.alpha_values


def resolve_native_swaption_targets(
    recipe: LgmFitRecipe,
    curves: Mapping[str, DateDiscountCurve],
) -> tuple[ResolvedSwaptionTarget, ...]:
    """Resolve selected surface and curve identities, then compile unit helpers."""
    if not isinstance(recipe, LgmFitRecipe):
        raise TypeError("typed LgmFitRecipe required")
    surface_recipe = recipe.surface
    surface = surface_recipe.build()
    by_name = {item.swap_index_name: item for item in
               (surface_recipe.short_index, surface_recipe.long_index)}
    terms = {key: value.resolved_terms() for key, value in by_name.items()}
    rows = []
    for target in recipe.targets:
        geometry = resolve_helper_geometry(
            asof=surface_recipe.asof, expiry=target.expiry, term=target.term,
            surface=surface, short_name=surface_recipe.short_index.swap_index_name,
            long_name=surface_recipe.long_index.swap_index_name,
            resolve_terms=terms.__getitem__,
        )
        selected = by_name[geometry.swap_index_name]
        try:
            discount = curves[selected.discount_curve_id]
            projection = curves[selected.projection_curve_id]
        except KeyError as exc:
            raise ValueError(f"missing selected calibration curve {exc.args[0]!r}") from exc
        if discount.reference_date != surface_recipe.asof or projection.reference_date != surface_recipe.asof:
            raise ValueError("surface and selected curves must share asof")
        vol = surface_target_volatility(surface, geometry, term=target.term)
        shift = surface_target_shift(surface, geometry, term=target.term)
        with source_curve_ql_state(surface_recipe.asof, at_par_coupons=selected.coupon_projection == "at_par"):
            instrument = resolve_swaption_instrument(
                target=replace(target, strike=None), coordinates=geometry, selected=selected,
                surface_calendar=surface_recipe.calendar, source_volatility=vol,
                quote_type=surface_recipe.quote_type, asof=surface_recipe.asof,
                source_shift=shift,
                model_day_count=recipe.model_day_count, premium_day_count=recipe.premium_day_count,
                discount_curve=discount, projection_curve=projection,
                quote_provenance=f"native-swaption:{surface_recipe.surface_id}:{surface_recipe.source_digest}",
            )
        if target.strike is not None and abs(target.strike - instrument.forward) > 1e-12:
            raise ValueError("ATM surface cannot supply an off-ATM strike volatility")
        rows.append(ResolvedSwaptionTarget(
            target.target_id, instrument, geometry.surface_expiry.to_date(),
            geometry.surface_term_years, geometry.swap_index_name, selected.discount_curve_id,
            selected.projection_curve_id, vol, surface_recipe.quote_type, shift,
        ))
    result = tuple(sorted(rows, key=lambda row: row.instrument.quote.expiry))
    if len({row.instrument.quote.expiry for row in result}) != len(result):
        raise ValueError("piecewise alpha fit requires unique resolved helper expiries")
    return result


def _original_implied_volatility(row: ResolvedSwaptionTarget, price: float) -> float | None:
    inst = row.instrument
    # Prices at or below intrinsic do not identify a positive volatility.
    # Do not invent a vol residual in that degenerate limit.
    strike, forward = inst.quote.strike, inst.forward
    intrinsic = inst.annuity * max((forward - strike) if inst.quote.payer else (strike - forward), 0.0)
    if price <= intrinsic:
        return None
    if row.quote_type == "Normal":
        return normal_vol_from_price(price, forward, strike,
                                     inst.quote_expiry_time, inst.annuity, inst.quote.payer)
    # Black inversion must use the original premium clock and annuity.
    option = ql.Option.Call if inst.quote.payer else ql.Option.Put
    try:
        deviation = float(ql.blackFormulaImpliedStdDev(
            option, strike, forward, price, inst.annuity, row.source_shift, ql.nullDouble(), 1e-12, 100))
    except RuntimeError:
        return None
    return deviation / sqrt(inst.quote_expiry_time)


def fit_native_lgm(recipe: LgmFitRecipe, curves: Mapping[str, DateDiscountCurve]) -> NativeLgmFit:
    """Fit an explicit piecewise alpha grid with fixed kappa, without ORE XML."""
    rows = resolve_native_swaption_targets(recipe, curves)
    discount_ids = {row.discount_curve_id for row in rows}
    if len(discount_ids) != 1:
        raise ValueError("one LGM fit requires a common selected discount curve ID")
    discount_id = next(iter(discount_ids))
    discount = curves[discount_id]
    instruments = tuple(row.instrument for row in rows)
    projections = {
        source_curve_digest(curves[row.projection_curve_id]): curves[row.projection_curve_id]
        for row in rows
    }
    if recipe.float_spread_mapping == "proRata":
        fit = fit_pro_rata_lgm(
            instruments, discount, model_clock=recipe.model_day_count,
            kappa=recipe.kappa, max_alpha=recipe.max_alpha,
            bracket_steps=recipe.bracket_steps, projection_curves=projections,
        )
    else:
        spec = LGMCalibrationSpec(
            asof=recipe.surface.asof, kappa=recipe.kappa,
            model_day_counter=recipe.model_day_count,
            source_curve_digest=source_curve_digest(discount), max_alpha=recipe.max_alpha,
            quadrature_order=recipe.quadrature_order, bracket_steps=recipe.bracket_steps,
        )
        fit = calibrate_lgm(instruments, spec, discount, projection_curves=projections)
        if not fit.success:
            raise ArithmeticError(f"LGM basket fit failed: {fit.status}")
    residuals = []
    for row, price in zip(rows, fit.model_prices, strict=True):
        implied = _original_implied_volatility(row, price)
        market = row.instrument.target_price
        residuals.append(SwaptionFitResidual(
            row, market, price, price - market, implied,
            None if implied is None else implied - row.source_volatility,
        ))
    dependencies = tuple(sorted(
        (key, source_curve_digest(curves[key])) for key in
        {discount_id, *(row.projection_curve_id for row in rows)}
    ))
    digest = sha256(repr((recipe, dependencies, fit.alpha_times, fit.alpha_values,
                          tuple(residuals))).encode("utf-8")).hexdigest()
    params = LGMParams(
        alpha_times=fit.alpha_times, alpha_values=fit.alpha_values,
        kappa_times=(), kappa_values=(recipe.kappa,),
        model_reference_date=recipe.surface.asof,
        model_day_counter=recipe.model_day_count,
        provenance=f"native-lgm-fit:{recipe.model_id}:{digest}",
    )
    return NativeLgmFit(
        recipe.model_id, recipe.surface_id, recipe.surface.source_digest, params,
        recipe.float_spread_mapping, dependencies, tuple(residuals), digest,
    )


__all__ = ["LgmFitRecipe", "NativeLgmFit", "ResolvedSwaptionTarget",
           "SwaptionFitResidual", "resolve_native_swaption_targets", "fit_native_lgm"]
