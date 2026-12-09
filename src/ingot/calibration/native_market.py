"""Typed native market calibration; source parsing is deliberately not involved."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from math import isfinite
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql

from ingot.calibration.native_lgm_fit import LgmFitRecipe, NativeLgmFit, fit_native_lgm
from ingot.calibration.swaption_surface import SwaptionVolRecipe
from ingot.capfloor.native_calibration import calibrate_capfloor
from ingot.capfloor.native_calibration_types import CapFloorVolRecipe, NativeCapFloorCalibration
from ingot.errors import UnsupportedInputError
from ingot.conventions.registry import IndexConventionRegistry
from ingot.market.native_calibration_types import YieldCurveRecipe
from ingot.market.native_curve_calibration import YieldCurveCalibration, build_yield_curve
from ingot.market.native_inputs import DatedCurve, MarketInputs
from ingot.market.native_recipes import _ql_curve
from ingot.market.native_secondary_calibration import (
    FlatCurve, DiscountRatioRecipe, BmaRatioRecipe, NativeSecondaryCalibration,
    SecondaryCurveView, secondary_dependencies, build_native_secondary_curve, _view_from_dated,
)
from ingot.market_builders.quantlib_curve_mapping import map_quantlib_yield_curve


CalibrationCurve = DatedCurve | YieldCurveRecipe | FlatCurve | DiscountRatioRecipe | BmaRatioRecipe


@dataclass(frozen=True, slots=True)
class CalibrationRequest:
    """All quotes, convention choices, curve roles and fixings in memory.

    Curves may appear in any order. Historical fixing keys are (index, date).
    The market is calibrated once with explicit dependencies, never via XML.
    """
    asof: date
    curves: tuple[CalibrationCurve, ...]
    capfloor_surfaces: tuple[CapFloorVolRecipe, ...] = ()
    swaption_surfaces: tuple[SwaptionVolRecipe, ...] = ()
    lgm_models: tuple[LgmFitRecipe, ...] = ()
    fixings: Mapping[tuple[str, date], float] = field(default_factory=dict)
    capture_cashflows: bool = True
    index_conventions: IndexConventionRegistry = field(default_factory=IndexConventionRegistry, repr=False)

    def __post_init__(self):
        if type(self.asof) is not date or type(self.capture_cashflows) is not bool:
            raise ValueError("calendar asof and explicit capture_cashflows policy required")
        for name, types, key in (
            ("curves", (DatedCurve, YieldCurveRecipe, FlatCurve, DiscountRatioRecipe, BmaRatioRecipe), "curve_id"),
            ("capfloor_surfaces", (CapFloorVolRecipe,), "surface_id"),
            ("swaption_surfaces", (SwaptionVolRecipe,), "surface_id"),
            ("lgm_models", (LgmFitRecipe,), "model_id"),
        ):
            items = tuple(getattr(self, name))
            if any(not isinstance(item, types) for item in items):
                raise TypeError(f"{name} requires typed calibration inputs")
            if len({getattr(item, key) for item in items}) != len(items):
                raise ValueError(f"duplicate {name} identity")
            object.__setattr__(self, name, items)
        if not self.curves:
            raise ValueError("calibration requires at least one explicit curve")
        if not isinstance(self.index_conventions, IndexConventionRegistry):
            raise TypeError("typed index convention registry required")
        registry = self.index_conventions.merge(*(
            IndexConventionRegistry(recipe.index_overrides)
            for recipe in self.curves if isinstance(recipe, YieldCurveRecipe)))
        object.__setattr__(self, "index_conventions", registry)
        if {s.surface_id for s in self.capfloor_surfaces} & {s.surface_id for s in self.swaption_surfaces}:
            raise ValueError("surface IDs must be unique across surface types")
        if any(s.asof != self.asof for s in self.swaption_surfaces):
            raise ValueError("swaption surface asof differs from calibration asof")
        lookup = {s.surface_id: s for s in self.swaption_surfaces}
        if any(lookup.get(m.surface_id) != m.surface for m in self.lgm_models):
            raise ValueError("LGM recipe must reference the identical registered swaption surface")
        fixings = {}
        for (index, day), value in self.fixings.items():
            if (not isinstance(index, str) or not index.strip() or type(day) is not date
                    or day > self.asof or isinstance(value, bool) or not isfinite(float(value))):
                raise ValueError("fixings require named index, date no later than asof, finite rate")
            key = (index.strip().upper(), day)
            if key in fixings:
                raise ValueError("duplicate fixing identity")
            fixings[key] = float(value)
        object.__setattr__(self, "fixings", MappingProxyType(fixings))


@dataclass(frozen=True, slots=True)
class NativeSwaptionSurface:
    """Read-only ATM quotes; queries use a fresh fixed-reference QL matrix."""
    recipe: SwaptionVolRecipe
    curve_dependencies: tuple[tuple[str, str], ...]

    @property
    def source_identity(self) -> str:
        return sha256(repr((self.recipe.source_digest, self.curve_dependencies)).encode()).hexdigest()

    def volatility(self, expiry: date | str, term: str) -> float:
        surface = self.recipe.build()
        option = ql.Date.from_date(expiry) if type(expiry) is date else surface.optionDateFromTenor(ql.Period(expiry))
        return float(surface.volatility(
            option, ql.Period(term), 0.0, self.recipe.extrapolate,
        ))


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Immutable named results and receipts; explicit lossless pricing transport."""
    asof: date
    _views: Mapping[str, SecondaryCurveView]
    _curves: Mapping[str, DatedCurve]
    _curve_receipts: Mapping[str, YieldCurveCalibration | NativeSecondaryCalibration]
    _surfaces: Mapping[str, NativeCapFloorCalibration | NativeSwaptionSurface]
    _models: Mapping[str, NativeLgmFit]
    _fixings: Mapping[tuple[str, date], float]
    index_conventions: IndexConventionRegistry = field(default_factory=IndexConventionRegistry, repr=False)

    def __post_init__(self):
        for name in ("_views", "_curves", "_curve_receipts", "_surfaces", "_models", "_fixings"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        if not isinstance(self.index_conventions, IndexConventionRegistry):
            raise TypeError("typed index convention registry required")
        for receipt in self._curve_receipts.values():
            if isinstance(receipt, YieldCurveCalibration) and any(
                self.index_conventions.definitions.get(key) != declaration
                for key, declaration in receipt.recipe.index_overrides.items()):
                raise ValueError("calibration receipt differs from configured index registry")

    def curve(self, curve_id: str) -> SecondaryCurveView:
        """Exact date/numeric-time view, including nontransportable ratios."""
        return self._views[curve_id]

    def curve_calibration(self, curve_id: str):
        return self._curve_receipts[curve_id]

    def surface_calibration(self, surface_id: str):
        return self._surfaces[surface_id]

    def surface(self, surface_id: str):
        item = self.surface_calibration(surface_id)
        return item.surface if isinstance(item, NativeCapFloorCalibration) else item

    def model(self, model_id: str) -> NativeLgmFit:
        return self._models[model_id]

    def to_market_inputs(self, *, curve_ids: tuple[str, ...] | None = None) -> MarketInputs:
        """Transport only exactly representable dated curves; no resampling."""
        ids = tuple(self._views) if curve_ids is None else tuple(curve_ids)
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("select unique market curve IDs")
        if any(key not in self._views for key in ids):
            raise ValueError("unknown selected market curve")
        for key in ids:
            if key not in self._curves:
                raise UnsupportedInputError(
                    f"curve {key!r} cannot be transported losslessly: {self._curve_receipts[key].transport_reason}"
                )
        return MarketInputs(
            asof=self.asof, curves=tuple(self._curves[key] for key in ids),
            fixings=self._fixings, provenance="native-market-calibration",
            index_conventions=self.index_conventions,
            index_convention_identity=self.index_conventions.binding_identity,
        )


def _dependencies(recipe):
    if isinstance(recipe, DatedCurve):
        return ()
    if isinstance(recipe, YieldCurveRecipe):
        return recipe.dependencies
    return secondary_dependencies(recipe)


def _continuous(curve: DatedCurve, *, role: str, asof: date):
    # Same exact QL mapping used elsewhere, at the source's own clock.
    return map_quantlib_yield_curve(
        _ql_curve(curve), role=role, through_date=curve.knots[-1][0],
        source_identity=curve.resolve(asof).source_identity,
        allow_extrapolation=curve.extrapolate, jump_factors=(),
    ).view.source


def calibrate_market(*, request: CalibrationRequest) -> CalibrationResult:
    """Resolve dependency DAG, surfaces and model fits using shared builders."""
    if not isinstance(request, CalibrationRequest):
        raise TypeError("typed CalibrationRequest required")
    recipes = {item.curve_id: item for item in request.curves}
    views, dated, receipts, surfaces, models = {}, {}, {}, {}, {}
    visiting = set()

    def materialized(key):
        if key not in dated:
            if key not in views:
                raise ValueError(f"missing calibration curve {key!r}")
            raise UnsupportedInputError(f"curve {key!r} has no lossless dated transport")
        return dated[key]

    def visit(key):
        if key in views:
            return
        if key in visiting:
            raise ValueError(f"cyclic calibration curve dependency at {key!r}")
        if key not in recipes:
            raise ValueError(f"missing calibration curve {key!r}")
        visiting.add(key)
        recipe = recipes[key]
        dependencies = _dependencies(recipe)
        for dep in dependencies:
            visit(dep)
        if isinstance(recipe, DatedCurve):
            recipe.resolve(request.asof)
            result = recipe
            view = _view_from_dated(result)
            receipts[key] = NativeSecondaryCalibration(
                key, view.source_identity, (), (), view, None, ("explicit dated curve; no bootstrap",),
            )
        elif isinstance(recipe, YieldCurveRecipe):
            result, receipt = build_yield_curve(
                request.asof, recipe, dependency_curves={d: materialized(d) for d in dependencies},
                fixings=request.fixings, capture_cashflows=request.capture_cashflows,
                index_conventions=request.index_conventions,
            )
            receipts[key] = receipt
            view = _view_from_dated(result)
        else:
            result, receipt = build_native_secondary_curve(
                request.asof, recipe, dependencies={d: dated.get(d, views[d]) for d in dependencies},
                fixings=request.fixings,
            )
            receipts[key] = receipt
            view = receipt.view
        views[key] = view
        if result is not None:
            dated[key] = result
        visiting.remove(key)

    for key in recipes:
        visit(key)

    def surface_curve(key):
        if request.index_conventions:
            raise UnsupportedInputError(
                "surface/model calibration does not yet transport explicit index conventions")
        return materialized(key)

    for recipe in request.capfloor_surfaces:
        surfaces[recipe.surface_id] = calibrate_capfloor(
            asof=request.asof, recipe=recipe,
            curves={key: surface_curve(key) for key in recipe.dependency_ids},
        )
    for recipe in request.swaption_surfaces:
        identities = {}
        for convention in (recipe.short_index, recipe.long_index):
            for key in (convention.discount_curve_id, convention.projection_curve_id):
                curve = surface_curve(key)
                if curve.currency != convention.currency:
                    raise ValueError("swaption calibration curve currency mismatch")
                identities[key] = curve.resolve(request.asof).source_identity
        surfaces[recipe.surface_id] = NativeSwaptionSurface(recipe, tuple(sorted(identities.items())))
    for recipe in request.lgm_models:
        bound = {}
        for convention in (recipe.surface.short_index, recipe.surface.long_index):
            for key, role in ((convention.discount_curve_id, "discount"),
                              (convention.projection_curve_id, "projection")):
                if key not in bound:
                    bound[key] = _continuous(surface_curve(key), role=role, asof=request.asof)
        models[recipe.model_id] = fit_native_lgm(recipe, bound)
    # Return caller order, not graph traversal order.
    return CalibrationResult(
        request.asof, {key: views[key] for key in recipes}, dated, receipts,
        surfaces, models, request.fixings, request.index_conventions,
    )
