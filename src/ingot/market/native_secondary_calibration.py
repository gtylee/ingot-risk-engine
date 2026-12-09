"""Typed native flat, DiscountRatio and SIFMA/BMA curve calibration.

A secondary curve may retain immutable numeric-time composition rather than
a dated node representation. No public value contains a QuantLib handle.
Only lossless aligned log-linear snapshots enter the ordinary DatedCurve
pricing route; a mixed-clock ratio remains an inspectable exact curve view.
"""
from __future__ import annotations

from collections.abc import Mapping, Iterable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import exp, isfinite
from numbers import Real
from typing import TYPE_CHECKING

import QuantLib as ql

from ingot.cashflows.schedules import _convention, _ql_date, _pydate
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import make_index
from ingot.domain.validation import _date, _finite, _text
from ingot.market_builders.bma_ratio_curve import BmaRatioQuote, bootstrap_bma_ratio_curve
from ingot.market_builders.curve_nodes import (
    DiscountCurveNodes, build_discount_ratio_curve, freeze_aligned_loglinear_discount_ratio,
)
from ingot.market_builders.helper_curve import HelperPillar
from ingot.sensitivity.coupon_mode import coupon_mode
from ingot.market.native_secondary_types import (
    FlatCurve, DiscountRatioRecipe, BmaRatioRecipe, NativeBmaRatioQuote,
    NativeBmaPaymentTerms, SecondaryRecipe, secondary_dependencies,
    _identity_fields, _bool, _clock,
)

if TYPE_CHECKING:
    from ingot.market.native_inputs import DatedCurve


@dataclass(frozen=True, slots=True)
class SecondaryCurveView:
    """Read-only lossless curve geometry; query by date or native numeric time.

    For a ratio the base clock converts dates to numeric time. All three
    dependencies are queried at that same time, not the same calendar date.
    Knots exist only for exact dated log-linear transport; mixed clocks
    retain the source composition itself. QL objects are reconstructed only
    within evaluation and never stored on the view.
    """

    curve_id: str
    currency: str
    anchor_date: date
    end_date: date
    day_count: str
    extrapolate: bool
    source_identity: str
    provenance: str
    knots: tuple[tuple[date, float], ...]
    components: tuple[SecondaryCurveView, ...] = ()

    def __post_init__(self):
        _identity_fields(self)
        _text(self.source_identity, "curve source identity")
        _date(self.anchor_date, "curve anchor")
        _date(self.end_date, "curve horizon")
        day_counter(self.day_count)
        _bool(self.extrapolate, "curve extrapolation")
        raw_rows = tuple(self.knots)
        if any(type(day) is not date or isinstance(value, bool)
               or not isinstance(value, Real) for day, value in raw_rows):
            raise ValueError("curve frozen nodes require dated numeric discount factors")
        rows = tuple((day, float(value)) for day, value in raw_rows)
        components = tuple(self.components)
        if self.end_date <= self.anchor_date:
            raise ValueError("curve horizon must follow anchor")
        if rows:
            geometry = DiscountCurveNodes(
                dates=tuple(day for day, _ in rows),
                discounts=tuple(value for _, value in rows))
            if (geometry.dates[0] != self.anchor_date or geometry.discounts[0] != 1.0
                    or (not components and geometry.dates[-1] != self.end_date)):
                raise ValueError("curve frozen knots do not match anchor/horizon")
        if components:
            if (len(components) != 3
                    or any(type(child) is not SecondaryCurveView for child in components)
                    or any(not child.extrapolate for child in components)
                    or components[0].currency != components[2].currency
                    or components[1].currency != self.currency
                    or not self.extrapolate
                    or components[0].anchor_date != self.anchor_date
                    or components[0].end_date != self.end_date
                    or _clock(components[0].day_count) != _clock(self.day_count)):
                raise ValueError("invalid immutable DiscountRatio component geometry")
            if rows:
                if any(not child.knots or child.anchor_date != self.anchor_date
                       or _clock(child.day_count) != _clock(self.day_count)
                       for child in components):
                    raise ValueError("mixed-clock ratio cannot carry frozen transport nodes")
                # A public view must not enable fabricated dated transport
                # if its components disagree with the certified geometry.
                expected = freeze_aligned_loglinear_discount_ratio(
                    base_curve=components[0]._owned_curve(),
                    numerator_curve=components[1]._owned_curve(),
                    denominator_curve=components[2]._owned_curve())
                if rows != tuple((_pydate(day), float(df)) for day, df in expected.nodes()):
                    raise ValueError("ratio frozen transport nodes differ from component geometry")
        elif not rows:
            raise ValueError("curve view requires frozen nodes or ratio composition")
        object.__setattr__(self, "knots", rows)
        object.__setattr__(self, "components", components)

    @property
    def reference_date(self) -> date:
        return self.anchor_date

    def _owned_curve(self):
        if not self.knots:
            raise ValueError("curve has no lossless dated transport")
        dates, discounts = zip(*self.knots)
        return DiscountCurveNodes(dates=dates, discounts=discounts).to_quantlib(
            day_counter(self.day_count), extrapolate=self.extrapolate)

    def _as_ql_curve(self):
        if not self.components:
            return self._owned_curve()
        base, numerator, denominator = tuple(item._as_ql_curve() for item in self.components)
        return build_discount_ratio_curve(
            base_curve=base, numerator_curve=numerator, denominator_curve=denominator)

    def discounts_at(self, coordinates: Iterable[date | float]) -> tuple[float, ...]:
        """Evaluate a batch without leaking mutable native term structures."""
        curve = self._as_ql_curve()
        values = []
        for coordinate in coordinates:
            if type(coordinate) is date:
                if coordinate < self.anchor_date:
                    raise ValueError("discount date precedes curve anchor")
                point = _ql_date(coordinate)
            elif (not isinstance(coordinate, bool) and isinstance(coordinate, Real)
                  and isfinite(coordinate) and coordinate >= 0):
                point = float(coordinate)
            else:
                raise ValueError("discount coordinate must be a date or finite nonnegative time")
            value = float(curve.discount(point))
            if not isfinite(value) or value <= 0.:
                raise ValueError("secondary curve discount must be positive and finite")
            values.append(value)
        return tuple(values)

    def discount(self, coordinate: date | float) -> float:
        return self.discounts_at((coordinate,))[0]


@dataclass(frozen=True, slots=True)
class NativeSecondaryCalibration:
    """Immutable source/dependency/quote receipt and exact read-only curve view."""

    curve_id: str
    source_identity: str
    dependency_identities: tuple[tuple[str, str], ...]
    pillars: tuple[HelperPillar, ...]
    view: SecondaryCurveView
    transport_reason: str | None
    notes: tuple[str, ...] = ()
    source_fixings: tuple[tuple[str, tuple[tuple[date, float], ...]], ...] = ()

    def __post_init__(self):
        if (type(self.view) is not SecondaryCurveView or self.curve_id != self.view.curve_id
                or self.source_identity != self.view.source_identity):
            raise ValueError("secondary receipt must identify its immutable curve view")
        identities = tuple(tuple(pair) for pair in self.dependency_identities)
        if (any(len(pair) != 2 or any(not isinstance(item, str) or not item.strip()
                                   for item in pair) for pair in identities)
                or len({pair[0] for pair in identities}) != len(identities)):
            raise ValueError("secondary dependency receipts require unique curve identities")
        pillars = tuple(self.pillars)
        if any(type(row) is not HelperPillar for row in pillars):
            raise TypeError("secondary calibration pillars require immutable HelperPillar values")
        notes = tuple(self.notes)
        if any(not isinstance(note, str) for note in notes):
            raise TypeError("secondary receipt notes require text")
        if self.transport_reason is not None:
            _text(self.transport_reason, "secondary transport reason")
        object.__setattr__(self, "dependency_identities", identities)
        object.__setattr__(self, "pillars", pillars)
        object.__setattr__(self, "notes", notes)
        fixing_rows = tuple((name, tuple(tuple(pair) for pair in rows))
                            for name, rows in self.source_fixings)
        object.__setattr__(self, "source_fixings", fixing_rows)

    @property
    def dependency_identity(self) -> str | None:
        if not self.dependency_identities:
            return None
        if len(self.dependency_identities) == 1:
            return self.dependency_identities[0][1]
        return sha256(repr(self.dependency_identities).encode()).hexdigest()


def _view_from_dated(curve):
    anchor = curve.knots[0][0]
    return SecondaryCurveView(
        curve_id=curve.curve_id, currency=curve.currency,
        anchor_date=anchor, end_date=curve.knots[-1][0],
        day_count=curve.day_count, extrapolate=curve.extrapolate,
        source_identity=curve.resolve(anchor).source_identity,
        provenance=curve.provenance, knots=curve.knots)


def _selected_dependencies(recipe, dependencies):
    from ingot.market.native_inputs import DatedCurve

    selected = {}
    for key in secondary_dependencies(recipe):
        if key not in dependencies:
            raise ValueError(f"missing secondary dependency curve {key!r}")
        item = dependencies[key]
        view = _view_from_dated(item) if type(item) is DatedCurve else item
        if type(view) is not SecondaryCurveView or view.curve_id != key:
            raise ValueError(f"secondary dependency {key!r} has wrong identity")
        selected[key] = view
    if type(recipe) is BmaRatioRecipe and any(view.currency != recipe.currency for view in selected.values()):
        raise ValueError("BMA secondary dependency has wrong currency")
    if type(recipe) is DiscountRatioRecipe:
        base = selected[recipe.base_curve_id]
        numerator = selected[recipe.numerator_curve_id]
        denominator = selected[recipe.denominator_curve_id]
        if base.currency != denominator.currency or numerator.currency != recipe.currency:
            raise ValueError("DiscountRatio base/denominator and output/numerator currencies must match")
    return selected


def _curve_receipt(asof, recipe, selected, *, anchor, end, clock, extrapolate,
                   knots, components=(), pillars=(), source_fixings=(), notes=()):
    from ingot.market.native_inputs import DatedCurve

    identities = tuple((key, view.source_identity) for key, view in selected.items())
    identity = sha256(repr((asof, recipe, identities, source_fixings)).encode()).hexdigest()
    provenance = f"{recipe.provenance};native-secondary:{identity}"
    # Aligned frozen ratio nodes can cover a larger horizon than the base's
    # inspector; the exact view keeps the original base horizon metadata.
    transport = None
    if not knots:
        reason = "mixed-anchor/clock or non-dated ratio has no lossless dated transport"
    elif anchor != asof:
        reason = "native DatedCurve transport requires market as-of anchor"
    elif _clock(clock) not in {"A360", "A365F"}:
        reason = "native DatedCurve transport does not support this clock"
    else:
        reason = None
        transport = DatedCurve(
            curve_id=recipe.curve_id, currency=recipe.currency, knots=knots,
            day_count=clock, extrapolate=extrapolate, provenance=provenance)
        identity = transport.resolve(asof).source_identity
    view = SecondaryCurveView(
        curve_id=recipe.curve_id, currency=recipe.currency, anchor_date=anchor, end_date=end,
        day_count=clock, extrapolate=extrapolate, source_identity=identity,
        provenance=provenance, knots=knots, components=components)
    return transport, NativeSecondaryCalibration(
        curve_id=recipe.curve_id, source_identity=identity, dependency_identities=identities,
        pillars=pillars, view=view, transport_reason=reason, notes=notes,
        source_fixings=source_fixings)


def _build_flat(asof, recipe):
    t = day_counter(recipe.day_count).yearFraction(_ql_date(recipe.anchor_date), _ql_date(recipe.end_date))
    try:
        discount = exp(-recipe.rate * t)
    except OverflowError as exc:
        raise ValueError("flat curve horizon yields nonfinite discount") from exc
    if not isfinite(discount) or discount <= 0.:
        raise ValueError("flat curve horizon yields invalid discount")
    return _curve_receipt(
        asof, recipe, {}, anchor=recipe.anchor_date, end=recipe.end_date, clock=recipe.day_count,
        extrapolate=recipe.extrapolate, knots=((recipe.anchor_date, 1.), (recipe.end_date, discount)))


def _build_ratio(asof, recipe, selected):
    components = tuple(selected[key] for key in (
        recipe.base_curve_id, recipe.numerator_curve_id, recipe.denominator_curve_id))
    base = components[0]
    native = [item._as_ql_curve() for item in components]
    # Validate the existing ORE-equivalent numeric-time composition. Do not
    # force extrapolation or guess a dated resampling grid.
    ratio = build_discount_ratio_curve(
        base_curve=native[0], numerator_curve=native[1], denominator_curve=native[2])
    if not isfinite(ratio.discount(0.)):
        raise ValueError("invalid ratio curve")
    knots = ()
    if all(item.knots and item.anchor_date == base.anchor_date
           and _clock(item.day_count) == _clock(base.day_count) for item in components):
        owned = [item._owned_curve() for item in components]
        frozen = freeze_aligned_loglinear_discount_ratio(
            base_curve=owned[0], numerator_curve=owned[1], denominator_curve=owned[2])
        knots = tuple((_pydate(day), float(df)) for day, df in frozen.nodes())
    return _curve_receipt(
        asof, recipe, selected, anchor=base.anchor_date, end=base.end_date, clock=base.day_count,
        extrapolate=True, knots=knots, components=components,
        notes=("All three curves share base numeric time, not calendar dates.",))


@contextmanager
def _supplied_history(index, rows):
    original = index.timeSeries()
    previous = tuple(zip(original.dates(), original.values()))
    try:
        index.clearFixings()
        if rows:
            index.addFixings([_ql_date(day) for day, _ in rows], [value for _, value in rows])
        yield
    finally:
        index.clearFixings()
        if previous:
            index.addFixings([day for day, _ in previous], [value for _, value in previous])


def _selected_fixings(asof, fixings, names):
    result = {name: [] for name in names}
    for (name, fixing_date), value in fixings.items():
        if name not in result:
            continue
        _date(fixing_date, "BMA fixing date")
        _finite(value, "BMA fixing")
        if fixing_date > asof:
            raise ValueError("BMA fixing must not follow market asof")
        result[name].append((fixing_date, value))
    return {name: tuple(sorted(rows)) for name, rows in result.items()}


def _build_bma(asof, recipe, selected, fixings):
    discount = selected[recipe.discount_curve_id]
    projection = selected[recipe.projection_curve_id]
    if discount.anchor_date != asof or projection.anchor_date != asof:
        raise ValueError("BMA discount and projection curves must share market asof anchor")
    histories = _selected_fixings(asof, fixings, (recipe.bma_index_name, recipe.index_name))
    native_index, bma = make_index(recipe.index_name), ql.BMAIndex()
    quotes = tuple(BmaRatioQuote(
        quote_key=row.quote_id, bma_period=ql.Period(row.bma_period),
        tenor=ql.Period(row.tenor), ratio=row.ratio) for row in recipe.quotes)
    settings = ql.Settings.instance()
    old_date, old_enforce = settings.evaluationDate, settings.enforcesTodaysHistoricFixings
    try:
        settings.evaluationDate = _ql_date(asof)
        settings.enforcesTodaysHistoricFixings = False
        with coupon_mode(recipe.use_at_par_coupons), ExitStack() as stack:
            stack.enter_context(_supplied_history(native_index, histories[recipe.index_name]))
            stack.enter_context(_supplied_history(bma, histories[recipe.bma_index_name]))
            curve, rows = bootstrap_bma_ratio_curve(
                asof=_ql_date(asof), quotes=quotes,
                discount_curve=discount._as_ql_curve(), projection_curve=projection._as_ql_curve(),
                index=native_index, bma_settlement_days=recipe.bma_settlement_days,
                index_settlement_days=recipe.index_settlement_days,
                index_payment_period=ql.Period(recipe.index_payment_period),
                bma_schedule_convention=_convention(recipe.bma_schedule_convention),
                payment_terms=recipe.payment_terms._resolve() if recipe.payment_terms is not None else None)
            nodes = tuple((_pydate(day), float(df)) for day, df in curve.nodes())
    finally:
        settings.evaluationDate, settings.enforcesTodaysHistoricFixings = old_date, old_enforce
    pillars = tuple(HelperPillar(
        quote_key=row.quote_key, quote=row.quote, maturity=row.maturity,
        implied_quote=row.implied_quote, residual=row.residual) for row in rows)
    notes = (
        "BMA helper uses native SIFMA fixing calendar, Following payment and zero lag.",
        "Pinned extended ORE helper ignores requested BMA payment overrides; reference leg terms apply.",
        "Native BMA discount interpolation clock is ACT/365F; residual is implied minus market ratio.",
    )
    return _curve_receipt(
        asof, recipe, selected, anchor=asof, end=nodes[-1][0], clock="A365F",
        extrapolate=recipe.extrapolate, knots=nodes, pillars=pillars,
        source_fixings=tuple(histories.items()), notes=notes)


def build_native_secondary_curve(
    asof: date,
    recipe: SecondaryRecipe,
    *,
    dependencies: Mapping[str, DatedCurve | SecondaryCurveView],
    fixings: Mapping[tuple[str, date], float] | None = None,
) -> tuple[DatedCurve | None, NativeSecondaryCalibration]:
    """Build one DAG node; absent lossless transport is an explicit receipt, not an approximation."""
    _date(asof, "secondary market asof")
    if type(recipe) not in (FlatCurve, DiscountRatioRecipe, BmaRatioRecipe):
        raise TypeError("typed secondary curve recipe required")
    if not isinstance(dependencies, Mapping):
        raise TypeError("secondary curve dependencies must be a mapping")
    selected = _selected_dependencies(recipe, dependencies)
    if type(recipe) is FlatCurve:
        return _build_flat(asof, recipe)
    if type(recipe) is DiscountRatioRecipe:
        return _build_ratio(asof, recipe, selected)
    if fixings is not None and not isinstance(fixings, Mapping):
        raise TypeError("BMA fixing source must be a mapping")
    return _build_bma(asof, recipe, selected, fixings if fixings is not None else {})


__all__ = [
    "FlatCurve", "DiscountRatioRecipe", "BmaRatioRecipe", "NativeBmaRatioQuote",
    "NativeBmaPaymentTerms", "SecondaryRecipe", "SecondaryCurveView",
    "NativeSecondaryCalibration", "secondary_dependencies", "build_native_secondary_curve",
]
