"""Source-independent native market inputs for Python valuation requests."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from math import isfinite
from types import MappingProxyType
from typing import Mapping

from ingot.cashflows.ql_evaluation import DatedDiscountCurveInput
from ingot.domain.validation import _currency, _text
from ingot.domain.curve_identity import dated_curve_source_identity
from ingot.market.native_recipe_types import NativeCurveRecipe, SwapRateQuote
from ingot.conventions.registry import IndexConventionRegistry
from ingot.errors import UnsupportedAnalyticsError


@dataclass(frozen=True, slots=True)
class DatedCurve:
    """Explicit discount factors on dates, with no QuantLib handle exposed."""

    curve_id: str
    currency: str
    knots: tuple[tuple[date, float], ...]
    day_count: str = "ACT/365F"
    interpolation: str = "LogLinearDiscount"
    extrapolate: bool = False
    provenance: str = "explicit-dated-nodes"

    def __post_init__(self) -> None:
        object.__setattr__(self, "curve_id", _text(self.curve_id, "curve_id"))
        object.__setattr__(self, "currency", _currency(self.currency, "curve currency"))
        if not isinstance(self.day_count, str):
            raise ValueError("dated curve day_count must be text")
        day_count = self.day_count.strip().upper().replace(" ", "")
        if day_count in {"ACT/360", "ACTUAL/360", "A360"}:
            day_count = "A360"
        elif day_count in {"ACT/365F", "ACT/365", "ACTUAL/365(FIXED)", "A365", "A365F"}:
            day_count = "A365F"
        else:
            raise ValueError("dated curve day_count must be ACT/360 or ACT/365F")
        object.__setattr__(self, "day_count", day_count)
        if self.interpolation != "LogLinearDiscount":
            raise ValueError("only explicit LogLinearDiscount dated curves are supported")
        if type(self.extrapolate) is not bool:
            raise ValueError("extrapolate must be bool")
        rows = tuple((day, float(df)) for day, df in self.knots)
        if (len(rows) < 2 or any(type(day) is not date for day, _ in rows)
                or any(not isfinite(df) or df <= 0 for _, df in rows)
                or any(a[0] >= b[0] for a, b in zip(rows, rows[1:]))):
            raise ValueError("curve knots must be finite, positive and strictly dated")
        if rows[0][1] != 1.0:
            raise ValueError("first curve knot must have discount factor 1")
        object.__setattr__(self, "knots", rows)
        object.__setattr__(self, "provenance", _text(self.provenance, "curve provenance"))

    def resolve(self, asof: date) -> DatedDiscountCurveInput:
        if self.knots[0][0] != asof:
            raise ValueError(f"curve {self.curve_id!r} must start on valuation date")
        identity = dated_curve_source_identity(
            self.curve_id, self.currency, self.day_count, self.interpolation,
            self.extrapolate, self.provenance, self.knots)
        return DatedDiscountCurveInput(asof, self.curve_id, identity, self.day_count,
                                       self.knots, extrapolation=self.extrapolate)


@dataclass(frozen=True, slots=True)
class MarketInputs:
    """In-memory curves and historical fixings supplied directly by a caller."""

    asof: date
    curves: tuple[DatedCurve | NativeCurveRecipe, ...]
    fixings: Mapping[tuple[str, date], float]
    provenance: str
    index_conventions: IndexConventionRegistry = field(default_factory=IndexConventionRegistry, repr=False)
    index_convention_identity: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if type(self.asof) is not date:
            raise ValueError("market asof must be a calendar date")
        curves = tuple(self.curves)
        if not curves or any(not isinstance(curve, (DatedCurve, NativeCurveRecipe)) for curve in curves):
            raise ValueError("market requires typed dated curves or quote-driven recipes")
        if len({curve.curve_id for curve in curves}) != len(curves):
            raise ValueError("market curve IDs must be unique")
        if any(curve.knots[0][0] != self.asof for curve in curves if isinstance(curve, DatedCurve)):
            raise ValueError("all market curves must start on market asof")
        if not isinstance(self.index_conventions, IndexConventionRegistry):
            raise TypeError("typed index convention registry required")
        provenance = _text(self.provenance, "market provenance")
        # Source transport owns this receipt, including an explicitly empty
        # registry. Ordinary caller-created markets need not have a receipt.
        if ((provenance == "native-market-calibration" or provenance.startswith("ore-selected:"))
                and self.index_convention_identity is None):
            raise ValueError("source-bound index convention identity is required")
        if (self.index_convention_identity is not None
                and (not isinstance(self.index_convention_identity, str)
                     or self.index_convention_identity != self.index_conventions.binding_identity)):
            raise ValueError("source-bound index convention identity differs from registry")
        # The older inline quote/adjoint recipe has its own exact standard-
        # index compiler. Keep custom helper conventions on calibrate_market
        # until its quote residual Jacobian can consume the same registry.
        if any(isinstance(curve, NativeCurveRecipe)
               and any(isinstance(row, SwapRateQuote)
                       and self.index_conventions.override(row.index_name) is not None
                       for row in curve.quotes) for curve in curves):
            raise UnsupportedAnalyticsError(
                "inline quote recipes do not yet support configured index conventions; "
                "calibrate_market then transport exact dated nodes")
        fixings: dict[tuple[str, date], float] = {}
        for (index, fixing_date), value in self.fixings.items():
            key = (_text(index, "fixing index").upper(), fixing_date)
            if type(fixing_date) is not date or isinstance(value, bool) or not isfinite(float(value)):
                raise ValueError("fixings require calendar dates and finite rates")
            if fixing_date > self.asof:
                raise ValueError("market fixings cannot be dated after market asof")
            if key in fixings:
                raise ValueError("duplicate fixing identity")
            fixings[key] = float(value)
        object.__setattr__(self, "curves", curves)
        object.__setattr__(self, "fixings", MappingProxyType(fixings))
        object.__setattr__(self, "provenance", provenance)


@dataclass(frozen=True, slots=True)
class MarketConfiguration:
    """Explicit discount and named-index curve selections."""

    configuration_id: str
    discount_curves: Mapping[str, str]
    projection_curves: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "configuration_id", _text(
            self.configuration_id, "market configuration ID"))
        discounts = {_currency(ccy, "discount currency"): _text(curve, "discount curve ID")
                     for ccy, curve in self.discount_curves.items()}
        projections = {_text(index, "projection index").upper():
                       _text(curve, "projection curve ID")
                       for index, curve in self.projection_curves.items()}
        if len(discounts) != len(self.discount_curves):
            raise ValueError("unique discount curve binding per currency is required")
        if len(projections) != len(self.projection_curves):
            raise ValueError("projection index bindings must be unique")
        object.__setattr__(self, "discount_curves", MappingProxyType(discounts))
        object.__setattr__(self, "projection_curves", MappingProxyType(projections))


__all__ = ["DatedCurve", "MarketInputs", "MarketConfiguration"]
