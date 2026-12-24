"""Private source-bound zero-to-par quote evaluation helpers.

This module composes existing selected-market, spreaded-curve and par-instrument
objects for narrow diagnostics. It is not a public ORE analytic or CLI route.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping, Sequence

import QuantLib as ql

from ingot.adapters.risk_inputs.ore_par_instruments import par_quotes_and_pillars
from ingot.market_builders.spreaded_stress_curve import (
    SpreadedStressCurve,
    SpreadedStressCurveError,
    spreaded_stress_discounts_by_role,
)
from ingot.market_types import BuiltMarket
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.par_instruments import RateParInstrument


@dataclass(frozen=True, slots=True)
class SpreadedParCurveRole:
    """One selected discount or forwarding role bound to source curve stress."""

    role: Literal["discount", "forward"]
    name: str
    state: SpreadedStressCurve
    query_dates: tuple[ql.Date, ...]


@dataclass(frozen=True, slots=True)
class PrivateParQuoteEvaluation:
    """Source-built base and shocked par quotes with helper pillar identity."""

    base_quotes: Mapping[RiskFactorKey, float]
    shifted_quotes: Mapping[RiskFactorKey, float]
    quote_shifts: Mapping[RiskFactorKey, float]
    pillars: Mapping[RiskFactorKey, ql.Date]

    def __post_init__(self) -> None:
        keys = set(self.base_quotes)
        if not keys or keys != set(self.shifted_quotes) or keys != set(self.quote_shifts):
            raise ValueError("private par quote result has inconsistent factor keys")
        if keys != set(self.pillars):
            raise ValueError("private par quote result has inconsistent helper pillars")
        if any(abs(self.quote_shifts[key] - (self.shifted_quotes[key] - self.base_quotes[key])) > 1e-15
               for key in keys):
            raise ValueError("private par quote differences do not match their quotes")
        for name in ("base_quotes", "shifted_quotes", "quote_shifts", "pillars"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))


def evaluate_private_spreaded_par_quotes(
    instruments: Sequence[RateParInstrument],
    base_market: BuiltMarket,
    curve_roles: Sequence[SpreadedParCurveRole],
    *,
    at_par: bool,
    native_ore_index_binding: bool = False,
) -> PrivateParQuoteEvaluation:
    """Evaluate selected par helpers on a source-bound spreaded market.

    ``curve_roles`` must carry the actual aligned helper grid and source base
    discounts. Discount and forwarding aliases are collapsed by the existing
    spreaded-curve alias validator before a QuantLib scenario market is built.
    """
    if not instruments or not curve_roles:
        raise ValueError("private zero-to-par evaluation needs instruments and selected curve roles")
    role_states: dict[str, SpreadedStressCurve] = {}
    role_dates: dict[str, tuple[ql.Date, ...]] = {}
    source_curves: dict[str, ql.YieldTermStructure] = {}
    role_names: dict[str, tuple[Literal["discount", "forward"], str]] = {}
    asof = ql.Date(base_market.asof.day, base_market.asof.month, base_market.asof.year)
    base_quotes, pillars = par_quotes_and_pillars(
        instruments, base_market, at_par=at_par,
        native_ore_index_binding=native_ore_index_binding,
    )
    for binding in curve_roles:
        if not isinstance(binding, SpreadedParCurveRole):
            raise TypeError("private spreaded market roles must use SpreadedParCurveRole")
        name = binding.name.strip().upper()
        if not name or binding.role not in {"discount", "forward"}:
            raise ValueError("private spreaded market role is invalid")
        role_key = f"{binding.role}:{name}"
        if role_key in role_states:
            raise ValueError(f"duplicate private spreaded market role {role_key!r}")
        curves = base_market.discount_curves if binding.role == "discount" else base_market.forwarding_curves
        provenance_key = f"{binding.role}:{name}"
        source = curves.get(name)
        provenance = base_market.provenance.get(provenance_key)
        if source is None or provenance is None:
            raise ValueError(f"private spreaded role {role_key!r} is not selected in the source market")
        expected_reference = provenance.get("object_reference")
        if expected_reference != binding.state.curve_id:
            raise ValueError(f"private spreaded role {role_key!r} differs from its selected source curve")
        dates = tuple(binding.query_dates)
        if (len(dates) != len(binding.state.query_times) or not dates
                or dates[0] != asof or any(not isinstance(item, ql.Date) for item in dates)
                or any(right <= left for left, right in zip(dates, dates[1:]))):
            raise ValueError(f"private spreaded role {role_key!r} has invalid query dates")
        if any(abs(float(source.discount(d)) - expected) > 1e-14
               for d, expected in zip(dates, binding.state.query_base_discounts, strict=True)):
            raise ValueError(f"private spreaded role {role_key!r} base discounts differ from its selected source")
        if binding.state.source_sha256 not in set(provenance.get("source_sha256", {}).values()):
            raise ValueError(f"private spreaded role {role_key!r} lacks a matching source digest")
        relevant = []
        for spec in instruments:
            if binding.role == "forward":
                uses_role = (spec.key.kind == "INDEX_CURVE"
                             and spec.key.qualifier.upper() == name)
            elif spec.key.kind == "DISCOUNT_CURVE":
                uses_role = spec.key.qualifier.upper() == name
            elif spec.key.kind == "INDEX_CURVE" and not spec.single_curve:
                # A dual-curve helper consumes the currency discount role;
                # a single-curve helper consumes only its forwarding role.
                discount = base_market.discount_curves.get(spec.currency)
                discount_provenance = base_market.provenance.get(f"discount:{spec.currency.upper()}")
                uses_role = (discount is not None and discount_provenance is not None
                             and discount_provenance.get("object_reference") == binding.state.curve_id)
            else:
                uses_role = False
            if uses_role:
                relevant.append(pillars[spec.key])
        expected_grid = tuple(sorted({
            float(source.dayCounter().yearFraction(asof, pillar)) for pillar in relevant
        }))
        if (not expected_grid or len(expected_grid) != len(binding.state.grid_times)
                or any(abs(actual - expected) > 1e-12 for actual, expected in
                       zip(binding.state.grid_times, expected_grid, strict=True))):
            raise ValueError(f"private spreaded role {role_key!r} grid differs from selected helper pillars")
        role_states[role_key] = binding.state
        role_dates[role_key] = dates
        source_curves[role_key] = source
        role_names[role_key] = (binding.role, name)

    # The existing validator rejects discount/index aliases with different
    # source, grid, shifts or queries instead of choosing one silently.
    role_discounts = spreaded_stress_discounts_by_role(role_states)
    shifted_by_curve: dict[str, ql.YieldTermStructure] = {}
    for role_key, state in role_states.items():
        existing = shifted_by_curve.get(state.curve_id)
        if existing is None:
            source = source_curves[role_key]
            shifted = ql.DiscountCurve(
                list(role_dates[role_key]), list(role_discounts[role_key]),
                source.dayCounter(), ql.NullCalendar(), ql.LogLinear(),
            )
            shifted.enableExtrapolation()
            shifted_by_curve[state.curve_id] = shifted
        else:
            representative = next(k for k, s in role_states.items() if s.curve_id == state.curve_id)
            if role_dates[representative] != role_dates[role_key]:
                raise SpreadedStressCurveError("aliased role query dates differ")

    discount_curves = dict(base_market.discount_curves)
    forwarding_curves = dict(base_market.forwarding_curves)
    for role_key, (role, name) in role_names.items():
        shifted = shifted_by_curve[role_states[role_key].curve_id]
        if role == "discount":
            discount_curves[name] = shifted
        else:
            forwarding_curves[name] = shifted
    shifted_market = BuiltMarket(
        base_market.asof, base_market.base_currency, discount_curves,
        forwarding_curves, base_market.fx_spots_asof, base_market.fixings,
        base_market.provenance, base_market.index_overrides,
        base_market.capfloor_stripping_curves, base_market.fx_spots_raw,
    )
    shifted_quotes, shifted_pillars = par_quotes_and_pillars(
        instruments, shifted_market, at_par=at_par,
        native_ore_index_binding=native_ore_index_binding,
    )
    if set(base_quotes) != set(shifted_quotes) or pillars != shifted_pillars:
        raise ValueError("private zero-to-par quote keys or helper pillars changed under stress")
    shifts = {key: shifted_quotes[key] - quote for key, quote in base_quotes.items()}
    return PrivateParQuoteEvaluation(base_quotes, shifted_quotes, shifts, pillars)


__all__ = [
    "SpreadedParCurveRole", "PrivateParQuoteEvaluation",
    "evaluate_private_spreaded_par_quotes",
]
