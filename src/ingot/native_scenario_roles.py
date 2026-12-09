"""Explicit native scenario curve roles and off-grid deterministic query horizons."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import date

from ingot.cashflows.ql_evaluation import DatedDiscountCurveInput
from ingot.domain.validation import _currency, _text
from ingot.market.native_inputs import DatedCurve


def additional_role_bindings(roles, currencies):
    """Validate caller-supplied physical yield identifiers and their currencies."""
    if roles is None:
        return {}
    if not isinstance(roles, Mapping):
        raise TypeError("native LGM additional yield curves require a physical-ID-to-currency mapping")
    selected = {}
    for ref, code in roles.items():
        key = _text(ref, "additional yield curve ID")
        currency = _currency(code, "additional yield curve currency")
        if currency not in currencies or key in selected:
            raise ValueError("additional yield role must identify a unique curve in a modeled currency")
        selected[key] = currency
    return selected


def validate_materialized_curve_roles(market, curves, roles, asof):
    """Check actual source identities, not ID prefixes or caller-supplied digests."""
    sources = {source.curve_id: source for source in market.curves}
    for code, ref in roles:
        if (ref not in sources or sources[ref].currency != code or ref not in curves
                or not isinstance(curves[ref], DatedDiscountCurveInput)
                or curves[ref].reference_date != asof or curves[ref].source_id != ref):
            raise ValueError(f"native LGM selected curve {ref!r} does not match currency/source/asof role {code}")
        if isinstance(sources[ref], DatedCurve) and curves[ref] != sources[ref].resolve(asof):
            raise ValueError(f"native LGM selected curve {ref!r} differs from its supplied dated source")


def curve_query_horizons(refs, through: date, asof: date, additional_curve_query_dates):
    """Extend deterministic curve views without adding random-state events.

    An iterable of dates requests a common horizon for all roles. A mapping
    identifies specific physical curve IDs for their own extra query dates.
    Never interpret a query date as a fixing/payment/valuation event.
    """
    if isinstance(additional_curve_query_dates, Mapping):
        by_role = dict(additional_curve_query_dates)
        if not by_role.keys() <= set(refs):
            raise ValueError("additional curve query dates require selected physical yield curve IDs")
        global_dates = ()
    else:
        by_role = {}
        global_dates = tuple(additional_curve_query_dates)

    def validate(rows):
        dates = tuple(rows)
        if any(type(day) is not date or day < asof for day in dates):
            raise ValueError("additional curve query dates must be calendar dates on or after asof")
        return dates

    common = max((through, *validate(global_dates)))
    return {ref: max((common, *validate(by_role.get(ref, ())))) for ref in refs}


__all__ = ["additional_role_bindings", "validate_materialized_curve_roles", "curve_query_horizons"]
