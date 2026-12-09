"""Runtime receipt for request-scoped reuse of QuantLib-resolved economics.

QL calendar implementations share mutable added/removed holiday sets across
handles. A typed source calendar token alone cannot bind their current
behavior. In particular LIBOR's public fixing calendar does not expose its
hidden settlement/financial-centre joint calendar.

Use the conservative superset of all exported primitive calendar market
variants, not a currency guess. Fresh explicit joint calendars have no
persistent local amendments: their primitive components are covered here.
Bespoke calendars are not accepted by the native source convention registry.
Unrelated amendments therefore also invalidate this reuse receipt.
"""
from __future__ import annotations

from functools import lru_cache

import QuantLib as ql

from ingot.errors import UnsupportedAnalyticsError
from ingot.provenance.canonical import canonical_digest


@lru_cache(maxsize=1)
def _calendar_variants() -> tuple[tuple[str, str, int | None], ...]:
    """Discover actual exported constructor variants, retaining no QL handles."""
    entries = []
    for name in dir(ql):
        cls = getattr(ql, name)
        if (not isinstance(cls, type) or cls is ql.Calendar
                or not issubclass(cls, ql.Calendar) or name in {"JointCalendar", "BespokeCalendar"}):
            continue
        market_ids = tuple(sorted((key, value) for key, value in vars(cls).items()
                                  if not key.startswith("_") and type(value) is int))
        candidates = market_ids or (("default", None),)
        entries.extend((name, label, value) for label, value in candidates)
    if not entries:
        raise UnsupportedAnalyticsError("cannot enumerate QuantLib primitive calendar implementations")
    return tuple(entries)


def quantlib_runtime_identity() -> str:
    """Hash actual mutable calendar state, version and relevant QL flags.

    Do not hash the ambient evaluation date: native requests explicitly bind
    asof and their QL workers scope/restore it. Do not hash global fixing
    histories: native evaluation already binds explicit request fixings and
    isolates history during pricing. This receipt is an in-process reuse
    guard, not a substitute for source-specific independent numerical parity
    or for serializing concurrent external QL mutation.
    """
    if not all(callable(getattr(ql.Calendar, attr, None))
               for attr in ("addedHolidays", "removedHolidays")):
        raise UnsupportedAnalyticsError(
            "incremental reuse requires observable QuantLib calendar amendments")
    receipts = []
    for cls_name, market_name, variant in _calendar_variants():
        constructor = getattr(ql, cls_name)
        try:
            calendar = constructor() if variant is None else constructor(variant)
            added = tuple(sorted(day.serialNumber() for day in calendar.addedHolidays()))
            removed = tuple(sorted(day.serialNumber() for day in calendar.removedHolidays()))
            receipts.append((cls_name, market_name, calendar.name(), added, removed))
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            raise UnsupportedAnalyticsError(
                f"cannot bind QuantLib calendar runtime {cls_name}/{market_name}") from exc
    settings = ql.Settings.instance()
    return canonical_digest((
        "quantlib-incremental-runtime-v1", ql.__version__, tuple(receipts),
        ql.IborCoupon.usingAtParCoupons(),
        settings.includeReferenceDateEvents,
        settings.includeTodaysCashFlows,
        settings.enforcesTodaysHistoricFixings,
    ))


__all__ = ["quantlib_runtime_identity"]
