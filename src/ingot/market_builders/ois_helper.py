"""One source-bound standard OIS helper factory for all raw curve routes."""
from __future__ import annotations

from datetime import date
from math import isfinite
from typing import Mapping

import QuantLib as ql

from ingot.conventions.indices import IndexOverrideSpec, make_overnight_index, resolve_index
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _bday, _date, _day_counter, _period, _source_calendar
from ingot.market_types import ResolvedOisConventionSpec


def _pillar(name: str):
    values = {key: getattr(ql.Pillar, key) for key in ("LastRelevantDate","MaturityDate","StartDate")
              if hasattr(ql.Pillar,key)}
    if name not in values:
        raise UnsupportedInputError(f"unsupported OIS pillar choice {name!r}")
    return values[name]


def build_ois_rate_helper(
    terms: ResolvedOisConventionSpec, tenor: str | ql.Period, quote,
    *, asof: date, curve_id: str, currency: str,
    projection_curve_id: str | None, discount_curve_id: str | None,
    dependency_curves: Mapping[str, ql.YieldTermStructure],
    index_overrides: Mapping[str, IndexOverrideSpec] | None = None,
    pillar_choice: str = "LastRelevantDate",
) -> tuple[ql.OISRateHelper, ql.OvernightIndex]:
    """Bind an own-projection OIS to the configured discount dependency.

    ORE's QuantExt::OISRateHelper supports either unknown projection or
    unknown discount, but the exposed QuantLib-Python helper *always*
    clones its index onto the curve being bootstrapped. An external
    projection must therefore reject rather than be silently discarded.
    """
    if not isinstance(terms, ResolvedOisConventionSpec):
        raise TypeError("resolved OIS convention required")
    projection_id = projection_curve_id or curve_id
    discount_id = discount_curve_id or curve_id
    if projection_id != curve_id:
        if discount_id != curve_id:
            raise UnsupportedInputError("OIS has both external discount and projection curves; nothing to solve for")
        raise UnsupportedInputError(
            f"OIS curve {curve_id!r} external projection {projection_id!r} requires solve-for-discount "
            "not supported by QuantLib-Python OISRateHelper")
    discount = ql.YieldTermStructureHandle()
    if discount_id != curve_id:
        dependency = dependency_curves.get(discount_id)
        if not isinstance(dependency, ql.YieldTermStructure):
            raise UnsupportedInputError(
                f"OIS curve {curve_id!r} requires selected discount curve {discount_id!r}")
        if dependency.referenceDate() != _date(asof):
            raise UnsupportedInputError("OIS discount dependency has a different reference date")
        discount = ql.YieldTermStructureHandle(dependency)

    try:
        canonical = resolve_index(terms.index_name)
        override = (index_overrides or {}).get(canonical.name)
        if not canonical.overnight or canonical.currency != currency:
            raise ValueError("overnight index does not match selected curve currency")
        index = make_overnight_index(canonical.name,override=override)
    except ValueError as exc:
        raise UnsupportedInputError(
            f"unsupported OIS index {terms.index_name!r} in {terms.identifier!r}: {exc}") from exc
    frequency = {"annual": ql.Annual, "semiannual": ql.Semiannual,
                 "quarterly": ql.Quarterly, "monthly": ql.Monthly,
                 "once": ql.Once}.get(terms.payment_frequency.strip().casefold())
    rule = {"forward": ql.DateGeneration.Forward, "backward": ql.DateGeneration.Backward,
            "zero": ql.DateGeneration.Zero}.get(terms.rule.strip().casefold())
    if frequency is None or rule is None:
        raise UnsupportedInputError(f"unsupported OIS frequency/rule in {terms.identifier!r}")
    if (any(type(value) is not int or value < 0 for value in
            (terms.spot_lag, terms.payment_lag, terms.rate_cutoff))
            or type(terms.end_of_month) is not bool):
        raise UnsupportedInputError("OIS lags, rate cutoff and EOM must have resolved source types")

    # The pinned native QuantExt OISRateHelper initializeDates() uses
    # MakeOIS's index calendars and ModifiedFollowing accrual conventions.
    # FixedCalendar/FixedConvention are parsed by OisConvention, but their
    # application is explicitly commented out there. Validate the source
    # strings but do not invent a different schedule. RateCutoff is also
    # parsed, but not passed from YieldCurve::addOISs to its helper.
    _source_calendar(terms.fixed_calendar, fallback=index.fixingCalendar())
    _bday(terms.fixed_convention)
    payment_calendar = _source_calendar(terms.payment_calendar, fallback=index.fixingCalendar())
    period = _period(tenor) if isinstance(tenor,str) else tenor
    if not isinstance(period,ql.Period) or period.length() <= 0:
        raise UnsupportedInputError("OIS requires a positive tenor-based maturity")
    quoted_value = quote.value() if isinstance(quote,ql.QuoteHandle) else quote
    if not isfinite(float(quoted_value)):
        raise UnsupportedInputError("OIS requires a finite source quote")
    helper = ql.OISRateHelper(
        terms.spot_lag, period, quote, index, discount,
        telescopicValueDates=True,
        paymentLag=terms.payment_lag,
        paymentConvention=_bday(terms.payment_convention),
        paymentFrequency=frequency, paymentCalendar=payment_calendar,
        pillar=_pillar(pillar_choice),
        averagingMethod=ql.RateAveraging.Compound,
        endOfMonth=terms.end_of_month,
        fixedCalendar=index.fixingCalendar(),
        rule=rule,
        convention=ql.ModifiedFollowing,
        fixedDayCount=_day_counter(terms.fixed_day_counter),
    )
    return helper,index
