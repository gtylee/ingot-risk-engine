"""QuantLib par instruments and latest-relevant dates for bounded rate curves."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import QuantLib as ql

from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.conventions.indices import IndexOverrideSpec, make_index
from ingot.sensitivity.par_conversion import ParConversionError
from ingot.risk_factors import RiskFactorKey


@dataclass(frozen=True, slots=True)
class RateParInstrument:
    key: RiskFactorKey
    tenor: str
    instrument: Literal["DEP", "FRA", "OIS", "IRS"]
    convention_id: str
    currency: str
    index_name: str
    single_curve: bool
    fixed_calendar: ql.Calendar | None = None
    fixed_tenor: ql.Period | None = None
    fixed_convention: int | None = None
    fixed_day_count: ql.DayCounter | None = None
    index_override: IndexOverrideSpec | None = None
    deposit_calendar: ql.Calendar | None = None
    deposit_day_count: ql.DayCounter | None = None
    deposit_convention: int | None = None
    deposit_settlement_days: int | None = None
    deposit_eom: bool | None = None
    # ORE ParConversion may select a named discount index for a term curve
    # helper (e.g. USD-FedFunds for USD-LIBOR).  Keep this distinct from the
    # CAM discount curve selected by the helper currency.
    discount_curve_name: str | None = None


@contextmanager
def _par_todays_fixing(index: ql.IborIndex, today: ql.Date, observed: float | None):
    """Scope one helper's selected as-of fixing and restore QuantLib history."""

    settings = ql.Settings.instance()
    enforce = settings.enforcesTodaysHistoricFixings
    history = index.timeSeries()
    dates, values = list(history.dates()), list(history.values())
    removed = today in dates
    try:
        settings.enforcesTodaysHistoricFixings = False
        if removed:
            index.clearFixings()
            remaining = [(d, value) for d, value in zip(dates, values) if d != today]
            if remaining:
                index.addFixings(*zip(*remaining), True)
        if observed is not None:
            index.addFixing(today, observed, True)
        yield
    finally:
        if removed or observed is not None:
            index.clearFixings()
            if dates:
                index.addFixings(dates, values, True)
        settings.enforcesTodaysHistoricFixings = enforce


def _without_todays_fixing(index: ql.IborIndex, today: ql.Date):
    return _par_todays_fixing(index, today, None)


def par_rate_and_pillar(spec: RateParInstrument, asof: ql.Date,
                        discount: ql.YieldTermStructure,
                        forwarding: ql.YieldTermStructure,
                        *, at_par: bool, value: bool = True,
                        native_ore_index_binding: bool = False,
                        todays_fixing: float | None = None) -> tuple[float, ql.Date]:
    """Quote and latest relevant date with ORE par-helper conventions.

    ORE's Deposit uses the selected index's conventions with the configured
    deposit tenor (not the index's own maturity tenor). Its OIS helper uses
    QuantLib MakeOIS defaults; only the configured overnight index is used.
    Its IRS helper overrides settlement, fixed leg terms and both calendars.
    The last IBOR coupon's forecast end may extend beyond the payment date.
    """
    term = ql.Period(spec.tenor)
    dh = ql.YieldTermStructureHandle(discount)
    fh = ql.YieldTermStructureHandle(forwarding)
    index = (make_index(spec.index_name, forwarding_curve=fh, override=spec.index_override)
             if spec.index_name else None)
    if index is not None and index.currency().code() != spec.currency:
        raise ParConversionError("par helper index currency differs from its selected curve")
    if spec.instrument == "DEP":
        if index is not None:
            calendar, days, convention, eom, dc = (
                index.fixingCalendar(), index.fixingDays(), index.businessDayConvention(),
                index.endOfMonth(), index.dayCounter())
        else:
            calendar, days, convention, eom, dc = (
                spec.deposit_calendar, spec.deposit_settlement_days, spec.deposit_convention,
                spec.deposit_eom, spec.deposit_day_count)
        if any(item is None for item in (calendar, days, convention, eom, dc)):
            raise ParConversionError("par deposit has unresolved conventions")
        start = calendar.advance(calendar.adjust(asof), days, ql.Days)
        end = calendar.advance(start, term, convention, eom)
        quote = ((forwarding.discount(start) / forwarding.discount(end) - 1)
                 / dc.yearFraction(start, end)) if value else 0.0
        return quote, end
    if index is None:
        raise ParConversionError("par swap has no resolved index")
    if spec.instrument == "FRA":
        # ORE's FRA par helper takes the configured tenor as the FRA end
        # date, so a 1Y quote on a 3M index is a 9M x 12M FRA.
        if term.units() not in (ql.Months, ql.Years) or index.tenor().units() != ql.Months:
            raise ParConversionError("par FRA requires month/year term and monthly index tenor")
        if term <= index.tenor():
            raise ParConversionError("par FRA tenor must exceed its index tenor")
        calendar = index.fixingCalendar()
        adjusted_asof = calendar.adjust(asof)
        spot = index.valueDate(adjusted_asof)
        start = calendar.advance(spot, term - index.tenor(),
                                 index.businessDayConvention(), index.endOfMonth())
        pillar = index.maturityDate(start)
        if not value:
            return 0.0, pillar
        with _par_todays_fixing(index, asof, todays_fixing):
            return float(index.fixing(index.fixingDate(start))), pillar
    if spec.instrument == "OIS":
        if not isinstance(index, ql.OvernightIndex):
            raise ParConversionError("par OIS requires a configured overnight index")
        swap = ql.MakeOIS(term, index, 0.0, telescopicValueDates=True,
                          discountingTermStructure=dh)
        pillar = swap.maturityDate()
    elif spec.instrument == "IRS":
        if ((isinstance(index, ql.OvernightIndex) and not native_ore_index_binding) or any(
                item is None for item in (spec.fixed_tenor, spec.fixed_day_count,
                                          spec.fixed_convention, spec.fixed_calendar))):
            raise ParConversionError("par IRS requires a term index and fixed conventions")
        swap = ql.MakeVanillaSwap(
            term, index, 0.0, settlementDays=index.fixingDays(),
            fixedLegDayCount=spec.fixed_day_count, fixedLegTenor=spec.fixed_tenor,
            fixedLegConvention=spec.fixed_convention,
            fixedLegTerminationDateConvention=spec.fixed_convention,
            fixedLegCalendar=spec.fixed_calendar, floatingLegCalendar=spec.fixed_calendar,
            discountingTermStructure=dh, atParCoupons=at_par,
        )
        coupon = ql.as_floating_rate_coupon(swap.floatingLeg()[-1])
        _, end, _ = ql_ibor_coupon_projection_period(
            index, coupon.fixingDate(), coupon.accrualEndDate(),
            fixing_days=coupon.fixingDays(), at_par=at_par, in_arrears=coupon.isInArrears())
        pillar = max(swap.maturityDate(), end)
    else:
        raise ParConversionError("unsupported par rate instrument")
    if not value:
        return 0.0, pillar
    with _par_todays_fixing(index, asof, todays_fixing):
        return float(swap.fairRate()), pillar
