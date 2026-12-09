"""Source-faithful standard term swap/FRA QuantLib helper construction."""
from __future__ import annotations

import QuantLib as ql

from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _bday, _day_counter, _source_calendar
from ingot.market_builders.helper_pillars import ql_pillar_choice


def fixed_frequency(name):
    values = {
        "annual": ql.Annual, "semiannual": ql.Semiannual,
        "everyfourthmonth": ql.EveryFourthMonth, "quarterly": ql.Quarterly,
        "bimonthly": ql.Bimonthly, "monthly": ql.Monthly,
        "everyfourthweek": ql.EveryFourthWeek, "biweekly": ql.Biweekly,
        "weekly": ql.Weekly, "daily": ql.Daily,
    }
    try:
        return values[name.strip().replace(" ", "").casefold()]
    except KeyError as exc:
        raise UnsupportedInputError(f"unsupported term helper frequency {name!r}") from exc


def build_term_swap_helper(quote, tenor, index, discount, terms, *,
                           pillar_choice="LastRelevantDate", at_par_coupons=True):
    """ORE addSwaps leaves settlementDays null, using the index value date.

    Passing the same numeric fixing lag explicitly changes the calendar path:
    MakeVanillaSwap advances the fixed calendar instead of index.valueDate.
    This matters when fixing and fixed calendars differ on a holiday.
    """
    if terms.float_frequency:
        raise UnsupportedInputError(
            "configured FloatFrequency selects ORE SubPeriodsSwapHelper; "
            "standard QuantLib SwapRateHelper would price different coupons"
        )
    calendar = _source_calendar(terms.fixed_calendar, fallback=index.fixingCalendar())
    convention = _bday(terms.fixed_convention) if terms.fixed_convention else index.businessDayConvention()
    return ql.SwapRateHelper(
        quote, tenor, calendar, fixed_frequency(terms.fixed_frequency), convention,
        _day_counter(terms.fixed_day_counter), index, ql.QuoteHandle(),
        ql.Period(0, ql.Days), discount, ql.nullInt(),
        ql_pillar_choice(pillar_choice), ql.Date(), False, not at_par_coupons,
    )


def build_term_fra_helper(quote, start, index, *, pillar_choice="LastRelevantDate"):
    """Pinned ORE FraRateHelper selects the named index and indexed FRA coupon."""
    return ql.FraRateHelper(quote, start, index, ql_pillar_choice(pillar_choice), ql.Date(), True)
