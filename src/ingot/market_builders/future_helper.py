"""Exact QL source futures helpers and scoped realized overnight observations."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from math import isfinite

import QuantLib as ql

from ingot.cashflows.amounts import simple_forward_from_discounts
from ingot.conventions.indices import make_index, resolve_index_from_map
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _period, _source_calendar
from ingot.market_builders.helper_pillars import ql_pillar_choice


def future_dates(terms, quote, index):
    """Pinned ORE getOiFutureStartEndDate/getMmFutureExpiryDate."""
    future = quote.future
    if future is None or not 1901 <= future.expiry_year <= 2199 or not 1 <= future.expiry_month <= 12:
        raise UnsupportedInputError("future quote requires resolved expiry month/year")
    reference = ql.Date(1, future.expiry_month, future.expiry_year)
    if future.overnight:
        tenor = _period(quote.tenor)
        if tenor.length() <= 0 or tenor.units() not in {ql.Months, ql.Years}:
            raise UnsupportedInputError("overnight future tenor must be in months or years")
        if terms.date_rule == "IMM":
            start, end = ql.IMM.nextDate(reference - tenor, False), ql.IMM.nextDate(reference, False)
        elif terms.date_rule == "FirstDayOfMonth":
            calendar = _source_calendar(terms.calendar, fallback=index.fixingCalendar())
            end = calendar.adjust(reference + ql.Period(1, ql.Months), ql.Following)
            start = calendar.adjust(end - tenor, ql.Following)
        else:
            raise UnsupportedInputError("unsupported overnight future date generation rule")
    else:
        if terms.date_rule == "IMM":
            start = ql.IMM.nextDate(reference, False)
        elif terms.date_rule == "SecondThursday":
            start = ql.Date.nthWeekday(2, ql.Thursday, reference.month(), reference.year())
        else:
            raise UnsupportedInputError("unsupported term future date generation rule")
        end = index.maturityDate(start)
    if start >= end:
        raise UnsupportedInputError("future contract dates are degenerate")
    return start, end


def _index(spec, terms, handle=None):
    definition = resolve_index_from_map(terms.index_name, overrides=spec.index_overrides)
    if definition.currency != spec.currency:
        raise UnsupportedInputError("selected future index currency differs from curve")
    return make_index(terms.index_name, forwarding_curve=handle,
                      override=spec.index_overrides.get(terms.index_name))


def _expired(quote, asof, start, end):
    return end <= asof if quote.future.overnight else start < asof


def _needed_history(index, terms, asof, start, end):
    calendar = index.fixingCalendar()
    current = start
    fixing = calendar.adjust(start, ql.Preceding)
    required = []
    if terms.netting_type == "Compounding":
        if asof <= start:
            return ()
        stop = min(calendar.adjust(asof), end)
        while current < stop:
            required.append(fixing)
            fixing = current = calendar.advance(current, 1, ql.Days)
    else:
        while current < end and fixing < asof:
            required.append(fixing)
            fixing = current = calendar.advance(current, 1, ql.Days)
    return tuple(required)


@contextmanager
def _exact_history(index, fixing_values):
    original = index.timeSeries()
    rows = tuple(zip(original.dates(), original.values()))
    primary_error = None
    try:
        # The helper clone shares the actual QL index name. Never inherit
        # a caller's unrelated history; only explicitly sourced fixes may
        # affect the calibration, including a published same-day fixing.
        index.clearFixings()
        if fixing_values:
            index.addFixings(list(fixing_values), list(fixing_values.values()))
        yield
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        try:
            index.clearFixings()
            if rows:
                # A request-scoped calendar can make an ambient fixing date
                # invalid for the duration of this scope. QuantLib validates
                # dates even when forceOverwrite=True, so temporarily restore
                # only those saved dates as business days while replaying the
                # exact journal, then put the scoped calendar state back.
                calendar = index.fixingCalendar()
                invalid_days = [day for day, _ in rows if not index.isValidFixingDate(day)]
                try:
                    for day in invalid_days:
                        calendar.removeHoliday(day)
                    index.addFixings([row[0] for row in rows], [row[1] for row in rows])
                finally:
                    for day in invalid_days:
                        calendar.addHoliday(day)
        except BaseException as restore_error:
            if primary_error is None:
                raise
            primary_error.add_note(
                f"QuantLib fixing-history restoration also failed: {restore_error!r}")


@contextmanager
def source_future_history(asof, spec, quotes):
    """Install only explicitly sourced past observations for this bootstrap."""
    q_asof = ql.Date.from_date(asof)
    by_id = {item.quote_id: item for item in spec.quote_specs}
    histories = {}
    for segment in spec.helper_segments:
        terms = segment.future
        if terms is None or not resolve_index_from_map(terms.index_name, overrides=spec.index_overrides).overnight:
            continue
        index = _index(spec, terms)
        _, values = histories.setdefault(index.name(), (index, {}))
        for key in segment.quote_ids:
            if key not in quotes:
                continue
            quote = by_id[key]
            start, end = future_dates(terms, quote, index)
            if _expired(quote, q_asof, start, end):
                continue
            for day in _needed_history(index, terms, q_asof, start, end):
                value = spec.calibration_fixings.get((terms.index_name, day.to_date()))
                if value is None or not isfinite(value):
                    raise UnsupportedInputError(f"overnight future missing source fixing {terms.index_name} {day}")
                if values.setdefault(day, float(value)) != value:
                    raise UnsupportedInputError("selected overnight future histories conflict")
            # Native OvernightIndexFuture consumes an available source
            # fixing for today, but forecasts it when absent. For a
            # compounded future the same-day observation is consulted only
            # once the accrual period has begun.
            if (index.fixingCalendar().isBusinessDay(q_asof)
                    and start <= q_asof < end
                    and (terms.netting_type != "Compounding" or start < q_asof)):
                value = spec.calibration_fixings.get((terms.index_name, asof))
                if value is not None:
                    if not isfinite(value) or values.setdefault(q_asof, float(value)) != value:
                        raise UnsupportedInputError("selected overnight future same-day fixing is invalid")
    with ExitStack() as stack:
        for index, values in histories.values():
            stack.enter_context(_exact_history(index, values))
        yield


def build_source_future_helper(spec, segment, quote, value, forwarding, asof):
    """Native QL receives the explicit source contract and price-point quote."""
    terms = segment.future
    if (terms is None or quote.future is None
            or segment.projection_curve not in {None, spec.curve_id}
            or not isfinite(value) or value <= 0):
        raise UnsupportedInputError("selected future source helper inputs are invalid")
    index = _index(spec, terms, forwarding)
    overnight = isinstance(index, ql.OvernightIndex)
    if overnight != quote.future.overnight:
        raise UnsupportedInputError("future quote instrument differs from selected index")
    start, end = future_dates(terms, quote, index)
    if _expired(quote, ql.Date.from_date(asof), start, end):
        return None, index
    if overnight:
        # Native ORE produces no usable single maturity pillar for this helper.
        if ql_pillar_choice(segment.pillar_choice) != ql.Pillar.LastRelevantDate:
            raise UnsupportedInputError("overnight future requires LastRelevantPillarDate")
        methods = {"Averaging": ql.RateAveraging.Simple, "Compounding": ql.RateAveraging.Compound}
        if terms.netting_type not in methods:
            raise UnsupportedInputError("unsupported overnight future netting type")
        helper = ql.OvernightIndexFutureRateHelper(
            ql.QuoteHandle(ql.SimpleQuote(value)), start, end, index,
            ql.QuoteHandle(), methods[terms.netting_type], ql_pillar_choice(segment.pillar_choice),
        )
    else:
        if _period(quote.tenor) != index.tenor():
            raise UnsupportedInputError("money-market future tenor differs from selected term index")
        helper = ql.FuturesRateHelper(
            value, start, index, 0., ql.Futures.IMM if terms.date_rule == "IMM" else ql.Futures.Custom,
        )
        if helper.pillarDate() != helper.maturityDate():
            raise UnsupportedInputError("term future helper cannot represent selected pillar policy")
    return helper, index


def future_contract_price(spec, segment, quote, curve, asof):
    """Independent explicit rate accumulation; no ambient QL history lookup."""
    terms = segment.future
    index = _index(spec, terms)
    start, end = future_dates(terms, quote, index)
    dc = index.dayCounter()
    accrual = float(dc.yearFraction(start, end))
    if not quote.future.overnight:
        rate = simple_forward_from_discounts(curve.discount(start), curve.discount(end), accrual)
        return 100. * (1. - rate)
    calendar = index.fixingCalendar()
    today = ql.Date.from_date(asof)
    current, fixing = start, calendar.adjust(start, ql.Preceding)

    def realized(day):
        try:
            return spec.calibration_fixings[terms.index_name, day.to_date()]
        except KeyError as exc:
            raise UnsupportedInputError(f"missing source overnight fixing {terms.index_name} {day}") from exc

    if terms.netting_type == "Averaging":
        total = 0.
        while current < end:
            nxt = calendar.advance(current, 1, ql.Days)
            observed_today = (fixing == today and
                              (terms.index_name, today.to_date()) in spec.calibration_fixings)
            rate = (realized(fixing) if fixing < today or observed_today else
                    simple_forward_from_discounts(curve.discount(fixing), curve.discount(nxt),
                                                  float(dc.yearFraction(fixing, nxt))))
            total += rate * float(dc.yearFraction(current, min(nxt, end)))
            current = fixing = nxt
        rate = total / accrual
    elif terms.netting_type == "Compounding":
        product = 1.
        forward_start = start
        if today > start:
            forward_start = calendar.adjust(today, ql.Following)
            while current < forward_start:
                nxt = calendar.advance(current, 1, ql.Days)
                product *= 1. + realized(fixing) * float(dc.yearFraction(current, nxt))
                current = fixing = nxt
            if (forward_start == today and today < end
                    and (terms.index_name, today.to_date()) in spec.calibration_fixings):
                tomorrow = calendar.advance(today, 1, ql.Days)
                product *= 1. + realized(today) * float(dc.yearFraction(today, tomorrow))
                forward_start = tomorrow
        product /= curve.discount(end) / curve.discount(forward_start)
        rate = (product - 1.) / accrual
    else:
        raise UnsupportedInputError("unsupported overnight future netting type")
    return 100. * (1. - rate)


def verify_source_future_prices(asof, spec, curve, rows):
    by_id = {quote.quote_id: quote for quote in spec.quote_specs}
    future_segments = {key: segment for segment in spec.helper_segments if segment.future is not None
                       for key in segment.quote_ids}
    for key, value, *_ in rows:
        if key in future_segments:
            implied = future_contract_price(spec, future_segments[key], by_id[key], curve, asof)
            if not isfinite(implied) or abs(implied - value) > 1e-8:
                raise ArithmeticError(f"independent future price repricing failed at {key}")
