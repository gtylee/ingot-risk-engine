"""QuantLib construction and independent repricing for EUR swap curve inputs."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

try:
    import QuantLib as ql
except ImportError as exc:
    raise RuntimeError("QuantLib-Python is required for the EUR swap curve builder") from exc

from ingot.errors import UnsupportedInputError


@dataclass(frozen=True, slots=True)
class EurBootstrapQuote:
    kind: str
    source_id: str
    tenor: str
    rate: float

    def __post_init__(self) -> None:
        if self.kind not in {"Deposit", "OIS", "Swap"}:
            raise UnsupportedInputError(f"unsupported EUR bootstrap helper type {self.kind!r}")
        if not self.source_id or not self.tenor or not isfinite(self.rate):
            raise UnsupportedInputError("invalid EUR bootstrap quote input")


@dataclass(frozen=True, slots=True)
class EurBootstrapCurve:
    curve: ql.YieldTermStructure
    knots: tuple[tuple[date, float], ...]
    quote_ids: tuple[str, ...]
    residuals: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class EurSwapBootstrap:
    discount: EurBootstrapCurve
    projection: EurBootstrapCurve


def _qdate(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _discount_quotes(asof: date, quotes: tuple[EurBootstrapQuote, ...],
                     rates: dict[str, float]) -> EurBootstrapCurve:
    overnight = ql.Eonia()
    helpers = []
    for quote in quotes:
        if quote.kind == "Deposit":
            helper = ql.DepositRateHelper(
                rates[quote.source_id], ql.Period(quote.tenor), 0,
                overnight.fixingCalendar(), overnight.businessDayConvention(),
                overnight.endOfMonth(), overnight.dayCounter())
        elif quote.kind == "OIS":
            helper = ql.OISRateHelper(
                2, ql.Period(quote.tenor), rates[quote.source_id], overnight,
                paymentLag=1, paymentConvention=ql.Following,
                paymentFrequency=ql.Annual, paymentCalendar=ql.TARGET(),
                endOfMonth=False, fixedCalendar=ql.TARGET(), lockoutDays=0,
                rule=ql.DateGeneration.Backward, convention=ql.Following,
                fixedDayCount=ql.Actual360())
        else:
            raise UnsupportedInputError("EUR discount curve accepts only deposit and OIS helpers")
        helpers.append(helper)

    curve = ql.PiecewiseLogLinearDiscount(
        _qdate(asof), helpers, ql.Actual365Fixed(), ql.IterativeBootstrap(1e-12))
    curve.discount(curve.maxDate())
    # The source's long projection swaps extend beyond the OIS strip.
    curve.enableExtrapolation()
    handle = ql.YieldTermStructureHandle(curve)
    residuals = []
    for quote, helper in zip(quotes, helpers):
        if quote.kind == "Deposit":
            start, end = helper.earliestDate(), helper.maturityDate()
            rate = ((curve.discount(start) / curve.discount(end) - 1.0)
                    / overnight.dayCounter().yearFraction(start, end))
        else:
            start = ql.TARGET().advance(_qdate(asof), 2, ql.Days)
            end = start + ql.Period(quote.tenor)
            schedule = ql.Schedule(
                start, end, ql.Period(1, ql.Years), ql.TARGET(),
                ql.Following, ql.Following, ql.DateGeneration.Backward, False)
            swap = ql.OvernightIndexedSwap(
                ql.OvernightIndexedSwap.Payer, 1.0, schedule,
                rates[quote.source_id], ql.Actual360(), ql.Eonia(handle),
                0.0, 1, ql.Following, ql.TARGET(), False,
                ql.RateAveraging.Compound, ql.nullInt(), 0)
            swap.setPricingEngine(ql.DiscountingSwapEngine(handle))
            rate = swap.fairRate()
        residual = float(rate - rates[quote.source_id])
        if abs(residual) > 1e-10:
            raise UnsupportedInputError(
                f"EUR overnight contractual reprice failed for {quote.source_id}: {residual}")
        residuals.append((quote.source_id, residual))
    knots = tuple((date(d.year(), d.month(), d.dayOfMonth()), float(curve.discount(d)))
                  for d in curve.dates())
    return EurBootstrapCurve(curve, knots, tuple(q.source_id for q in quotes), tuple(residuals))


def _projection_quotes(asof: date, quotes: tuple[EurBootstrapQuote, ...],
                        rates: dict[str, float],
                        discount_curve: ql.YieldTermStructure) -> EurBootstrapCurve:
    discount_handle = ql.YieldTermStructureHandle(discount_curve)
    forwarding_handle = ql.RelinkableYieldTermStructureHandle()
    index = ql.Euribor6M(forwarding_handle)
    helpers = []
    for quote in quotes:
        if quote.kind == "Deposit":
            helper = ql.DepositRateHelper(rates[quote.source_id], index)
        elif quote.kind == "Swap":
            helper = ql.SwapRateHelper(
                rates[quote.source_id], ql.Period(quote.tenor), ql.TARGET(),
                ql.Annual, ql.ModifiedFollowing,
                ql.Thirty360(ql.Thirty360.USA), index, ql.QuoteHandle(),
                ql.Period(0, ql.Days), discount_handle)
        else:
            raise UnsupportedInputError("EUR projection curve accepts only deposit and swap helpers")
        helpers.append(helper)
    curve = ql.PiecewiseLogLinearDiscount(_qdate(asof), helpers, ql.Actual365Fixed())
    curve.discount(curve.maxDate())
    forwarding_handle.linkTo(curve)
    residuals = []
    for quote, helper in zip(quotes, helpers):
        if quote.kind == "Deposit":
            start, end = helper.earliestDate(), helper.maturityDate()
            rate = ((curve.discount(start) / curve.discount(end) - 1.0)
                    / index.dayCounter().yearFraction(start, end))
        else:
            start = ql.TARGET().advance(_qdate(asof), 2, ql.Days)
            end = start + ql.Period(quote.tenor)
            fixed_schedule = ql.Schedule(
                start, end, ql.Period(1, ql.Years), ql.TARGET(),
                ql.ModifiedFollowing, ql.ModifiedFollowing,
                ql.DateGeneration.Backward, False)
            float_schedule = ql.Schedule(
                start, end, ql.Period(6, ql.Months), ql.TARGET(),
                ql.ModifiedFollowing, ql.ModifiedFollowing,
                ql.DateGeneration.Backward, False)
            swap = ql.VanillaSwap(
                ql.VanillaSwap.Payer, 1.0, fixed_schedule, rates[quote.source_id],
                ql.Thirty360(ql.Thirty360.USA), float_schedule,
                ql.Euribor6M(forwarding_handle), 0.0, ql.Actual360(),
                ql.ModifiedFollowing, False)
            swap.setPricingEngine(ql.DiscountingSwapEngine(discount_handle))
            rate = swap.fairRate()
        residual = float(rate - rates[quote.source_id])
        if abs(residual) > 1e-10:
            raise UnsupportedInputError(
                f"EUR Euribor6M contractual reprice failed for {quote.source_id}: {residual}")
        residuals.append((quote.source_id, residual))
    knots = tuple((date(d.year(), d.month(), d.dayOfMonth()), float(curve.discount(d)))
                  for d in curve.dates())
    return EurBootstrapCurve(curve, knots, tuple(q.source_id for q in quotes), tuple(residuals))


def build_eur_swap_bootstrap(
    asof: date,
    discount_quotes: tuple[EurBootstrapQuote, ...],
    projection_quotes: tuple[EurBootstrapQuote, ...],
) -> EurSwapBootstrap:
    """Build and independently reprice the validated deposit/OIS and deposit/swap inputs."""
    if not isinstance(asof, date):
        raise UnsupportedInputError("EUR curve bootstrap as-of must be a calendar date")
    if (not discount_quotes or not projection_quotes
            or any(not isinstance(q, EurBootstrapQuote) for q in discount_quotes + projection_quotes)):
        raise UnsupportedInputError("typed EUR bootstrap quotes are required")
    rates = {quote.source_id: quote.rate for quote in discount_quotes + projection_quotes}
    if len(rates) != len(discount_quotes) + len(projection_quotes):
        raise UnsupportedInputError("duplicate EUR bootstrap quote identity")
    settings = ql.Settings.instance()
    previous_date = settings.evaluationDate
    settings.evaluationDate = _qdate(asof)
    try:
        discount = _discount_quotes(asof, discount_quotes, rates)
        projection = _projection_quotes(
            asof, projection_quotes, rates, discount.curve)
        return EurSwapBootstrap(discount, projection)
    finally:
        settings.evaluationDate = previous_date


__all__ = ["EurBootstrapQuote", "EurBootstrapCurve", "EurSwapBootstrap",
           "build_eur_swap_bootstrap"]
