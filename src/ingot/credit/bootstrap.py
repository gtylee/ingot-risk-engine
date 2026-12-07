"""Configured SpreadCDS bootstrapping from resolved credit-market inputs."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from math import exp, isfinite, log

import QuantLib as ql

from ingot.conventions.daycounts import day_counter
from ingot.credit.ore_source_bootstrap import bootstrap_ore_spread_cds
from ingot.exposure.kernels import CreditInputs


class SpreadCdsHelperSemantics(Enum):
    """Helper construction contract used for a configured SpreadCDS curve."""

    QUANTLIB = "quantlib"
    ORE = "ore"


def _qdate(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


@dataclass(frozen=True, slots=True)
class CreditSpreadQuote:
    """A decimal spread attached to a resolved year tenor."""

    tenor_years: int
    spread: float

    def __post_init__(self) -> None:
        if (isinstance(self.tenor_years, bool) or not isinstance(self.tenor_years, int)
                or self.tenor_years <= 0):
            raise ValueError("CDS tenor must be a positive integer number of years")
        if isinstance(self.spread, bool) or not isfinite(float(self.spread)) or self.spread <= 0:
            raise ValueError("CDS spread must be positive and finite")
        object.__setattr__(self, "spread", float(self.spread))


@dataclass(frozen=True, slots=True)
class CdsScheduleConvention:
    """QuantLib-resolved schedule settings supplied by the input boundary."""

    settlement_days: int
    calendar: ql.Calendar
    frequency: int
    payment_convention: int
    date_generation_rule: int
    coupon_day_counter: ql.DayCounter
    settles_accrual: bool
    pays_at_default_time: bool

    def __post_init__(self) -> None:
        if (isinstance(self.settlement_days, bool) or not isinstance(self.settlement_days, int)
                or self.settlement_days < 0):
            raise ValueError("CDS settlement days must be a nonnegative integer")
        if (self.calendar is None or self.coupon_day_counter is None
                or not isinstance(self.settles_accrual, bool)
                or not isinstance(self.pays_at_default_time, bool)):
            raise ValueError("resolved CDS schedule convention is incomplete")


@dataclass(frozen=True, slots=True)
class SpreadCdsBootstrapSpec:
    """Source-independent, explicit inputs consumed by the credit bootstrap."""

    asof: date
    curve_id: str
    obligor: str
    currency: str
    discount_curve_id: str
    curve_day_count: str
    extrapolation: bool
    recovery: float
    quotes: tuple[CreditSpreadQuote, ...]
    convention: CdsScheduleConvention
    source_digests: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if isinstance(self.asof, datetime) or not isinstance(self.asof, date):
            raise ValueError("credit curve asof must be a calendar date")
        for name in ("curve_id", "obligor", "discount_curve_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"credit {name} is required")
        currency = self.currency.upper() if isinstance(self.currency, str) else ""
        if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
            raise ValueError("credit currency must be a three-letter code")
        object.__setattr__(self, "currency", currency)
        if not isinstance(self.extrapolation, bool):
            raise ValueError("credit extrapolation must be explicit")
        if (isinstance(self.recovery, bool) or not isfinite(float(self.recovery))
                or not 0 <= self.recovery < 1):
            raise ValueError("recovery must be finite and in [0, 1)")
        object.__setattr__(self, "recovery", float(self.recovery))
        canonical_day_count = day_counter(self.curve_day_count).name()
        object.__setattr__(self, "curve_day_count", canonical_day_count)
        quotes = tuple(self.quotes)
        if (not quotes or any(not isinstance(row, CreditSpreadQuote) for row in quotes)
                or len({row.tenor_years for row in quotes}) != len(quotes)):
            raise ValueError("unique typed CDS tenor quotes are required")
        object.__setattr__(self, "quotes", quotes)
        if not isinstance(self.convention, CdsScheduleConvention):
            raise TypeError("resolved CDS schedule convention is required")
        digests = tuple((str(key), str(value)) for key, value in self.source_digests)
        if (not digests or len({key for key, _ in digests}) != len(digests)
                or any(len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value)
                       for _, value in digests)):
            raise ValueError("source SHA-256 digests are required")
        object.__setattr__(self, "source_digests", digests)


@dataclass(frozen=True)
class BootstrappedCreditCurve:
    obligor: str
    curve_id: str
    currency: str
    asof: date
    recovery: float
    day_count: str
    discount_curve_id: str
    discount_source_digest: str
    pillar_dates: tuple[date, ...]
    pillar_survival: tuple[float, ...]
    quote_residuals: tuple[float, ...]
    instrument_residuals: tuple[float, ...]
    source_digests: tuple[tuple[str, str], ...]
    extrapolation: bool

    def survival(self, dates: Sequence[date], *, obligor: str) -> tuple[float, ...]:
        if obligor != self.obligor:
            raise ValueError("credit obligor mismatch")
        if any(day < self.asof for day in dates):
            raise ValueError("survival date precedes curve asof")
        dc = day_counter(self.day_count)
        nodes = (self.asof,) + self.pillar_dates
        values = (1.0,) + self.pillar_survival
        result = []
        for day in dates:
            if day > nodes[-1] and not self.extrapolation:
                raise ValueError("survival date exceeds final pillar without extrapolation")
            if day == self.asof:
                result.append(1.0)
                continue
            right = min(max(bisect_left(nodes, day), 1), len(nodes) - 1)
            left = right - 1
            t = dc.yearFraction(_qdate(nodes[left]), _qdate(day))
            width = dc.yearFraction(_qdate(nodes[left]), _qdate(nodes[right]))
            result.append(exp(log(values[left]) + t / width *
                              (log(values[right]) - log(values[left]))))
        result = tuple(result)
        if any(not isfinite(probability) or not 0 <= probability <= 1 for probability in result):
            raise ValueError("invalid survival probability")
        return result


def bootstrap_spread_cds(spec: SpreadCdsBootstrapSpec, *,
                         discount_curves: Mapping[str, ql.YieldTermStructureHandle],
                         discount_source_digests: Mapping[str, str],
                         quote_tolerance: float = 1e-10,
                         validate_instruments: bool = True,
                         helper_semantics: SpreadCdsHelperSemantics =
                         SpreadCdsHelperSemantics.QUANTLIB) -> BootstrappedCreditCurve:
    """Bootstrap configured credit spreads using resolved curve and QL conventions."""
    if not isinstance(spec, SpreadCdsBootstrapSpec):
        raise TypeError("resolved SpreadCDS bootstrap specification required")
    if isinstance(quote_tolerance, bool) or not isfinite(float(quote_tolerance)) or \
       not 0 < quote_tolerance <= 1e-8:
        raise ValueError("quote tolerance must be finite and in (0, 1e-8]")
    if not isinstance(validate_instruments, bool):
        raise ValueError("instrument validation flag must be boolean")
    if not isinstance(helper_semantics, SpreadCdsHelperSemantics):
        raise ValueError("SpreadCDS helper semantics must be explicit and supported")
    if spec.discount_curve_id not in discount_curves:
        raise ValueError(f"missing configured discount curve {spec.discount_curve_id}")
    digest = discount_source_digests.get(spec.discount_curve_id)
    if not isinstance(digest, str) or len(digest) != 64 or \
       any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("configured discount curve source digest is required")
    discount = discount_curves[spec.discount_curve_id]
    if not isinstance(discount, ql.YieldTermStructureHandle):
        raise ValueError("configured discount curve must be a QuantLib handle")
    try:
        discount.currentLink()
    except RuntimeError as exc:
        raise ValueError("configured discount curve must be nonempty") from exc
    if _date(discount.referenceDate()) != spec.asof:
        raise ValueError("discount curve reference date must equal credit asof")

    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    try:
        settings.evaluationDate = _qdate(spec.asof)
        convention = spec.convention
        coupon_day_counter = convention.coupon_day_counter
        curve_day_counter = day_counter(spec.curve_day_count)
        if helper_semantics is SpreadCdsHelperSemantics.ORE:
            source = bootstrap_ore_spread_cds(
                spec, discount, curve_day_counter, quote_tolerance,
                validate_instruments,
            )
            pillars = source.pillar_dates
            probabilities = source.pillar_survival
            residuals = source.quote_residuals
            independent = source.instrument_residuals
            curve = source.curve
            if any(not 0 < value <= 1 for value in probabilities) or any(
                    left < right for left, right in zip(probabilities, probabilities[1:])):
                raise ValueError("survival curve must be positive and nonincreasing")
            if spec.extrapolation:
                curve.enableExtrapolation()
            return BootstrappedCreditCurve(
                spec.obligor, spec.curve_id, spec.currency, spec.asof, spec.recovery,
                curve_day_counter.name(), spec.discount_curve_id, digest, pillars,
                probabilities, residuals, independent, spec.source_digests,
                spec.extrapolation)
        helpers = []
        for quote in spec.quotes:
            helper = ql.SpreadCdsHelper(
                quote.spread, ql.Period(quote.tenor_years, ql.Years),
                convention.settlement_days, convention.calendar,
                convention.frequency, convention.payment_convention,
                convention.date_generation_rule, coupon_day_counter,
                spec.recovery, discount, convention.settles_accrual,
                convention.pays_at_default_time,
                model=ql.CreditDefaultSwap.Midpoint,
            )
            helpers.append(helper)
        helpers.sort(key=lambda helper: helper.pillarDate().serialNumber())
        pillars = tuple(_date(helper.pillarDate()) for helper in helpers)
        if len(set(pillars)) != len(pillars) or any(day <= spec.asof for day in pillars):
            raise ValueError("CDS helper pillars must be distinct and after asof")
        curve = ql.PiecewiseFlatHazardRate(
            _qdate(spec.asof), helpers, curve_day_counter, ql.IterativeBootstrap(1e-13))
        probabilities = tuple(float(curve.survivalProbability(_qdate(day))) for day in pillars)
        residuals = tuple(float(helper.impliedQuote()) - float(helper.quote().value())
                          for helper in helpers)
        if any(abs(value) > quote_tolerance for value in residuals):
            raise ValueError("CDS helper repricing exceeds quote tolerance")

        independent = []
        if validate_instruments:
            # Independently reprice premium, protection and accrual rebate legs.
            probability = ql.DefaultProbabilityTermStructureHandle(curve)
            for quote in spec.quotes:
                tenor = ql.Period(quote.tenor_years, ql.Years)
                maturity = ql.cdsMaturity(_qdate(spec.asof), tenor,
                                          convention.date_generation_rule)
                schedule = ql.Schedule(
                    _qdate(spec.asof), maturity, ql.Period(convention.frequency),
                    convention.calendar, convention.payment_convention, ql.Unadjusted,
                    convention.date_generation_rule, False)
                protection_start = convention.calendar.advance(
                    _qdate(spec.asof), convention.settlement_days, ql.Days)
                instrument = ql.CreditDefaultSwap(
                    ql.Protection.Buyer, 1.0, quote.spread, schedule,
                    convention.payment_convention, coupon_day_counter,
                    convention.settles_accrual, convention.pays_at_default_time,
                    protection_start)
                instrument.setPricingEngine(
                    ql.MidPointCdsEngine(probability, spec.recovery, discount))
                leg_balance = (instrument.couponLegNPV() + instrument.defaultLegNPV()
                               + instrument.accrualRebateNPV())
                if not isfinite(leg_balance) or abs(leg_balance) > quote_tolerance:
                    raise ValueError("independent CDS premium/protection legs do not balance")
                independent.append(float(instrument.fairSpread()) - quote.spread)
        if any(abs(value) > quote_tolerance for value in independent):
            raise ValueError("independent premium/protection repricing exceeds quote tolerance")
        if any(not 0 < probability_value <= 1 for probability_value in probabilities) or \
           any(left < right for left, right in zip(probabilities, probabilities[1:])):
            raise ValueError("survival curve must be positive and nonincreasing")
        if spec.extrapolation:
            curve.enableExtrapolation()
        return BootstrappedCreditCurve(
            spec.obligor, spec.curve_id, spec.currency, spec.asof, spec.recovery,
            curve_day_counter.name(), spec.discount_curve_id, digest, pillars,
            probabilities, residuals, tuple(independent), spec.source_digests,
            spec.extrapolation)
    finally:
        settings.evaluationDate = previous


def credit_inputs_on_dates(counterparty: BootstrappedCreditCurve,
                           own: BootstrappedCreditCurve, dates: Sequence[date],
                           *, counterparty_obligor: str, own_obligor: str,
                           clock_id: str) -> CreditInputs:
    """Sample two named curves into the existing exposure credit contract."""
    if counterparty_obligor == own_obligor or counterparty.asof != own.asof:
        raise ValueError("distinct obligors with matching credit asof are required")
    if counterparty.currency != own.currency:
        raise ValueError("credit curve currencies must match")
    if not dates or dates[0] != counterparty.asof:
        raise ValueError("credit grid must begin at curve asof")
    return CreditInputs(
        tuple(dates), counterparty.survival(dates, obligor=counterparty_obligor),
        own.survival(dates, obligor=own_obligor), counterparty.recovery, own.recovery,
        clock_id, f"SpreadCDS:{counterparty.currency}:"
        f"{counterparty.curve_id}:{counterparty.discount_curve_id}:"
        f"{counterparty.discount_source_digest}:{counterparty.source_digests}:"
        f"{own.curve_id}:{own.discount_curve_id}:"
        f"{own.discount_source_digest}:{own.source_digests}")
