"""Bounded fixed-coupon convertible terms and immediate call/put rights."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from ingot.cashflows.schedules import ScheduleCoupon, _calendar, _convention, compile_schedule
from ingot.domain.validation import _date, _positive, _text
from ingot.errors import UnsupportedInputError
from ingot.products.bond_terms import BondContract
from ingot.products.callable_bond_terms import BondExercise


@dataclass(frozen=True, slots=True)
class ConvertibleSoftCall:
    """One immediate issuer call conditional on a one-date stock trigger.

    QuantLib's threshold is ``trigger_ratio * redemption_per100 /
    conversion_ratio_per100``; exercise at that node may trigger immediate
    conversion. No advance notice, N-of-M history or make-whole uplift.
    """

    exercise: BondExercise
    trigger_ratio: float
    observations_required: int = 1
    observation_window: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.exercise, BondExercise) or self.exercise.exercise_type != "Call":
            raise ValueError("convertible soft call requires an issuer Call exercise")
        _positive(self.trigger_ratio, "soft-call trigger ratio")
        if (type(self.observations_required) is not int or self.observations_required != 1
                or type(self.observation_window) is not int or self.observation_window != 1):
            raise UnsupportedInputError("convertible soft call supports only a single spot observation (1-of-1)")
        object.__setattr__(self, "trigger_ratio", float(self.trigger_ratio))


ConvertibleCallability = BondExercise | ConvertibleSoftCall


def redemption_exercise(event: ConvertibleCallability) -> BondExercise:
    return event.exercise if isinstance(event, ConvertibleSoftCall) else event


@dataclass(frozen=True, slots=True)
class ConvertibleBondContract:
    """Whole physical conversion of a fixed-coupon bullet bond.

    ``exercise_date`` is final adjusted maturity, including for early styles.
    European has that date alone; American declares a two-date inclusive
    window and Bermudan strictly ordered conversion dates, both ending at
    maturity. All delivery is immediate at the respective exercise time;
    ``conversion_settlement_date`` records only the terminal delivery date.
    Conversion ratio is shares per contractual face, not per 100.

    Option events are explicit resolved dates. Call/put rights are discrete
    full-principal redemption events, with an optional one-date soft-call
    condition. No partial/contingent conversion, cash premium or advance
    notice/settlement lag. Earlier unused rights require acknowledgement.
    The CRR engine's zero-day settlement must equal market asof.
    """

    bond: BondContract
    underlying_id: str
    conversion_ratio: float
    exercise_date: date
    exercise_style: str = "European"
    conversion_settlement: str = "Physical"
    conversion_settlement_date: date | None = None
    conversion_dates: tuple[date, ...] = ()
    callability: tuple[ConvertibleCallability, ...] = ()
    past_exercises_not_taken: bool = False
    coupon_schedule: tuple[ScheduleCoupon, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.bond, BondContract):
            raise TypeError("convertible pricing requires a typed BondContract")
        object.__setattr__(self, "underlying_id", _text(self.underlying_id, "underlying ID"))
        _positive(self.conversion_ratio, "conversion ratio (shares per bond)")
        object.__setattr__(self, "conversion_ratio", float(self.conversion_ratio))
        _date(self.exercise_date, "conversion exercise date")
        style = _text(self.exercise_style, "exercise style").title()
        if style not in {"European", "American", "Bermudan"}:
            raise UnsupportedInputError("convertible exercise must be European, American or Bermudan")
        settlement = _text(self.conversion_settlement, "conversion settlement").title()
        if settlement != "Physical":
            raise UnsupportedInputError("convertible pricing supports physical share conversion only")
        settlement_date = (self.exercise_date if self.conversion_settlement_date is None
                           else self.conversion_settlement_date)
        _date(settlement_date, "conversion settlement date")
        if settlement_date != self.exercise_date:
            raise UnsupportedInputError("convertible share delivery must occur on exercise date")
        object.__setattr__(self, "exercise_style", style)
        object.__setattr__(self, "conversion_settlement", settlement)
        object.__setattr__(self, "conversion_settlement_date", settlement_date)

        bond = self.bond
        if bond.has_extended_cashflows:
            raise UnsupportedInputError("convertible requires constant-face, single-leg, non-ex-coupon cashflows")
        terms = bond.coupon_terms
        if terms is None or terms.fixed_rate is None or terms.fixed_rate < 0.0:
            raise UnsupportedInputError("convertible pricing requires nonnegative fixed coupons")
        if terms.start != bond.issue_date:
            raise UnsupportedInputError("convertible coupon schedule must start on bond issue date")
        if bond.settlement_days:
            raise UnsupportedInputError("CRR convertible pricing requires zero-day bond settlement")
        if bond.credit_curve_id is not None:
            raise UnsupportedInputError("CRR convertible uses a flat issuer spread, not a default curve")
        if bond.income_curve_id not in {None, bond.reference_curve_id}:
            raise UnsupportedInputError("CRR convertible has no separate income curve")
        if (terms.payment_lag or _calendar(terms.payment_calendar) != _calendar(terms.calendar)
                or _calendar(bond.settlement_calendar) != _calendar(terms.calendar)
                or _convention(terms.payment_convention) != _convention(terms.convention)):
            raise UnsupportedInputError(
                "convertible coupon, payment and settlement calendars must agree; "
                "payment convention must equal schedule convention and payment lag must be zero")
        coupons = compile_schedule(terms)
        if self.exercise_date != coupons[-1].payment_date or self.exercise_date != coupons[-1].accrual_end:
            raise UnsupportedInputError("conversion exercise must equal the final bond payment date")
        _positive(self.conversion_ratio_per100, "normalised conversion ratio")
        _positive(self.redemption_conversion_price, "redemption conversion price")
        dates = tuple(self.conversion_dates)
        for day in dates:
            _date(day, "conversion date")
        if style == "European":
            if dates and dates != (self.exercise_date,):
                raise UnsupportedInputError("European conversion has only the final bond payment date")
        elif style == "American" and len(dates) != 2:
            raise UnsupportedInputError("American conversion requires two explicit dates, start and final maturity")
        elif style == "Bermudan" and len(dates) < 2:
            raise UnsupportedInputError("Bermudan conversion requires at least two explicit dates")
        if dates and (dates[0] < bond.issue_date or dates[-1] != self.exercise_date
                      or any(left >= right for left, right in zip(dates, dates[1:]))):
            raise ValueError("conversion dates must be strictly ordered from issue through final maturity")
        if type(self.past_exercises_not_taken) is not bool:
            raise ValueError("past exercise policy must be boolean")
        events = tuple(self.callability)
        if any(not isinstance(event, (BondExercise, ConvertibleSoftCall)) for event in events):
            raise TypeError("convertible callability requires typed BondExercise or ConvertibleSoftCall events")
        event_dates = tuple(redemption_exercise(event).exercise_date for event in events)
        if len(set(event_dates)) != len(events):
            raise UnsupportedInputError("multiple call/put rights on the same date are unsupported")
        if any(day < bond.issue_date or day >= self.exercise_date for day in event_dates):
            raise UnsupportedInputError("convertible call/put must occur from issue before adjusted maturity")
        for event in events:
            if isinstance(event, ConvertibleSoftCall):
                _positive(self.redemption_conversion_price * event.trigger_ratio, "soft-call trigger price")
        object.__setattr__(self, "conversion_dates", dates)
        object.__setattr__(self, "callability", tuple(event for _, event in sorted(zip(event_dates, events))))
        object.__setattr__(self, "coupon_schedule", coupons)

    @property
    def exercise_dates(self) -> tuple[date, ...]:
        """Declared conversion dates, including implied European maturity."""
        return self.conversion_dates or (self.exercise_date,)

    @property
    def trade_id(self) -> str:
        return self.bond.trade_id

    @property
    def security_id(self) -> str:
        return self.bond.security_id

    @property
    def currency(self) -> str:
        return self.bond.currency

    @property
    def conversion_ratio_per100(self) -> float:
        """Shares per 100 face, the QuantLib convertible constructor's units."""
        return self.conversion_ratio / self.bond.face_amount * 100.0

    @property
    def redemption_conversion_price(self) -> float:
        """Redemption currency per share, excluding the final coupon."""
        return self.bond.redemption_per100 / self.conversion_ratio_per100
