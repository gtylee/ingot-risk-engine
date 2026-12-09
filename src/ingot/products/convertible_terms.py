"""Bounded European fixed-coupon convertible terms on shared bond inputs."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from ingot.cashflows.schedules import ScheduleCoupon, _calendar, _convention, compile_schedule
from ingot.domain.validation import _date, _positive, _text
from ingot.errors import UnsupportedInputError
from ingot.products.bond_terms import BondContract


@dataclass(frozen=True, slots=True)
class ConvertibleBondContract:
    """A fixed-coupon bond convertible in full at its final payment date.

    The conversion ratio is actual underlying shares **per one contractual
    bond of face_amount**, not shares per 100 of face. The underlying has the
    same currency as the bond. No issuer/holder early exercise or partial
    conversion, cash premium, or deferred share delivery is represented.

    The QuantLib CRR engine starts its tree at settlement and exposes the
    settlement value as its NPV. The first lane therefore supports zero-day
    bond settlement, with the actual settlement date required to equal asof.
    """

    bond: BondContract
    underlying_id: str
    conversion_ratio: float
    exercise_date: date
    exercise_style: str = "European"
    conversion_settlement: str = "Physical"
    conversion_settlement_date: date | None = None
    coupon_schedule: tuple[ScheduleCoupon, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.bond, BondContract):
            raise TypeError("convertible pricing requires a typed BondContract")
        object.__setattr__(self, "underlying_id", _text(self.underlying_id, "underlying ID"))
        _positive(self.conversion_ratio, "conversion ratio (shares per bond)")
        object.__setattr__(self, "conversion_ratio", float(self.conversion_ratio))
        _date(self.exercise_date, "conversion exercise date")
        style = _text(self.exercise_style, "exercise style").title()
        if style != "European":
            raise UnsupportedInputError("convertible pricing requires European exercise")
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
        object.__setattr__(self, "coupon_schedule", coupons)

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
