"""Immutable immediate full-principal call/put event and model contracts."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

from ingot.domain.validation import _date, _finite, _positive
from ingot.products.bond_terms import BondContract


@dataclass(frozen=True, slots=True)
class BondExercise:
    """One unconditional Bermudan right to redeem the entire remaining face.

    Prices and fees are amounts per 100 of face. A positive fee increases
    the amount the holder receives on exercise; a negative fee decreases it.
    The ordinary coupon due on an exercise date is paid separately. Notice
    and principal redemption must take place on the exercise date itself.
    """

    exercise_date: date
    exercise_type: str
    price_per100: float
    price_type: str = "Clean"
    include_accrual: bool = True
    fee_per100: float = 0.0
    notice_date: date | None = None
    settlement_date: date | None = None
    principal_fraction: float = 1.0
    exercise_style: str = "Bermudan"
    conditional: bool = False
    settlement_type: str = "PrincipalRedemption"

    def __post_init__(self) -> None:
        _date(self.exercise_date, "exercise_date")
        if self.exercise_type not in {"Call", "Put"}:
            raise ValueError("bond exercise must be an issuer Call or holder Put")
        if self.price_type not in {"Clean", "Dirty"}:
            raise ValueError("bond exercise price type must be Clean or Dirty")
        _finite(self.price_per100, "exercise price_per100")
        if self.price_per100 < 0:
            raise ValueError("exercise price must be nonnegative")
        _finite(self.fee_per100, "exercise fee_per100")
        if type(self.include_accrual) is not bool or type(self.conditional) is not bool:
            raise ValueError("exercise accrual and conditional flags must be boolean")
        if self.conditional or self.exercise_style != "Bermudan":
            raise ValueError("only unconditional Bermudan bond exercises are supported")
        _finite(self.principal_fraction, "exercise principal fraction")
        if self.principal_fraction != 1.0:
            raise ValueError("partial principal exercise is unsupported")
        if self.settlement_type != "PrincipalRedemption":
            raise ValueError("only full principal redemption settlement is supported")
        for name in ("notice_date", "settlement_date"):
            day = getattr(self, name)
            if day is not None:
                _date(day, name)
                if day != self.exercise_date:
                    raise ValueError("deferred settlement or advance notice is unsupported")


@dataclass(frozen=True, slots=True)
class CallableBondContract:
    """An outstanding fixed-rate bullet bond, with discrete exercise rights.

    An as-of-date or earlier exercise may be dropped only after the caller
    affirms that the bond remains outstanding and that none was taken.
    """

    bond: BondContract
    exercises: tuple[BondExercise, ...]
    past_exercises_not_taken: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.bond, BondContract):
            raise TypeError("a resolved cash bond contract is required")
        if self.bond.has_extended_cashflows:
            raise ValueError("callable tree requires constant-face, single-leg, non-ex-coupon cashflows")
        terms = self.bond.coupon_terms
        if terms is None or terms.fixed_rate is None:
            raise ValueError("callable tree supports only fixed-rate coupon bonds")
        if self.bond.credit_curve_id is not None:
            raise ValueError("credit-risky callable bond dynamics are unsupported")
        if type(self.past_exercises_not_taken) is not bool:
            raise ValueError("past exercise policy must be boolean")
        exercises = tuple(self.exercises)
        if any(not isinstance(event, BondExercise) for event in exercises):
            raise TypeError("typed BondExercise terms are required")
        if len({event.exercise_date for event in exercises}) != len(exercises):
            raise ValueError("multiple call/put rights on the same date are unsupported")
        if any(event.exercise_date < self.bond.issue_date or
               event.exercise_date >= self.bond.maturity_date for event in exercises):
            raise ValueError("exercise dates must precede contractual bond maturity and not precede issue")
        object.__setattr__(self, "exercises", tuple(sorted(exercises, key=lambda e: e.exercise_date)))

    @property
    def trade_id(self) -> str:
        return self.bond.trade_id

    @property
    def security_id(self) -> str:
        return self.bond.security_id

    @property
    def currency(self) -> str:
        return self.bond.currency


@dataclass(frozen=True, slots=True)
class HullWhiteCallableModel:
    """Caller-supplied one-factor Hull–White parameters, not calibrated here."""

    mean_reversion: float
    volatility: float
    time_steps: int

    def __post_init__(self) -> None:
        _positive(self.mean_reversion, "Hull-White mean reversion")
        _positive(self.volatility, "Hull-White short-rate volatility")
        if type(self.time_steps) is not int or self.time_steps <= 0:
            raise ValueError("positive integer callable tree time steps required")


@dataclass(frozen=True, slots=True)
class G2CallableModel:
    """Caller-supplied two-factor Gaussian short-rate tree parameters.

    ``a`` and ``b`` are the mean-reversion speeds, ``sigma`` and ``eta``
    the factor volatilities, and ``rho`` their instantaneous correlation.
    The model is deliberately a parameter contract: calibration and market
    source selection remain outside product pricing, just as for
    :class:`HullWhiteCallableModel`.
    """

    mean_reversion_a: float
    volatility_a: float
    mean_reversion_b: float
    volatility_b: float
    correlation: float
    time_steps: int

    def __post_init__(self) -> None:
        _positive(self.mean_reversion_a, "G2 factor-a mean reversion")
        _positive(self.volatility_a, "G2 factor-a volatility")
        _positive(self.mean_reversion_b, "G2 factor-b mean reversion")
        _positive(self.volatility_b, "G2 factor-b volatility")
        _finite(self.correlation, "G2 factor correlation")
        if not -1.0 <= self.correlation <= 1.0:
            raise ValueError("G2 factor correlation must lie in [-1, 1]")
        if type(self.time_steps) is not int or self.time_steps <= 0:
            raise ValueError("positive integer callable tree time steps required")


CallableBondModel = HullWhiteCallableModel | G2CallableModel


@dataclass(frozen=True, slots=True)
class ResolvedBondExercise:
    exercise: BondExercise
    accrued_per100: float
    effective_dirty_price_per100: float
    redemption_amount: float
    coupon_paid_separately: bool


def resolve_exercise_redemption(
    event: BondExercise, *, accrued_per100: float, face_amount: float,
    coupon_paid_separately: bool,
) -> ResolvedBondExercise:
    """Resolve explicit clean/dirty exercise money once, using the model's accrual.

    Native ORE adds accrued to a clean quote, subtracts it if IncludeAccrual
    is false (even for a dirty quote), and pays the ordinary due coupon
    separately. A holder fee explicitly changes the redemption amount.
    """
    if not isinstance(event, BondExercise):
        raise TypeError("typed bond exercise required")
    _finite(accrued_per100, "exercise accrued_per100")
    _positive(face_amount, "exercise face amount")
    if type(coupon_paid_separately) is not bool:
        raise ValueError("coupon payment status must be explicit")
    dirty = (event.price_per100 + (accrued_per100 if event.price_type == "Clean" else 0.0)
             - (0.0 if event.include_accrual else accrued_per100) + event.fee_per100)
    if not isfinite(dirty) or dirty < 0.0:
        raise ValueError("effective dirty exercise redemption must be finite and nonnegative")
    redemption = face_amount * dirty / 100.0
    if not isfinite(redemption):
        raise ValueError("exercise redemption amount must be finite")
    return ResolvedBondExercise(event, accrued_per100, dirty, redemption, coupon_paid_separately)


@dataclass(frozen=True, slots=True)
class CallableBondPrice:
    """Signed monetary values, holding-independent quotes and model evidence."""

    trade_id: str
    security_id: str
    currency: str
    asof: date
    settlement_date: date
    maturity_date: date
    signed_npv: float
    signed_settlement_value: float
    signed_accrued_amount: float
    clean_price_per100: float
    dirty_price_per100: float
    accrued_per100: float
    signed_stripped_bond_npv: float
    signed_embedded_option_npv: float
    model: CallableBondModel
    valuation_method: str
    reference_curve_identity: str
    income_curve_identity: str
    security_spread: float
    live_exercises: tuple[ResolvedBondExercise, ...]
    acknowledged_past_exercises: tuple[BondExercise, ...]


__all__ = ["BondExercise", "CallableBondContract", "HullWhiteCallableModel",
           "G2CallableModel", "CallableBondModel", "ResolvedBondExercise",
           "CallableBondPrice"]
