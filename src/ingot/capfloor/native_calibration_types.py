"""Typed native cap/floor quote recipes and immutable calibration receipts."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import QuantLib as ql

from ingot.conventions.indices import resolve_index
from ingot.domain.validation import _text, _finite
from ingot.errors import UnsupportedInputError
from .calibration_grid import NormalizedCapFloorGrid
from .conventions import _calendar, _convention, _day_counter, _period
from .surface import OptionletSurface

_MODELS = {"Normal", "Lognormal", "ShiftedLognormal"}
_KINDS = {"TermVolatilities", "OptionletVolatilities"}


def _validate_model(model: str, displacement: float, role: str) -> None:
    _finite(displacement, f"{role} displacement")
    if model not in _MODELS:
        raise ValueError(f"unsupported {role} cap/floor volatility model")
    if (model == "ShiftedLognormal" and displacement <= 0.0
            or model != "ShiftedLognormal" and displacement != 0.0):
        raise ValueError(f"{role} displacement must match its explicit volatility model")


def _expiry_key(value: str) -> tuple[str, int]:
    p = _period(value)
    unit = p.units()
    if unit in (ql.Months, ql.Years):
        return "months", p.length() * (12 if unit == ql.Years else 1)
    if unit in (ql.Days, ql.Weeks):
        return "days", p.length() * (7 if unit == ql.Weeks else 1)
    raise UnsupportedInputError("cap/floor expiry requires days, weeks, months or years")


def _expiry_years(value: str) -> float:
    unit, n = _expiry_key(value)
    return n / (12.0 if unit == "months" else 365.0)


@dataclass(frozen=True, slots=True, kw_only=True)
class CapFloorVolQuote:
    """A caller-owned absolute-strike volatility quote, not an ORE quote string."""

    quote_id: str
    expiry: str
    strike: float
    volatility: float

    def __post_init__(self):
        object.__setattr__(self, "quote_id", _text(self.quote_id, "volatility quote ID"))
        object.__setattr__(self, "expiry", _text(self.expiry, "volatility quote expiry", upper=True))
        _expiry_key(self.expiry)
        _finite(self.strike, "absolute optionlet strike")
        _finite(self.volatility, "cap/floor volatility")
        if self.volatility < 0:
            raise ValueError("cap/floor volatility must be nonnegative")
        object.__setattr__(self,"strike",float(self.strike))
        object.__setattr__(self,"volatility",float(self.volatility))


@dataclass(frozen=True, slots=True, kw_only=True)
class CapFloorInterpolation:
    """Independent linear time/strike continuation or cubic normal term stripping."""

    time: str = "LinearFlat"
    strike: str = "LinearFlat"
    interpolate_on: str = "OptionletVolatilities"

    def __post_init__(self):
        if self.time not in {"Linear", "LinearFlat"} or self.strike not in {"Linear", "LinearFlat"}:
            raise ValueError("cap/floor interpolation requires Linear or LinearFlat")
        if self.interpolate_on not in _KINDS:
            raise ValueError("invalid cap/floor interpolation target")
        if (self.interpolate_on == "TermVolatilities"
                and (self.time, self.strike) != ("LinearFlat", "LinearFlat")):
            raise UnsupportedInputError("cubic term interpolation has its own fixed interpolation policy")


@dataclass(frozen=True, slots=True, kw_only=True)
class CapFloorVolRecipe:
    """Native absolute-strike quotes bound to three explicitly named curves.

    Term quotes are whole-cap/floor premiums in input_model and strip to
    output_model. Direct optionlets retain their input model/displacement;
    their quoted fixing nodes and query clock are both measured from asof.
    The named index determines coupon/fixing conventions; calendar selects
    term-helper and surface-expiry geometry, while overnight schedules always
    use the index's fixing calendar and explicit settlement lag.
    """

    surface_id: str
    index: str
    quotes: tuple[CapFloorVolQuote, ...]
    quote_kind: str
    input_model: str
    output_model: str
    input_displacement: float
    output_displacement: float
    pricing_discount_id: str
    projection_id: str
    stripping_discount_id: str
    calendar: str
    day_count: str
    settlement_days: int
    interpolation: CapFloorInterpolation | str
    rate_computation_period: str | None = None
    business_day_convention: str = "F"
    at_par_coupons: bool = True
    allow_extrapolation: bool = False
    _grid: NormalizedCapFloorGrid = field(init=False, repr=False)

    def __post_init__(self):
        for name in ("surface_id","pricing_discount_id","projection_id","stripping_discount_id"):
            object.__setattr__(self,name,_text(getattr(self,name),name))
        resolved = resolve_index(self.index)
        object.__setattr__(self, "index", resolved.name)
        if self.quote_kind not in _KINDS:
            raise ValueError("quote_kind must be TermVolatilities or OptionletVolatilities")
        _validate_model(self.input_model,self.input_displacement,"input")
        _validate_model(self.output_model,self.output_displacement,"output")
        object.__setattr__(self,"input_displacement",float(self.input_displacement))
        object.__setattr__(self,"output_displacement",float(self.output_displacement))
        if self.quote_kind == "OptionletVolatilities" and (
                self.input_model != self.output_model or self.input_displacement != self.output_displacement):
            raise UnsupportedInputError("direct native optionlets require identical input/output model and displacement")
        _calendar(self.calendar)
        _day_counter(self.day_count)
        _convention(self.business_day_convention)
        if type(self.settlement_days) is not int or self.settlement_days < 0:
            raise ValueError("settlement_days must be a nonnegative integer")
        if type(self.at_par_coupons) is not bool or type(self.allow_extrapolation) is not bool:
            raise ValueError("native coupon mode and extrapolation policy must be explicit booleans")
        if resolved.overnight:
            if self.quote_kind != "OptionletVolatilities" or self.rate_computation_period is None:
                raise UnsupportedInputError("overnight requires direct optionlet quotes and rate_computation_period")
            period = _text(self.rate_computation_period,"overnight rate computation period",upper=True)
            _period(period)
            object.__setattr__(self,"rate_computation_period",period)
        elif self.rate_computation_period is not None:
            raise UnsupportedInputError("rate_computation_period is only for overnight optionlets")
        elif self.settlement_days != 0:
            raise UnsupportedInputError("native term-index cap/floor calibration requires zero settlement days")
        if self.quote_kind == "TermVolatilities" and self.settlement_days:
            raise UnsupportedInputError("native term stripping supports zero settlement days")
        interpolation = self.interpolation
        if isinstance(interpolation,str):
            interpolation = (CapFloorInterpolation(interpolate_on="TermVolatilities")
                             if interpolation == "CubicTerm" else
                             CapFloorInterpolation(time=interpolation,strike=interpolation))
        if not isinstance(interpolation,CapFloorInterpolation):
            raise TypeError("native cap/floor interpolation policy is required")
        if interpolation.interpolate_on == "TermVolatilities" and (
                self.quote_kind != "TermVolatilities" or self.input_model != "Normal"
                or self.output_model != "Normal"):
            raise UnsupportedInputError("cubic term stripping requires normal term quotes and normal output")
        object.__setattr__(self,"interpolation",interpolation)
        rows=tuple(self.quotes)
        if not rows or any(not isinstance(row,CapFloorVolQuote) for row in rows):
            raise TypeError("native surface requires typed CapFloorVolQuote entries")
        if len({row.quote_id for row in rows}) != len(rows):
            raise ValueError("native volatility quote IDs must be unique")
        points={}
        identities={}
        for row in rows:
            for model, displacement in ((self.input_model, self.input_displacement),
                                        (self.output_model, self.output_displacement)):
                if model != "Normal" and row.strike + displacement < 0:
                    raise ValueError("Black volatility requires nonnegative shifted strike")
            key=_expiry_key(row.expiry)
            previous=identities.setdefault(key,row.expiry)
            if previous!=row.expiry:
                raise ValueError("equivalent cap/floor expiry tenors must not have different identities")
            point=points.setdefault(row.expiry,{})
            if row.strike in point:
                raise ValueError("duplicate native expiry/strike quote")
            point[row.strike]=(float(row.volatility),row.quote_id)
        expiries=sorted(points,key=_expiry_years)
        object.__setattr__(self,"quotes",rows)
        object.__setattr__(self,"_grid",NormalizedCapFloorGrid.from_points(expiries=expiries,points=points))

    @classmethod
    def from_grid(cls, *, expiries, strikes, volatilities, quote_ids, **recipe):
        """Build typed quotes from rectangular caller-provided identities and values."""
        expiries,strikes=tuple(expiries),tuple(strikes)
        vols,ids=tuple(tuple(row) for row in volatilities),tuple(tuple(row) for row in quote_ids)
        if (len(vols)!=len(expiries) or len(ids)!=len(expiries)
                or any(len(row)!=len(strikes) for row in (*vols,*ids))):
            raise ValueError("native grid values and quote IDs must match expiry/strike dimensions")
        rows=tuple(CapFloorVolQuote(quote_id=ids[i][j],expiry=expiry,strike=strike,
                                   volatility=vols[i][j])
                   for i,expiry in enumerate(expiries) for j,strike in enumerate(strikes))
        return cls(quotes=rows,**recipe)

    @property
    def dependency_ids(self) -> tuple[str,...]:
        return tuple(dict.fromkeys((self.pricing_discount_id,self.projection_id,self.stripping_discount_id)))

    @property
    def grid(self) -> NormalizedCapFloorGrid:
        return self._grid


@dataclass(frozen=True, slots=True)
class CapFloorCurveBinding:
    role: str
    curve_id: str
    source_identity: str


@dataclass(frozen=True, slots=True)
class CapFloorVolQuoteReceipt:
    quote_id: str
    expiry: str
    strike: float
    quoted_volatility: float
    fixing_dates: tuple[date,...]
    target_unit_premium: float | None
    fitted_unit_premium: float | None
    fitted_node_volatility: float | None

    @property
    def premium_residual(self):
        return (None if self.target_unit_premium is None else
                self.fitted_unit_premium-self.target_unit_premium)

    @property
    def direct_residual(self):
        return (None if self.fitted_node_volatility is None else
                self.fitted_node_volatility-self.quoted_volatility)


@dataclass(frozen=True, slots=True)
class NativeCapFloorCalibration:
    surface_id: str
    asof: date
    recipe: CapFloorVolRecipe
    source_identity: str
    curve_bindings: tuple[CapFloorCurveBinding,...]
    surface: OptionletSurface
    quote_receipts: tuple[CapFloorVolQuoteReceipt,...]

    @property
    def dependency_ids(self):
        return self.recipe.dependency_ids

    @property
    def fixing_dates(self):
        return self.surface.fixing_dates

    @property
    def max_abs_premium_residual(self):
        residuals = tuple(abs(row.premium_residual) for row in self.quote_receipts
                          if row.premium_residual is not None)
        return max(residuals) if residuals else None


@dataclass(frozen=True, slots=True)
class NativeOvernightOptionletDiagnostic:
    first_fixing_date: date
    last_fixing_date: date
    payment_date: date
    forward_rate: float
    quote_volatility: float
    effective_volatility: float
    option_rate: float
    discount_factor: float
    signed_pv: float
