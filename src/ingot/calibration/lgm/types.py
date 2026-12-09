"""Immutable inputs and results for raw normal-volatility LGM calibration."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Literal
import re
from ingot.scenario_identity import canonical_day_counter


@dataclass(frozen=True, slots=True)
class SwaptionQuote:
    quote_id: str
    expiry: date
    swap_start: date
    swap_end: date
    strike: float | None
    normal_volatility: float
    payer: bool = True
    settlement: str = "physical"
    provenance: str = "explicit-quote"
    volatility_reference_date: date | None = None
    volatility_day_counter: str = "ACT/365F"

    def __post_init__(self):
        if not isinstance(self.quote_id,str) or not self.quote_id.strip(): raise ValueError("quote_id must be non-empty")
        if not all(isinstance(x,date) for x in (self.expiry,self.swap_start,self.swap_end)): raise ValueError("swaption dates must be calendar dates")
        if not (self.expiry <= self.swap_start < self.swap_end): raise ValueError("swaption dates must satisfy expiry <= start < end")
        if (self.strike is not None and not isfinite(self.strike)) or not isfinite(self.normal_volatility) or self.normal_volatility < 0: raise ValueError("strike and normal volatility must be finite; volatility non-negative")
        if self.settlement.lower() != "physical": raise ValueError("only physical settlement is supported")
        if not isinstance(self.payer,bool): raise ValueError("payer must be boolean")
        if not isinstance(self.provenance,str) or not self.provenance.strip(): raise ValueError("quote provenance must be non-empty")
        object.__setattr__(self, "volatility_day_counter", canonical_day_counter(self.volatility_day_counter))
        if self.volatility_day_counter not in {"ACT/365F", "ACT/360"}: raise ValueError("unsupported volatility day counter")
        if self.volatility_reference_date is not None and (not isinstance(self.volatility_reference_date,date) or self.volatility_reference_date>self.expiry): raise ValueError("invalid volatility reference date")
        object.__setattr__(self, "settlement", "physical")


@dataclass(frozen=True, slots=True)
class SwaptionModelProfile:
    """Resolved ORE market/index profile for one configured swaption slice.

    ORE selects short and long swap indices from market configuration. A
    basket with different selected indices supplies one profile per quote.
    """

    currency: str
    calendar: str
    swap_index_name: str
    floating_index_name: str

    def __post_init__(self):
        for name in ("currency", "calendar", "swap_index_name", "floating_index_name"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty configured value")
            object.__setattr__(self, name, value.strip().upper())
        if not re.fullmatch(r"[A-Z]{3}", self.currency):
            raise ValueError("profile currency must be an ISO three-letter code")
        if not self.swap_index_name.startswith(f"{self.currency}-"):
            raise ValueError("swap index currency differs from the profile currency")
        if not re.fullmatch(r"[A-Z]{3}-CMS-(?:[A-Z0-9_]+-)?\d+[YMW]", self.swap_index_name):
            raise ValueError("unsupported configured ORE swap index base")
        if not self.floating_index_name.startswith(f"{self.currency}-"):
            raise ValueError("floating index currency differs from the profile currency")


@dataclass(frozen=True, slots=True)
class SwaptionConvention:
    profile: SwaptionModelProfile
    fixed_frequency: str = "1Y"
    business_day_convention: str = "ModifiedFollowing"
    fixed_day_count: str = "ACT/365F"
    model_day_count: str = "ACT/365F"
    settlement: str = "physical"
    smile_policy: str = "atm_only"
    floating_frequency: str = "6M"
    floating_business_day_convention: str = "ModifiedFollowing"
    floating_payment_convention: str = "ModifiedFollowing"
    floating_day_count: str = "ACT/360"
    floating_fixing_days: int = 2
    coupon_projection: str = "indexed"

    def __post_init__(self):
        if not isinstance(self.profile, SwaptionModelProfile):
            raise TypeError("an explicit SwaptionModelProfile is required")
        if self.settlement.lower() != "physical": raise ValueError("only physical settlement is supported")
        for name in ("fixed_frequency", "business_day_convention", "fixed_day_count", "model_day_count", "settlement", "smile_policy", "floating_frequency", "floating_business_day_convention", "floating_payment_convention", "floating_day_count"):
            value=getattr(self,name)
            if not isinstance(value,str) or not value.strip(): raise ValueError(f"{name} must be non-empty")
            object.__setattr__(self,name,value.strip())
        object.__setattr__(self,"settlement","physical")
        object.__setattr__(self,"smile_policy",self.smile_policy.lower())
        object.__setattr__(self,"model_day_count",canonical_day_counter(self.model_day_count))
        if self.smile_policy not in {"atm_only", "flat_normal"}: raise ValueError("unsupported smile policy")
        if self.coupon_projection not in {"indexed", "at_par"}: raise ValueError("unsupported floating coupon projection convention")
        if isinstance(self.floating_fixing_days,bool) or not isinstance(self.floating_fixing_days,int) or self.floating_fixing_days<0: raise ValueError("floating_fixing_days must be a non-negative integer")



@dataclass(frozen=True, slots=True)
class OvernightSwaptionConvention(SwaptionConvention):
    """Pinned ORE SwaptionHelper overnight geometry, not a term-Ibor coupon.

    Simple averaging follows the source helper's telescopic zero-volatility
    forecast. It is not a claim of an exact daily-average stochastic payoff.
    """

    averaging_method: Literal["compound", "simple_telescopic"] = "compound"
    coupon_projection: str = "at_par"

    def __post_init__(self):
        super(OvernightSwaptionConvention, self).__post_init__()
        if self.averaging_method not in {"compound", "simple_telescopic"}:
            raise ValueError("unsupported overnight swaption averaging method")
        if self.floating_frequency != self.fixed_frequency:
            raise ValueError("overnight helper uses the fixed payment frequency")
        if self.floating_payment_convention != "Following":
            raise ValueError("overnight helper payments use Following")
        if self.coupon_projection != "at_par":
            raise ValueError("overnight helper uses its coupon accrual endpoints, not term index projection")

def _conventions_for_basket(conventions, count: int) -> tuple[SwaptionConvention, ...]:
    """Resolve explicit per-quote profiles, allowing one declared shared profile."""
    if isinstance(conventions, SwaptionConvention):
        result = (conventions,) * count
    else:
        try:
            result = tuple(conventions)
        except TypeError as exc:
            raise TypeError("basket conventions must be one profile or an ordered profile sequence") from exc
        if len(result) != count:
            raise ValueError("basket convention count must match the explicit quote basket")
    if any(not isinstance(value, SwaptionConvention) for value in result):
        raise TypeError("every basket entry requires an explicit SwaptionConvention profile")
    if len({value.profile.currency for value in result}) > 1:
        raise ValueError("one ORE swaption basket must use one currency profile")
    return result


@dataclass(frozen=True, slots=True)
class FixedSchedule:
    accrual_starts: tuple[date, ...]
    accrual_ends: tuple[date, ...]
    payment_dates: tuple[date, ...]
    accrual_fractions: tuple[float, ...]
    day_count: str

    def __post_init__(self):
        n = len(self.accrual_starts)
        if not n or any(len(x) != n for x in (self.accrual_ends, self.payment_dates, self.accrual_fractions)): raise ValueError("schedule arrays must have equal positive lengths")
        if any(b <= a for a,b in zip(self.accrual_starts, self.accrual_ends)) or any(x <= 0 or not isfinite(x) for x in self.accrual_fractions): raise ValueError("invalid fixed schedule periods")
        if any(self.accrual_ends[i] != self.accrual_starts[i+1] for i in range(n-1)): raise ValueError("fixed schedule must be contiguous")


@dataclass(frozen=True, slots=True)
class FloatingCoupon:
    accrual_start: date
    accrual_end: date
    fixing_date: date
    value_date: date
    index_maturity_date: date
    payment_date: date
    coupon_accrual: float
    index_accrual: float
    projection_maturity_date: date
    projection_accrual: float
    spread: float = 0.0

    def __post_init__(self):
        if not (self.accrual_start<self.accrual_end and self.fixing_date<=self.value_date<self.index_maturity_date): raise ValueError("invalid floating coupon dates")
        if self.projection_maturity_date <= self.value_date: raise ValueError("invalid floating coupon projection dates")
        if any(not isfinite(x) for x in (self.coupon_accrual,self.index_accrual,self.projection_accrual,self.spread)) or min(self.coupon_accrual,self.index_accrual,self.projection_accrual)<=0: raise ValueError("invalid floating coupon accruals or spread")


@dataclass(frozen=True, slots=True)
class OvernightFloatingCoupon:
    """Source O/N coupon endpoints and first fixing, under native helper averaging."""

    accrual_start: date
    accrual_end: date
    fixing_date: date
    value_date: date
    projection_maturity_date: date
    payment_date: date
    coupon_accrual: float
    averaging_method: Literal["compound", "simple_telescopic"]
    spread: float = 0.0

    def __post_init__(self):
        if not (self.accrual_start < self.accrual_end
                and self.fixing_date <= self.value_date < self.projection_maturity_date
                and self.value_date == self.accrual_start
                and self.projection_maturity_date == self.accrual_end
                and self.payment_date >= self.accrual_end):
            raise ValueError("invalid overnight floating coupon dates")
        if (not isfinite(self.coupon_accrual) or self.coupon_accrual <= 0
                or not isfinite(self.spread)
                or self.averaging_method not in {"compound", "simple_telescopic"}):
            raise ValueError("invalid overnight coupon economics")


@dataclass(frozen=True, slots=True)
class SwaptionInstrument:
    quote: SwaptionQuote
    asof: date
    convention: SwaptionConvention
    source_curve_digest: str
    curve_dates: tuple[date, ...]
    curve_discounts: tuple[float, ...]
    schedule: FixedSchedule
    floating_schedule: tuple[FloatingCoupon | OvernightFloatingCoupon, ...]
    expiry_time: float
    quote_expiry_time: float
    volatility_reference_date: date
    volatility_day_counter: str
    annuity: float
    forward: float
    projection_forward: float
    target_price: float
    projection_curve_digest: str | None = None
    projection_discounts: tuple[float, ...] = ()

    def __post_init__(self):
        if not isinstance(self.asof,date): raise ValueError("instrument asof must be a calendar date")
        if self.quote.strike is None: raise ValueError("resolved instrument must have a numeric strike")
        if len(self.source_curve_digest)!=64 or any(c not in "0123456789abcdef" for c in self.source_curve_digest):
            raise ValueError("resolved instrument needs a SHA-256 source-curve digest")
        if not self.curve_dates or len(self.curve_dates)!=len(self.curve_discounts): raise ValueError("resolved instrument needs matching curve provenance points")
        if self.projection_curve_digest is not None:
            if len(self.projection_curve_digest)!=64 or len(self.projection_discounts)!=len(self.curve_dates):
                raise ValueError("resolved projection curve requires a digest and all dated discounts")
            if any(not isfinite(x) or x<=0 for x in self.projection_discounts): raise ValueError("invalid projection discounts")
        elif self.projection_discounts: raise ValueError("projection discounts require a source digest")
        if self.schedule.accrual_starts[0]!=self.quote.swap_start or self.schedule.accrual_ends[-1]!=self.quote.swap_end:
            raise ValueError("resolved fixed schedule does not span the quoted swap dates")
        if not self.floating_schedule or self.floating_schedule[0].accrual_start!=self.quote.swap_start or self.floating_schedule[-1].accrual_end!=self.quote.swap_end:
            raise ValueError("resolved floating schedule does not span the quoted swap dates")
        if any(c.accrual_end!=self.floating_schedule[i+1].accrual_start for i,c in enumerate(self.floating_schedule[:-1])):
            raise ValueError("resolved floating schedule must be contiguous")
        overnight = isinstance(self.convention, OvernightSwaptionConvention)
        if any(isinstance(c, OvernightFloatingCoupon) != overnight
               or (overnight and c.averaging_method != self.convention.averaging_method)
               for c in self.floating_schedule):
            raise ValueError("overnight coupon type or averaging differs from the helper convention")
        if any(c.fixing_date<self.quote.expiry for c in self.floating_schedule):
            raise ValueError("resolved floating schedule contains a reset before exercise")
        if not all(isfinite(x) for x in (self.expiry_time,self.quote_expiry_time,self.annuity,self.forward,self.projection_forward,self.target_price)) or self.expiry_time < 0 or self.annuity <= 0 or self.target_price < 0:
            raise ValueError("resolved instrument has invalid times, annuity, forward or target price")


@dataclass(frozen=True, slots=True)
class LGMCalibrationSpec:
    asof: date
    kappa: float
    model_day_counter: str
    source_curve_digest: str
    max_alpha: float = 2.0
    quadrature_order: int = 160
    tail_policy: str = "split-gauss-legendre"
    bracket_steps: int = 60
    kappa_times: tuple[float, ...] = ()
    shift: float = 0.0
    scaling: float = 1.0
    price_atol: float = 1.0e-8
    price_rtol: float = 1.0e-6
    quadrature_tolerance: float = 1.0e-9
    tail_tolerance: float = 1.0e-12
    implied_vol_tolerance: float = 1.0e-6
    projection_curve_digest: str | None = None

    def __post_init__(self):
        if not isinstance(self.asof,date): raise ValueError("asof must be a calendar date")
        if self.kappa < 0 or not isfinite(self.kappa): raise ValueError("kappa must be finite and non-negative")
        object.__setattr__(self,"model_day_counter",canonical_day_counter(self.model_day_counter))
        if self.model_day_counter not in {"ACT/365F","ACT/360"}: raise ValueError("unsupported calibration model day counter")
        if not isinstance(self.source_curve_digest,str) or len(self.source_curve_digest)!=64 or any(c not in "0123456789abcdef" for c in self.source_curve_digest): raise ValueError("source_curve_digest must be a SHA-256 digest")
        if self.projection_curve_digest is not None and (len(self.projection_curve_digest)!=64 or any(c not in "0123456789abcdef" for c in self.projection_curve_digest)): raise ValueError("projection_curve_digest must be a SHA-256 digest")
        if self.kappa_times: raise ValueError("piecewise kappa calibration is unsupported; declare a single constant kappa")
        if self.shift != 0.0: raise ValueError("LGM shift is unsupported")
        if self.scaling != 1.0: raise ValueError("LGM scaling is unsupported")
        if self.max_alpha <= 0 or not isfinite(self.max_alpha): raise ValueError("max_alpha must be finite and positive")
        if self.quadrature_order < 32 or self.bracket_steps < 8: raise ValueError("quadrature_order >= 32 and bracket_steps >= 8 required")
        if self.tail_policy != "split-gauss-legendre": raise ValueError("unsupported tail policy")
        if any(not isfinite(x) or x < 0 for x in (self.price_atol,self.price_rtol,self.quadrature_tolerance,self.tail_tolerance,self.implied_vol_tolerance)): raise ValueError("calibration tolerances must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    alpha_times: tuple[float, ...]
    alpha_values: tuple[float, ...]
    kappa: float
    model_reference_date: date
    model_day_counter: str
    source_curve_digest: str
    quote_digest: str
    calibration_digest: str
    instruments: tuple[SwaptionInstrument, ...]
    model_prices: tuple[float, ...]
    price_residuals: tuple[float, ...]
    implied_vol_residuals: tuple[float | None, ...]
    quadrature_errors: tuple[float, ...]
    tail_bounds: tuple[float, ...]
    success: bool
    status: str
    provenance: str
    projection_curve_digest: str | None = None
    projection_curve_digests: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.model_reference_date,date): raise ValueError("calibration result reference date must be a calendar date")
        object.__setattr__(self,"model_day_counter",canonical_day_counter(self.model_day_counter))
        for name in ("source_curve_digest","quote_digest","calibration_digest"):
            value=getattr(self,name)
            if not isinstance(value,str) or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"{name} must be a SHA-256 digest")
        projection_digests = tuple(self.projection_curve_digests)
        if (len(projection_digests) != len(set(projection_digests))
                or any(len(value) != 64 or any(char not in "0123456789abcdef" for char in value)
                       for value in projection_digests)
                or (self.projection_curve_digest is not None and projection_digests)):
            raise ValueError("projection curve digests must be unique SHA-256 values and use one result form")
        object.__setattr__(self, "projection_curve_digests", projection_digests)
        count=len(self.instruments)
        if count==0 or any(len(x)!=count for x in (self.model_prices,self.price_residuals,self.implied_vol_residuals,self.quadrature_errors,self.tail_bounds)):
            raise ValueError("calibration result arrays must match the resolved instrument count")
        if not self.provenance.strip(): raise ValueError("calibration result provenance must be non-empty")


@dataclass(frozen=True, slots=True)
class SwaptionPriceDiagnostics:
    price: float
    quadrature_error: float
    discounted_tail_bound: float
    low_order: int
    high_order: int
