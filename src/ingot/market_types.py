"""Immutable market input and calibrated market value objects.

QuantLib curve instances are exposed only by the market layer.  Callers should
regard them as read-only; the surrounding mappings and metadata are immutable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from types import MappingProxyType
from typing import Any, Mapping
from ingot.conventions.indices import IndexOverrideSpec


@dataclass(frozen=True, slots=True)
class FXSpotConventionSpec:
    """Resolved raw FX spot settlement convention for one ordered pair."""
    identifier: str
    pair: tuple[str, str]
    spot_days: int
    advance_calendar: str
    points_factor: float
    business_day_convention: str = "MF"

    def __post_init__(self) -> None:
        if not isinstance(self.identifier, str) or not self.identifier.strip():
            raise ValueError("FX convention identifier must be non-empty")
        if (len(self.pair) != 2 or any(not isinstance(ccy, str) or len(ccy) != 3
                                       or not ccy.isalpha() for ccy in self.pair)
                or self.pair[0] == self.pair[1]):
            raise ValueError("FX convention pair must contain two currency codes")
        if isinstance(self.spot_days, bool) or not isinstance(self.spot_days, int) or self.spot_days < 0:
            raise ValueError("FX spot days must be a nonnegative integer")
        if not isinstance(self.advance_calendar, str):
            raise ValueError("FX advance calendar must be text")
        if not isinstance(self.business_day_convention, str) or not self.business_day_convention.strip():
            raise ValueError("FX business-day convention must be non-empty text")
        if isinstance(self.points_factor, bool) or not isinstance(self.points_factor, (int, float)):
            raise ValueError("FX points factor must be numeric")
        object.__setattr__(self, "identifier", self.identifier.strip())
        object.__setattr__(self, "pair", tuple(ccy.upper() for ccy in self.pair))
        object.__setattr__(self, "advance_calendar", self.advance_calendar.strip())
        object.__setattr__(self, "business_day_convention", self.business_day_convention.strip())


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """Selected raw market/configuration values for one valuation."""
    asof: date
    base_currency: str
    quote_values: Mapping[str, float]
    curve_quotes: Mapping[str, tuple[tuple[str, float], ...]]
    currency_discount_curves: Mapping[str, str]
    index_forward_curves: Mapping[str, str]
    fx_spots: Mapping[tuple[str, str], float]
    selected_market_role: ResolvedMarketRole | None = None
    curve_specs: Mapping[str, SelectedCurveSpec] = field(default_factory=dict)
    fx_spot_references: Mapping[tuple[str, str], str] = field(default_factory=dict)
    source_sha256: Mapping[str, str] = field(default_factory=dict)
    index_overrides: Mapping[str, IndexOverrideSpec] = field(default_factory=dict)
    fx_spot_conventions: Mapping[tuple[str, str], FXSpotConventionSpec] = field(default_factory=dict)
    fixings: Mapping[tuple[str, date], float] = field(default_factory=dict)
    capfloor_stripping_curves: Mapping[str, str] = field(default_factory=dict)
    fx_spot_source_keys: Mapping[tuple[str, str], str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.asof, datetime) or not isinstance(self.asof, date):
            raise ValueError("snapshot asof must be a date")
        for field in ("quote_values", "curve_quotes", "currency_discount_curves",
                      "index_forward_curves", "fx_spots", "curve_specs",
                      "fx_spot_references", "source_sha256", "index_overrides",
                      "fx_spot_conventions", "fixings", "capfloor_stripping_curves"):
            object.__setattr__(self, field, MappingProxyType(dict(getattr(self, field))))
        object.__setattr__(self, "fx_spot_source_keys", MappingProxyType(dict(self.fx_spot_source_keys)))


@dataclass(frozen=True, slots=True)
class BuiltMarket:
    """Calibrated market state; FX rates are CCY2 per CCY1 as of valuation."""
    asof: date
    base_currency: str
    discount_curves: Mapping[str, Any]
    forwarding_curves: Mapping[str, Any]
    fx_spots_asof: Mapping[tuple[str, str], float]
    fixings: Mapping[tuple[str, date], float]
    provenance: Mapping[str, Mapping[str, Any]]
    index_overrides: Mapping[str, IndexOverrideSpec] = field(default_factory=dict)
    capfloor_stripping_curves: Mapping[str, Any] = field(default_factory=dict)
    fx_spots_raw: Mapping[tuple[str, str], float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.asof, datetime) or not isinstance(self.asof, date):
            raise ValueError("built market asof must be a date")
        for field in ("discount_curves", "forwarding_curves", "fx_spots_asof", "fixings",
                      "index_overrides", "capfloor_stripping_curves", "fx_spots_raw"):
            object.__setattr__(self, field, MappingProxyType(dict(getattr(self, field))))
        provenance = {key: MappingProxyType(dict(value))
                      for key, value in self.provenance.items()}
        object.__setattr__(self, "provenance", MappingProxyType(provenance))


@dataclass(frozen=True, slots=True)
class ResolvedObjectMapping:
    """One selected ORE object section and its per-key fallback provenance."""
    object_type: str
    selected_id: str
    values: Mapping[str, str]
    source_ids: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))
        object.__setattr__(self, "source_ids", MappingProxyType(dict(self.source_ids)))


@dataclass(frozen=True, slots=True)
class ResolvedMarketRole:
    """Immutable role-specific TodayMarket selection, including source IDs."""
    role: str
    requested_configuration: str
    selected_configuration: str
    objects: Mapping[str, ResolvedObjectMapping]

    def __post_init__(self) -> None:
        object.__setattr__(self, "objects", MappingProxyType(dict(self.objects)))


@dataclass(frozen=True, slots=True)
class FutureMarketQuoteSpec:
    overnight: bool
    expiry_year: int
    expiry_month: int
    exchange_code: str


@dataclass(frozen=True, slots=True)
class CurveQuoteSpec:
    """A quote and the ORE segment that declares its instrument and convention."""
    quote_id: str
    tenor: str
    optional: bool
    segment_type: str
    convention_id: str
    forward_start_days: int | None = None
    quote_day_counter: str | None = None
    forward_start_tenor: str | None = None
    settlement_days: int | None = None
    index_tenor: str | None = None
    basis_leg_tenors: tuple[str, str] | None = None
    future: FutureMarketQuoteSpec | None = None


@dataclass(frozen=True, slots=True)
class ResolvedDepositConventionSpec:
    """Deposit helper terms resolved from one ORE convention definition."""
    identifier: str
    index_based: bool
    index_name: str | None = None
    calendar: str | None = None
    business_day_convention: str | None = None
    end_of_month: bool | None = None
    day_counter: str | None = None
    settlement_days: int | None = None


@dataclass(frozen=True, slots=True)
class ResolvedOisConventionSpec:
    """OIS helper terms resolved from one ORE convention definition."""
    identifier: str
    index_name: str
    spot_lag: int
    payment_lag: int
    payment_frequency: str
    payment_convention: str
    fixed_convention: str
    fixed_day_counter: str
    fixed_calendar: str | None
    payment_calendar: str | None
    rule: str
    end_of_month: bool
    rate_cutoff: int = 0


@dataclass(frozen=True, slots=True)
class ResolvedFraConventionSpec:
    """Named term index selected by an ORE FRA segment."""
    identifier: str
    index_name: str


@dataclass(frozen=True, slots=True)
class ResolvedFutureConventionSpec:
    identifier: str
    index_name: str
    netting_type: str
    date_rule: str
    calendar: str | None


@dataclass(frozen=True, slots=True)
class ResolvedSwapConventionSpec:
    """Fixed-leg schedule terms and projection index selected by an ORE swap."""
    identifier: str
    index_name: str
    fixed_calendar: str | None
    fixed_frequency: str
    fixed_convention: str | None
    fixed_day_counter: str
    float_frequency: str | None = None
    subperiod_coupon_type: str = "Compounding"


@dataclass(frozen=True, slots=True)
class ResolvedTenorBasisConventionSpec:
    """Explicit ORE pay/receive and spread placement for a tenor-basis segment."""
    identifier: str
    pay_index: str
    receive_index: str
    pay_frequency: str
    receive_frequency: str
    spread_on_receive: bool
    include_spread: bool
    subperiod_coupon_type: str


@dataclass(frozen=True, slots=True)
class ResolvedAverageOisConventionSpec:
    """Native Average OIS fixed and overnight schedule terms."""

    identifier: str
    index_name: str
    spot_lag: int
    fixed_tenor: str
    fixed_day_counter: str
    fixed_calendar: str
    fixed_convention: str
    fixed_payment_convention: str
    on_tenor: str
    rate_cutoff: int
    fixed_frequency: str = "Annual"  # parsed but not used by native helper


@dataclass(frozen=True, slots=True)
class AverageOisCompositeSpec:
    """One composite calibration instrument has two independent source quotes."""

    rate_quote_id: str
    spread_quote_id: str
    tenor: str

    def __post_init__(self):
        if not self.rate_quote_id or not self.spread_quote_id or not self.tenor or (
                self.rate_quote_id == self.spread_quote_id):
            raise ValueError("Average OIS must bind distinct rate and spread source IDs")


@dataclass(frozen=True, slots=True)
class CurveHelperSegmentSpec:
    """Typed helper segment with its selected quotes and resolved terms."""
    segment_type: str
    convention_id: str
    quote_ids: tuple[str, ...]
    segment_tag: str = "Simple"
    deposit: ResolvedDepositConventionSpec | None = None
    ois: ResolvedOisConventionSpec | None = None
    fra: ResolvedFraConventionSpec | None = None
    swap: ResolvedSwapConventionSpec | None = None
    tenor_basis: ResolvedTenorBasisConventionSpec | None = None
    projection_curve: str | None = None
    projection_curve_pay: str | None = None
    projection_curve_receive: str | None = None
    pillar_choice: str = "LastRelevantDate"
    duplicate_pillar_policy: str = "KeepLast"
    priority: int = 0
    min_distance: int = 1
    future: ResolvedFutureConventionSpec | None = None
    average_ois: ResolvedAverageOisConventionSpec | None = None
    average_ois_quotes: tuple[AverageOisCompositeSpec, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "quote_ids", tuple(self.quote_ids))
        if (not self.convention_id.strip() or not self.quote_ids
                or len(self.quote_ids) != len(set(self.quote_ids))):
            raise ValueError("helper segment requires a convention and unique quote IDs")
        if self.segment_type == "Deposit":
            valid = (self.deposit is not None and self.ois is None and self.fra is None
                     and self.swap is None and self.tenor_basis is None)
        elif self.segment_type == "OIS":
            valid = (self.ois is not None and self.deposit is None and self.fra is None
                     and self.swap is None and self.tenor_basis is None)
        elif self.segment_type == "FRA":
            valid = (self.fra is not None and self.deposit is None and self.ois is None
                     and self.swap is None and self.tenor_basis is None)
        elif self.segment_type == "Swap":
            valid = (self.swap is not None and self.deposit is None and self.ois is None
                     and self.fra is None and self.tenor_basis is None)
        elif self.segment_type == "Tenor Basis Swap":
            valid = (self.tenor_basis is not None and self.deposit is None and self.ois is None
                     and self.fra is None and self.swap is None)
        elif self.segment_type == "Future":
            valid = (self.future is not None and all(item is None for item in (
                self.deposit, self.ois, self.fra, self.swap, self.tenor_basis)))
        elif self.segment_type == "Average OIS":
            valid = (self.average_ois is not None and self.deposit is None and self.ois is None
                     and self.fra is None and self.swap is None and self.tenor_basis is None)
            composites = tuple(self.average_ois_quotes)
            object.__setattr__(self, "average_ois_quotes", composites)
            if (not composites or any(not isinstance(row,AverageOisCompositeSpec) for row in composites)
                    or tuple(key for row in composites for key in (row.rate_quote_id,row.spread_quote_id)) != self.quote_ids
                    or self.pillar_choice not in {"LastRelevantDate","MaturityDate"}):
                raise ValueError("Average OIS segment requires exact composite source membership and pillar policy")
        else:
            valid = False
        if (not valid or (self.segment_type != "Future" and self.future is not None)
                or (self.segment_type != "Average OIS"
                          and (self.average_ois is not None or self.average_ois_quotes))):
            raise ValueError("helper segment terms do not match its instrument type")


@dataclass(frozen=True, slots=True)
class ZeroRateConventionSpec:
    """Resolved fields used by ORE's direct tenor-based zero curve path."""
    identifier: str
    day_counter: str
    compounding: str
    compounding_frequency: str
    tenor_calendar: str
    spot_lag: int
    spot_calendar: str | None
    roll_convention: str
    end_of_month: bool


@dataclass(frozen=True, slots=True)
class SelectedCurveSpec:
    """Curve configuration selected by the complete TodayMarket reference."""
    curve_id: str
    currency: str
    interpolation_variable: str
    interpolation_method: str
    day_counter: str
    extrapolate: bool
    extrapolation_method: str
    quote_specs: tuple[CurveQuoteSpec, ...]
    zero_convention: ZeroRateConventionSpec | None = None
    index_overrides: Mapping[str, IndexOverrideSpec] = field(default_factory=dict)
    helper_segments: tuple[CurveHelperSegmentSpec, ...] = ()
    discount_curve_id: str | None = None
    at_par_coupons: bool = True
    calibration_fixings: Mapping[tuple[str, date], float] = field(default_factory=dict)
    calibration_fixing_sha256: str | None = None

    def __post_init__(self) -> None:
        if type(self.at_par_coupons) is not bool:
            raise ValueError("curve coupon policy must be an explicit boolean")
        object.__setattr__(self, "index_overrides", MappingProxyType(dict(self.index_overrides)))
        object.__setattr__(self, "helper_segments", tuple(self.helper_segments))
        object.__setattr__(self, "calibration_fixings", MappingProxyType(dict(self.calibration_fixings)))
