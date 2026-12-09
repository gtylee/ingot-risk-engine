"""Exact contractual cashflow buckets and compact source trade audit membership."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from math import isfinite

import numpy as np

from ingot.domain.cashflows import CashflowSpec
from ingot.native_cross_currency import CrossCurrencyLgmRequest


@dataclass(frozen=True, slots=True)
class CashflowBucketKey:
    """Contractual identity: only identical economics share coefficient sums.

    Spread and fixed-rate differences are represented by their exact signed
    constant coefficients. Indexed gearing is explicit (the native local IRS
    contract currently supports unit gearing only). No cross-netting or
    cross-currency compression is possible.
    """

    netting_set: str
    counterparty: str
    currency: str
    discount_curve: str
    kind: str
    payment_date: date
    accrual_start: date | None = None
    accrual_end: date | None = None
    coupon_accrual: float | None = None
    coupon_day_count: str | None = None
    index: str | None = None
    projection_curve: str | None = None
    fixing_date: date | None = None
    index_value_date: date | None = None
    index_maturity_date: date | None = None
    index_accrual: float | None = None
    index_day_count: str | None = None
    observed_fixing: float | None = None
    gearing: float = 1.0

    def __post_init__(self):
        if (not self.netting_set or not self.counterparty or not self.currency
                or not self.discount_curve or self.kind not in {"fixed", "observed", "simulated", "fx_delivery"}
                or type(self.payment_date) is not date or self.gearing != 1.0):
            raise ValueError("compressed cashflow requires exact source identity and unit gearing")
        index_fields = (self.index, self.projection_curve, self.fixing_date, self.index_value_date,
                        self.index_maturity_date, self.index_accrual, self.index_day_count)
        coupon_fields = (self.accrual_start, self.accrual_end, self.coupon_accrual, self.coupon_day_count)
        if self.kind == "fx_delivery":
            if any(value is not None for value in (*index_fields, *coupon_fields, self.observed_fixing)):
                raise ValueError("deliverable FX bucket must not contain coupon geometry")
        elif (any(value is None for value in coupon_fields)
                or not self.accrual_start < self.accrual_end
                or not isfinite(self.coupon_accrual) or self.coupon_accrual <= 0):
            raise ValueError("swap bucket requires exact contractual accrual dates and clock")
        if self.kind in {"observed", "simulated"}:
            if (any(value is None for value in index_fields)
                    or not self.fixing_date <= self.index_value_date < self.index_maturity_date
                    or not isfinite(self.index_accrual) or self.index_accrual <= 0):
                raise ValueError("indexed bucket requires named curve/fixing and exact index period")
            if (self.kind == "observed") != (self.observed_fixing is not None):
                raise ValueError("historical and stochastic fixing buckets are distinct")
            if self.observed_fixing is not None and not isfinite(self.observed_fixing):
                raise ValueError("observed fixing must be finite")
        elif any(value is not None for value in index_fields) or self.observed_fixing is not None:
            raise ValueError("non-indexed bucket must not contain an index fixing")


@dataclass(frozen=True, slots=True)
class CashflowBucket:
    """Net signed constant amount plus rate slope on the exact contractual key."""

    key: CashflowBucketKey
    constant: float
    rate_slope: float
    contribution_count: int

    def __post_init__(self):
        if (not isinstance(self.key, CashflowBucketKey) or not isfinite(self.constant)
                or not isfinite(self.rate_slope) or type(self.contribution_count) is not int
                or self.contribution_count <= 0
                or (self.key.kind != "simulated" and self.rate_slope != 0.0)):
            raise ValueError("invalid compressed bucket coefficient or source count")


@dataclass(frozen=True, slots=True)
class PricingShapeKey:
    """Minimal identical path-value shape, still scoped to one legal net."""

    netting_set: str
    currency: str
    discount_curve: str
    payment_date: date
    index: str | None = None
    projection_curve: str | None = None
    fixing_date: date | None = None
    index_value_date: date | None = None
    index_maturity_date: date | None = None
    index_accrual: float | None = None

    def __post_init__(self):
        fields = (self.index, self.projection_curve, self.fixing_date, self.index_value_date,
                  self.index_maturity_date, self.index_accrual)
        if (not self.netting_set or not self.currency or not self.discount_curve
                or type(self.payment_date) is not date
                or (any(value is not None for value in fields)
                    and (any(value is None for value in fields)
                         or not self.fixing_date <= self.index_value_date < self.index_maturity_date
                         or not isfinite(self.index_accrual) or self.index_accrual <= 0))):
            raise ValueError("pricing shape requires complete source valuation coordinates")

    @classmethod
    def from_contract(cls, key):
        base = (key.netting_set, key.currency, key.discount_curve, key.payment_date)
        if key.kind != "simulated":
            return cls(*base)
        return cls(*base, key.index, key.projection_curve, key.fixing_date,
                   key.index_value_date, key.index_maturity_date, key.index_accrual)


@dataclass(frozen=True, slots=True)
class PricingBucket:
    key: PricingShapeKey
    constant: float
    rate_slope: float
    contract_bucket_count: int

    def __post_init__(self):
        if (not isinstance(self.key, PricingShapeKey) or not isfinite(self.constant)
                or not isfinite(self.rate_slope) or type(self.contract_bucket_count) is not int
                or self.contract_bucket_count <= 0 or (self.key.index is None and self.rate_slope != 0.0)):
            raise ValueError("invalid compressed pricing coefficient")


@dataclass(frozen=True, slots=True)
class TradeContribution:
    bucket_id: int
    leg_number: int
    cashflow_number: int
    constant: float
    rate_slope: float


@dataclass(frozen=True, slots=True, init=False)
class TradeBucketAudit:
    """Compact CSR membership; one source trade can reference many buckets.

    The immutable byte buffers hold one row per live contractual contribution,
    including signed slope and constant. Properties return read-only views
    with independent array metadata, so callers cannot reshape the stored audit.
    """

    trade_ids: tuple[str, ...]
    _offsets: bytes = field(repr=False, compare=False)
    _bucket_ids: bytes = field(repr=False, compare=False)
    _leg_numbers: bytes = field(repr=False, compare=False)
    _cashflow_numbers: bytes = field(repr=False, compare=False)
    _constants: bytes = field(repr=False, compare=False)
    _rate_slopes: bytes = field(repr=False, compare=False)

    def __init__(self, trade_ids, offsets, bucket_ids, leg_numbers, cashflow_numbers, constants, rate_slopes):
        ids = tuple(trade_ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("compression audit requires unique source trade IDs")
        object.__setattr__(self, "trade_ids", ids)
        for name, values, dtype in (("offsets", offsets, np.uint64), ("bucket_ids", bucket_ids, np.uint32),
                              ("leg_numbers", leg_numbers, np.uint32), ("cashflow_numbers", cashflow_numbers, np.uint32),
                              ("constants", constants, np.float64), ("rate_slopes", rate_slopes, np.float64)):
            data = np.asarray(values, dtype=dtype)
            if data.ndim != 1:
                raise ValueError("audit membership arrays must be one-dimensional")
            object.__setattr__(self, "_" + name, data.tobytes())
        n = len(self.bucket_ids)
        if (len(self.offsets) != len(ids)+1 or self.offsets[0] != 0 or self.offsets[-1] != n
                or np.any(self.offsets[1:] < self.offsets[:-1])
                or any(len(getattr(self,name)) != n for name in ("leg_numbers", "cashflow_numbers", "constants", "rate_slopes"))
                or not np.isfinite(self.constants).all() or not np.isfinite(self.rate_slopes).all()):
            raise ValueError("invalid compressed source audit membership axes")

    @property
    def offsets(self):
        return np.frombuffer(self._offsets, dtype=np.uint64)

    @property
    def bucket_ids(self):
        return np.frombuffer(self._bucket_ids, dtype=np.uint32)

    @property
    def leg_numbers(self):
        return np.frombuffer(self._leg_numbers, dtype=np.uint32)

    @property
    def cashflow_numbers(self):
        return np.frombuffer(self._cashflow_numbers, dtype=np.uint32)

    @property
    def constants(self):
        return np.frombuffer(self._constants, dtype=np.float64)

    @property
    def rate_slopes(self):
        return np.frombuffer(self._rate_slopes, dtype=np.float64)

    @property
    def contribution_count(self):
        return len(self.bucket_ids)

    @property
    def retained_bytes(self):
        return sum(getattr(self, name).nbytes for name in ("offsets", "bucket_ids", "leg_numbers",
                       "cashflow_numbers", "constants", "rate_slopes"))

    def contributions_for(self, trade_id: str) -> tuple[TradeContribution, ...]:
        try:
            i = self.trade_ids.index(trade_id)
        except ValueError as exc:
            raise KeyError(trade_id) from exc
        lo, hi = self.offsets[i:i+2]
        return tuple(TradeContribution(int(bucket), int(leg), int(flow), float(constant), float(slope))
                     for bucket, leg, flow, constant, slope in zip(
                         self.bucket_ids[lo:hi], self.leg_numbers[lo:hi], self.cashflow_numbers[lo:hi],
                         self.constants[lo:hi], self.rate_slopes[lo:hi], strict=True))


@dataclass(frozen=True, slots=True)
class CompressedLgmPlan:
    """Prepared source book and audit, before scenarios or any path cube."""

    request: CrossCurrencyLgmRequest = field(repr=False)
    buckets: tuple[CashflowBucket, ...]
    pricing_buckets: tuple[PricingBucket, ...]
    bucket_to_pricing: tuple[int, ...]
    audit: TradeBucketAudit = field(repr=False)
    netting_sets: tuple[str, ...]
    market_grid_flows: tuple[CashflowSpec, ...] = field(repr=False)
    fx_payment_dates: tuple[date, ...]
    identity: str
    schedule_geometry_count: int

    def __post_init__(self):
        ids = tuple(t.trade_id for t in self.request.portfolio.trades)
        nets = tuple(dict.fromkeys(t.netting_set for t in self.request.portfolio.trades))
        if (self.audit.trade_ids != ids or self.netting_sets != nets
                or len(self.bucket_to_pricing) != len(self.buckets) or not self.buckets
                or sum(b.contribution_count for b in self.buckets) != self.audit.contribution_count
                or self.audit.contribution_count == 0 or int(self.audit.bucket_ids.max()) >= len(self.buckets)
                or any(i < 0 or i >= len(self.pricing_buckets) for i in self.bucket_to_pricing)
                or any(PricingShapeKey.from_contract(b.key) != self.pricing_buckets[i].key
                       for b,i in zip(self.buckets,self.bucket_to_pricing,strict=True))
                or any(b.key.netting_set not in nets for b in self.buckets)
                or len(self.identity) != 64 or any(c not in "0123456789abcdef" for c in self.identity)):
            raise ValueError("compressed plan does not bind the complete original source portfolio")

    @property
    def compression_ratio(self):
        return self.audit.contribution_count / len(self.buckets)

    @property
    def pricing_compression_ratio(self):
        return self.audit.contribution_count / len(self.pricing_buckets)
