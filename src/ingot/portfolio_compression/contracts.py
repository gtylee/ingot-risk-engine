"""Exact contractual cashflow buckets and compact source trade audit membership."""
from __future__ import annotations

from dataclasses import dataclass, field, InitVar
from datetime import date
from hashlib import sha256
from math import isfinite, fsum

import numpy as np

from ingot.domain.cashflows import CashflowSpec
from ingot.portfolio_compression.source import CompressionSource
from ingot.portfolio_compression.incremental_totals import _VerifiedIncrementalTotals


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


def _audit_bucket_totals(audit: TradeBucketAudit, bucket_count: int):
    """Exact, deterministic summation of the immutable contribution rows."""
    members = audit.bucket_ids
    if not len(members) or int(members.max()) >= bucket_count:
        raise ValueError("audit references a nonexistent contractual bucket")
    counts = np.bincount(members, minlength=bucket_count)
    if not counts.all():
        raise ValueError("every contractual bucket must have an original contribution")
    order = np.argsort(members, kind="stable")
    constants, slopes = audit.constants[order], audit.rate_slopes[order]
    bounds = np.concatenate(([0], np.cumsum(counts)))
    return tuple((fsum(constants[lo:hi]), fsum(slopes[lo:hi]), int(count))
                 for lo,hi,count in zip(bounds[:-1],bounds[1:],counts,strict=True))


def _representative_flow(key, bucket_id):
    """A grid-only representative; never a synthetic economic or priced trade."""
    return CashflowSpec(f"compiled-bucket-{bucket_id}", 0, 0, key.payment_date,
        key.accrual_start, key.accrual_end, key.coupon_accrual, 1.0, False, key.currency,
        fixed_rate=0.0 if key.kind == "fixed" else None, index=key.index,
        fixing_date=key.fixing_date, index_value_date=key.index_value_date,
        index_maturity_date=key.index_maturity_date, index_accrual=key.index_accrual,
        index_day_count=key.index_day_count, coupon_day_count=key.coupon_day_count)


def _plan_fingerprint(plan):
    """Bind source, all coefficient levels, membership and full event geometry."""
    source = plan.source
    digest = sha256(repr((source.context,source.market_configuration,
                          source.fixings,source.settings)).encode())
    for trade in source.portfolio.trades:
        digest.update(repr(trade).encode())
    for name in ("buckets","pricing_buckets","bucket_to_pricing","netting_sets",
                 "market_grid_flows","fx_payment_dates","schedule_geometry_count"):
        digest.update(repr(getattr(plan,name)).encode())
    for name in ("offsets","bucket_ids","leg_numbers","cashflow_numbers","constants","rate_slopes"):
        digest.update(memoryview(getattr(plan.audit,name)).cast("B"))
    return digest.hexdigest()


# Plans are compiled once; dataclasses.replace cannot accidentally manufacture
# inconsistent economics with a stale audit/identity.
_COMPILED = object()


@dataclass(frozen=True, slots=True)
class CompressedPortfolio:
    """Model-independent resolved source book, audit and contractual identity."""

    source: CompressionSource = field(repr=False)
    buckets: tuple[CashflowBucket, ...]
    pricing_buckets: tuple[PricingBucket, ...]
    bucket_to_pricing: tuple[int, ...]
    audit: TradeBucketAudit = field(repr=False)
    netting_sets: tuple[str, ...]
    market_grid_flows: tuple[CashflowSpec, ...] = field(repr=False)
    fx_payment_dates: tuple[date, ...]
    schedule_geometry_count: int
    identity: str = field(init=False)
    _seal: InitVar[object | None] = None
    _incremental_totals: InitVar[_VerifiedIncrementalTotals | None] = None

    def __post_init__(self, _seal, _incremental_totals):
        if _seal is not _COMPILED:
            raise ValueError("compressed portfolios must be created by prepare_compressed_portfolio")
        if not isinstance(self.source,CompressionSource) or not isinstance(self.audit,TradeBucketAudit):
            raise TypeError("compiled portfolios require immutable typed source and membership")
        for name in ("buckets","pricing_buckets","bucket_to_pricing","netting_sets","market_grid_flows","fx_payment_dates"):
            object.__setattr__(self,name,tuple(getattr(self,name)))
        ids = tuple(t.trade_id for t in self.source.portfolio.trades)
        nets = tuple(dict.fromkeys(t.netting_set for t in self.source.portfolio.trades))
        if (self.audit.trade_ids != ids or self.netting_sets != nets
                or len(self.bucket_to_pricing) != len(self.buckets) or not self.buckets
                or sum(b.contribution_count for b in self.buckets) != self.audit.contribution_count
                or self.audit.contribution_count == 0 or int(self.audit.bucket_ids.max()) >= len(self.buckets)
                or any(i < 0 or i >= len(self.pricing_buckets) for i in self.bucket_to_pricing)
                or any(PricingShapeKey.from_contract(b.key) != self.pricing_buckets[i].key
                       for b,i in zip(self.buckets,self.bucket_to_pricing,strict=True))
                or any(b.key.netting_set not in nets for b in self.buckets)
                or type(self.schedule_geometry_count) is not int or self.schedule_geometry_count < 0):
            raise ValueError("compressed plan does not bind the complete original source portfolio")
        self._validate_economics(_incremental_totals)
        object.__setattr__(self, "identity", _plan_fingerprint(self))

    @classmethod
    def _from_compiler(cls, source, buckets, pricing_buckets, membership, audit,
                       netting_sets, flows, payments, geometry_count):
        return cls(source, buckets, pricing_buckets, membership, audit, netting_sets,
                   flows, payments, geometry_count, _seal=_COMPILED)

    @classmethod
    def _from_verified_update(cls, source, buckets, pricing_buckets, membership, audit,
                              netting_sets, flows, payments, geometry_count, proof):
        return cls(source, buckets, pricing_buckets, membership, audit, netting_sets,
                   flows, payments, geometry_count, _seal=_COMPILED, _incremental_totals=proof)

    def _validate_economics(self, proof=None):
        if proof is not None:
            if (type(proof) is not _VerifiedIncrementalTotals
                    or type(proof.previous) is not CompressedPortfolio
                    or proof.source is not self.source or proof.audit is not self.audit
                    or proof.keys != tuple(b.key for b in self.buckets)
                    or proof.pricing_keys != tuple(b.key for b in self.pricing_buckets)
                    or proof.membership != self.bucket_to_pricing):
                raise ValueError("incremental coefficient evidence differs from current source audit")
            expected = proof.contract_totals
        else:
            expected = _audit_bucket_totals(self.audit,len(self.buckets))
        for bucket,(constant,slope,count) in zip(self.buckets,expected,strict=True):
            if (bucket.constant,bucket.rate_slope,bucket.contribution_count) != (constant,slope,count):
                raise ValueError("contractual bucket totals do not match the source membership audit")
        if proof is not None:
            pricing_expected = proof.pricing_totals
        else:
            constants = [[] for _ in self.pricing_buckets]
            slopes = [[] for _ in self.pricing_buckets]
            for bucket,i in zip(self.buckets,self.bucket_to_pricing,strict=True):
                constants[i].append(bucket.constant)
                slopes[i].append(bucket.rate_slope)
            pricing_expected = tuple((fsum(a),fsum(b),len(a))
                                     for a,b in zip(constants,slopes,strict=True))
        for bucket,expected in zip(self.pricing_buckets,pricing_expected,strict=True):
            if (bucket.constant,bucket.rate_slope,bucket.contract_bucket_count) != expected:
                raise ValueError("pricing shape totals do not match contractual buckets")
        trades = self.source.portfolio.trades
        legal = tuple(dict.fromkeys((t.netting_set,t.counterparty) for t in trades))
        legal_ids = {key:i for i,key in enumerate(legal)}
        trade_roles = np.fromiter((legal_ids[(t.netting_set,t.counterparty)] for t in trades),dtype=np.intp)
        bucket_roles = np.array([legal_ids[(b.key.netting_set,b.key.counterparty)] for b in self.buckets])
        member_roles = np.repeat(trade_roles,np.diff(self.audit.offsets).astype(np.intp))
        if not np.array_equal(member_roles,bucket_roles[self.audit.bucket_ids]):
            raise ValueError("source audit member is assigned across a legal netting boundary")
        expected_flows = tuple(_representative_flow(bucket.key,i) for i,bucket in enumerate(self.buckets)
                               if bucket.key.kind != "fx_delivery")
        expected_payments = tuple(sorted({b.key.payment_date for b in self.buckets if b.key.kind=="fx_delivery"}))
        if self.market_grid_flows != expected_flows or self.fx_payment_dates != expected_payments:
            raise ValueError("compressed market event grid does not match all original buckets")

    @property
    def compression_ratio(self):
        return self.audit.contribution_count / len(self.buckets)

    @property
    def pricing_compression_ratio(self):
        return self.audit.contribution_count / len(self.pricing_buckets)
