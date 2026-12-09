"""Compile local linear contracts to exact signed cashflow buckets before Monte Carlo."""
from __future__ import annotations

from array import array
from dataclasses import fields, replace
from hashlib import sha256
from math import fsum, isfinite

from ingot.cashflows.native_swaps import native_swap_schedule
from ingot.cashflows.schedules import compile_schedule
from ingot.conventions.indices import resolve_index
from ingot.domain.cashflows import CashflowSpec
from ingot.domain.trades import Swap, SwapLeg, FXForward
from ingot.errors import UnsupportedAnalyticsError
from ingot.native_cross_currency import CrossCurrencyLgmRequest
from ingot.portfolio_compression.contracts import (
    CashflowBucketKey, CashflowBucket, PricingShapeKey, PricingBucket,
    TradeBucketAudit, CompressedLgmPlan,
)
from ingot.scenario_pricing.lgm_swap_paths import local_swap_coupon_amount


# Schedule geometry excludes only pure cash amount inputs. Using dataclass
# fields rather than hand-picking conventions keeps new schedule fields in
# the key by default.
_GEOMETRY_FIELDS = tuple(f.name for f in fields(SwapLeg)
                         if f.name not in {"notional", "payer", "fixed_rate", "spread"})


class _Neumaier:
    """Streaming compensated sums, bounded by the number of buckets."""
    __slots__ = ("total", "correction")

    def __init__(self):
        self.total = self.correction = 0.0

    def add(self, value):
        current = self.total
        updated = current + value
        self.correction += ((current - updated) + value if abs(current) >= abs(value)
                            else (value - updated) + current)
        self.total = updated

    def value(self):
        result = fsum((self.total, self.correction))
        if not isfinite(result):
            raise ValueError("compressed cashflow coefficient overflowed")
        return result


class _Coefficients:
    __slots__ = ("constant", "slope", "count")

    def __init__(self):
        self.constant, self.slope = _Neumaier(), _Neumaier()
        self.count = 0

    def add(self, constant, slope):
        if not isfinite(constant) or not isfinite(slope):
            raise ValueError("source cashflow coefficients must be finite")
        self.constant.add(constant)
        self.slope.add(slope)
        self.count += 1


class _Compiler:
    def __init__(self, request):
        self.request = request
        self.asof = request.context.asof
        self.discounts = request.market_configuration.discount_curves
        self.projections = request.market_configuration.projection_curves
        self.geometry = {}
        self.leg_bindings = {}
        self.keys = []
        self.bucket_ids = {}
        self.coefficients = []
        self.counterparties = {}
        self.offsets = array('Q', [0])
        self.members = array('I')
        self.legs = array('I')
        self.flows = array('I')
        self.constants = array('d')
        self.slopes = array('d')
        self.fx_payment_dates = set()

    def bucket(self, key):
        found = self.bucket_ids.get(key)
        if found is None:
            found = len(self.keys)
            self.bucket_ids[key] = found
            self.keys.append(key)
            self.coefficients.append(_Coefficients())
        return found

    def contribution(self, bucket, leg, number, constant, slope):
        self.coefficients[bucket].add(constant, slope)
        self.members.append(bucket)
        self.legs.append(leg)
        self.flows.append(number)
        self.constants.append(constant)
        self.slopes.append(slope)

    def schedule(self, leg, geometry_key):
        if geometry_key not in self.geometry:
            if leg.leg_type == "fixed" and leg.spread != 0:
                raise UnsupportedAnalyticsError("native LGM does not support a fixed leg spread")
            if leg.leg_type == "float" and resolve_index(leg.index).overnight:
                raise UnsupportedAnalyticsError("compressed LGM supports term indexed coupons, not overnight coupons")
            normal = replace(leg, notional=1.0, payer=False, spread=0.0,
                             fixed_rate=0.0 if leg.leg_type == "fixed" else None)
            self.geometry[geometry_key] = compile_schedule(native_swap_schedule(normal))
        return self.geometry[geometry_key]

    def bound_leg(self, trade, leg, geometry_key):
        binding_key = (trade.netting_set, trade.counterparty, geometry_key)
        if binding_key not in self.leg_bindings:
            rows = []
            for coupon in self.schedule(leg, geometry_key):
                if coupon.payment_date <= self.asof:
                    continue
                index = coupon.index_dates
                base = (trade.netting_set, trade.counterparty, leg.currency,
                        self.discounts[leg.currency])
                geometry = (coupon.payment_date, coupon.accrual_start, coupon.accrual_end,
                            coupon.coupon_accrual, leg.day_count)
                rate = None
                if index is None:
                    if leg.leg_type != "fixed":
                        raise UnsupportedAnalyticsError("floating swap has no resolved term index dates")
                    key = CashflowBucketKey(*base, "fixed", *geometry)
                else:
                    fixing = index.fixing_date
                    if fixing <= self.asof:
                        if fixing == self.asof and self.request.settings.today_fixing == "projected":
                            raise UnsupportedAnalyticsError("compression requires an observed today fixing or strictly future term fixing")
                        try:
                            rate = self.request.market.fixings[(leg.index, fixing)]
                        except KeyError as exc:
                            raise ValueError(f"missing historical swap fixing: {(leg.index, fixing)}") from exc
                    kind = "observed" if rate is not None else "simulated"
                    key = CashflowBucketKey(*base, kind, *geometry,
                        leg.index, self.projections[leg.index], fixing, index.value_date,
                        index.maturity_date, index.index_accrual, index.convention.day_count, rate)
                rows.append((self.bucket(key), coupon.number, coupon.coupon_accrual, key.kind, rate))
            self.leg_bindings[binding_key] = tuple(rows)
        return self.leg_bindings[binding_key]

    def swap(self, trade):
        if len(trade.legs) < 2:
            raise UnsupportedAnalyticsError("compressed native LGM requires at least two local swap legs")
        if len({leg.currency for leg in trade.legs}) != 1:
            raise UnsupportedAnalyticsError("linear compression currently supports local IRS, not CCS")
        for leg_number, leg in enumerate(trade.legs, 1):
            # Validate each source economic term, not just the first geometry
            # representative cached under identical schedule conventions.
            if leg.leg_type == "fixed" and leg.spread != 0:
                raise UnsupportedAnalyticsError("native LGM does not support a fixed leg spread")
            geometry_key = tuple(getattr(leg, name) for name in _GEOMETRY_FIELDS)
            scale = -leg.notional if leg.payer else leg.notional
            for bucket, number, accrual, kind, rate in self.bound_leg(trade, leg, geometry_key):
                signed_accrual = scale * accrual
                if kind == "fixed":
                    constant = local_swap_coupon_amount(signed_accrual, leg.fixed_rate, 0.0)
                    slope = 0.0
                elif kind == "observed":
                    constant = local_swap_coupon_amount(signed_accrual, rate, leg.spread)
                    slope = 0.0
                else:
                    constant, slope = signed_accrual * leg.spread, signed_accrual
                self.contribution(bucket, leg_number, number, constant, slope)

    def fx_forward(self, trade):
        if trade.maturity <= self.asof:
            return
        self.fx_payment_dates.add(trade.maturity)
        for leg, currency, amount in ((1, trade.bought_currency, trade.bought_amount),
                                      (2, trade.sold_currency, -trade.sold_amount)):
            key = CashflowBucketKey(trade.netting_set, trade.counterparty, currency,
                                    self.discounts[currency], "fx_delivery", trade.maturity)
            self.contribution(self.bucket(key), leg, 1, amount, 0.0)

    def add(self, trade):
        existing = self.counterparties.setdefault(trade.netting_set, trade.counterparty)
        if existing != trade.counterparty:
            raise ValueError("a legal netting set cannot mix counterparties")
        if isinstance(trade, Swap):
            self.swap(trade)
        elif isinstance(trade, FXForward):
            self.fx_forward(trade)
        else:
            raise UnsupportedAnalyticsError("compressed LGM supports only local IRS and plain deliverable FX forwards")
        self.offsets.append(len(self.members))


def _representative_flow(key, bucket_id):
    """Retain all original event and curve geometry, even zero-cancelled buckets.

    This is used only to generate the unchanged source market path grid,
    never as a synthetic economic trade or a priced cashflow.
    """
    return CashflowSpec(f"compiled-bucket-{bucket_id}", 0, 0, key.payment_date,
        key.accrual_start, key.accrual_end, key.coupon_accrual, 1.0, False, key.currency,
        fixed_rate=0.0 if key.kind == "fixed" else None, index=key.index,
        fixing_date=key.fixing_date, index_value_date=key.index_value_date,
        index_maturity_date=key.index_maturity_date, index_accrual=key.index_accrual,
        index_day_count=key.index_day_count, coupon_day_count=key.coupon_day_count)


def _pricing_shapes(buckets):
    """Coalesce identical path VALUE shapes after preserving full contract keys."""
    shapes, ids, sums, membership = [], {}, [], []
    for bucket in buckets:
        shape = PricingShapeKey.from_contract(bucket.key)
        found = ids.get(shape)
        if found is None:
            found = len(shapes)
            ids[shape] = found
            shapes.append(shape)
            sums.append(_Coefficients())
        sums[found].add(bucket.constant, bucket.rate_slope)
        membership.append(found)
    return tuple(PricingBucket(shape, coeff.constant.value(), coeff.slope.value(), coeff.count)
                 for shape, coeff in zip(shapes, sums, strict=True)), tuple(membership)


def prepare_compressed_lgm(request: CrossCurrencyLgmRequest) -> CompressedLgmPlan:
    """Prepare immutable economic coefficients and compact trade audit without paths.

    This typed, opt-in native route does not rewrite source trades or legal
    agreements.  Fixed rates/spreads can differ because they combine into
    signed deterministic intercepts; simulated index dependence remains a
    distinct signed slope on the exact named fixing and period.
    """
    if not isinstance(request, CrossCurrencyLgmRequest):
        raise TypeError("compressed LGM requires a typed CrossCurrencyLgmRequest")
    if request.settings.include_settlement_date_flows or request.settings.use_at_par_coupons_trades:
        raise UnsupportedAnalyticsError("compression requires indexed term and ex-payment native marks")
    compiler = _Compiler(request)
    digest = sha256(repr((request.context, request.market, request.market_configuration,
        request.model, request.scenario, request.credit, request.spots, request.settings)).encode())
    for trade in request.portfolio.trades:
        compiler.add(trade)
        digest.update(repr(trade).encode())
    if not compiler.keys:
        raise UnsupportedAnalyticsError("compressed LGM requires live contractual payments")
    buckets = tuple(CashflowBucket(key, coeff.constant.value(), coeff.slope.value(), coeff.count)
                    for key, coeff in zip(compiler.keys, compiler.coefficients, strict=True))
    pricing, membership = _pricing_shapes(buckets)
    audit = TradeBucketAudit(tuple(t.trade_id for t in request.portfolio.trades),
        compiler.offsets, compiler.members, compiler.legs, compiler.flows, compiler.constants, compiler.slopes)
    reps = tuple(_representative_flow(bucket.key, i) for i, bucket in enumerate(buckets)
                 if bucket.key.kind != "fx_delivery")
    for bucket in buckets:
        digest.update(repr(bucket).encode())
    for name in ("offsets", "bucket_ids", "leg_numbers", "cashflow_numbers", "constants", "rate_slopes"):
        digest.update(memoryview(getattr(audit, name)).cast('B'))
    return CompressedLgmPlan(request, buckets, pricing, membership, audit,
        tuple(compiler.counterparties), reps, tuple(sorted(compiler.fx_payment_dates)),
        digest.hexdigest(), len(compiler.geometry))
