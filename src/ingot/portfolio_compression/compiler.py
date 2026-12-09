"""Compile local linear contracts to exact signed cashflow buckets before Monte Carlo."""
from __future__ import annotations

from array import array
from dataclasses import fields, replace
from math import fsum, isfinite

from ingot.cashflows.native_swaps import native_swap_schedule
from ingot.cashflows.schedules import compile_schedule
from ingot.conventions.indices import resolve_index
from ingot.domain.trades import Swap, SwapLeg, FXForward
from ingot.errors import UnsupportedAnalyticsError
from ingot.domain.analytics_request import Portfolio, ValuationSettings
from ingot.domain.context import ValuationContext
from ingot.market.native_inputs import MarketConfiguration
from ingot.portfolio_compression.source import CompressionSource
from ingot.portfolio_compression.contracts import (
    CashflowBucketKey, CashflowBucket, PricingShapeKey, PricingBucket,
    TradeBucketAudit, CompressedPortfolio, _audit_bucket_totals, _representative_flow,
)
from ingot.scenario_pricing.lgm_swap_paths import local_swap_coupon_amount


# Schedule geometry excludes only pure cash amount inputs. Using dataclass
# fields rather than hand-picking conventions keeps new schedule fields in
# the key by default.
_GEOMETRY_FIELDS = tuple(f.name for f in fields(SwapLeg)
                         if f.name not in {"notional", "payer", "fixed_rate", "spread"})


def _audit_row_limit(trade_count, max_audit_bytes):
    """Exact bytes retained by the immutable CSR buffers (not peak RSS)."""
    if max_audit_bytes is None:
        return None
    if type(max_audit_bytes) is not int or max_audit_bytes <= 0:
        raise ValueError("compression audit byte cap must be a positive integer")
    available = max_audit_bytes - 8 * (trade_count + 1)
    if available < 0:
        raise ValueError("compression audit byte cap exceeded")
    return available // 28


class _Compiler:
    def __init__(self, source, *, max_audit_bytes=None):
        self.source = source
        self.asof = source.context.asof
        self.discounts = source.market_configuration.discount_curves
        self.projections = source.market_configuration.projection_curves
        self.geometry = {}
        self.leg_bindings = {}
        self.keys = []
        self.bucket_ids = {}
        self.counterparties = {}
        self.offsets = array('Q', [0])
        self.members = array('I')
        self.legs = array('I')
        self.flows = array('I')
        self.constants = array('d')
        self.slopes = array('d')
        self.fx_payment_dates = set()
        self._max_rows = _audit_row_limit(len(source.portfolio.trades), max_audit_bytes)

    def bucket(self, key):
        found = self.bucket_ids.get(key)
        if found is None:
            found = len(self.keys)
            self.bucket_ids[key] = found
            self.keys.append(key)
        return found

    def contribution(self, bucket, leg, number, constant, slope):
        if self._max_rows is not None and len(self.members) >= self._max_rows:
            raise ValueError("compression audit byte cap exceeded")
        if not isfinite(constant) or not isfinite(slope):
            raise ValueError("source cashflow coefficients must be finite")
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
                        if fixing == self.asof and self.source.settings.today_fixing == "projected":
                            raise UnsupportedAnalyticsError("compression requires an observed today fixing or strictly future term fixing")
                        try:
                            rate = self.source.fixings[(leg.index, fixing)]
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
            if leg.currency not in self.discounts:
                raise ValueError("local swap currency requires an explicitly configured discount curve")
            if leg.leg_type == "float" and (leg.index not in self.projections
                    or not leg.index.startswith(leg.currency+"-")):
                raise ValueError("local indexed coupon requires its exact named projection role")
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
        if not {trade.bought_currency,trade.sold_currency} <= set(self.discounts):
            raise ValueError("deliverable FX currencies require explicitly configured discount curves")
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


def _pricing_shapes(buckets):
    """Coalesce identical path VALUE shapes after preserving full contract keys."""
    shapes, ids, constants, slopes, membership = [], {}, [], [], []
    for bucket in buckets:
        shape = PricingShapeKey.from_contract(bucket.key)
        found = ids.get(shape)
        if found is None:
            found = len(shapes)
            ids[shape] = found
            shapes.append(shape)
            constants.append([])
            slopes.append([])
        constants[found].append(bucket.constant)
        slopes[found].append(bucket.rate_slope)
        membership.append(found)
    return tuple(PricingBucket(shape, fsum(a), fsum(b), len(a))
                 for shape,a,b in zip(shapes,constants,slopes,strict=True)), tuple(membership)


def prepare_compressed_portfolio(
    portfolio: Portfolio, *, context: ValuationContext,
    market_configuration: MarketConfiguration, fixings, settings: ValuationSettings = ValuationSettings(),
    max_audit_bytes: int | None = None,
) -> CompressedPortfolio:
    """Resolve contractual coefficients and compact audit WITHOUT a model or paths.

    No curve node values, model, scenario, credit or backend selection enters
    this portfolio's identity. An execution request validates those separately.
    Fixed rates/spreads combine into deterministic intercepts; simulated
    index dependence retains a slope on the exact named fixing and period.
    """
    source = CompressionSource(portfolio,context,market_configuration,fixings,settings)
    if settings.include_settlement_date_flows or settings.use_at_par_coupons_trades:
        raise UnsupportedAnalyticsError("compression requires indexed term and ex-payment native marks")
    compiler = _Compiler(source, max_audit_bytes=max_audit_bytes)
    for trade in portfolio.trades:
        compiler.add(trade)
    if not compiler.keys:
        raise UnsupportedAnalyticsError("compression requires live contractual payments")
    audit = TradeBucketAudit(tuple(t.trade_id for t in portfolio.trades),
        compiler.offsets, compiler.members, compiler.legs, compiler.flows, compiler.constants, compiler.slopes)
    totals = _audit_bucket_totals(audit,len(compiler.keys))
    buckets = tuple(CashflowBucket(key,constant,slope,count)
                    for key,(constant,slope,count) in zip(compiler.keys,totals,strict=True))
    pricing, membership = _pricing_shapes(buckets)
    reps = tuple(_representative_flow(bucket.key, i) for i, bucket in enumerate(buckets)
                 if bucket.key.kind != "fx_delivery")
    return CompressedPortfolio._from_compiler(source,buckets,pricing,membership,audit,
        tuple(compiler.counterparties),reps,tuple(sorted(compiler.fx_payment_dates)),len(compiler.geometry))
