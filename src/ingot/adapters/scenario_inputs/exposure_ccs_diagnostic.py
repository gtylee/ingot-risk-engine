"""Deterministic pricing diagnostic for configured cross-currency swaps.

Future FX-linked notionals use the pinned ORE FxIndex settlement-date forward
formula. This does not model stochastic FX/rate covariance or run requested XVA.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.ore_exercise_conventions import validate_standard_index_conventions
from ingot.adapters.ore_exposure_market_types import (
    ExposureMarketAssembly, OrdinaryCCSPricingMarket,
)
from ingot.adapters.product_inputs.ore_ccs import compile_exposure_ccs
from ingot.products.ccs import CCSContractBook
from ingot.adapters.scenario_inputs.exposure_ccs_path_source import _source_fixings
from ingot.adapters.scenario_inputs.ore_ccs_lgm_schedule import resolve_ore_fx_fixing_conventions
from ingot.conventions.indices import make_index
from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.cashflows.amounts import discounted_cashflow_value, signed_coupon_amount


class ExposureCCSPricingError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class CCSValuedFlow:
    trade_id: str
    flow_id: str
    kind: str
    payment_date: date
    currency: str
    signed_amount_local: float
    discount_factor: float
    fx_local_to_base: float
    present_value_base: float
    fixing_date: date | None = None
    rate: float | None = None
    source_fx_quote: float | None = None
    report_fixing_value: float | None = None


@dataclass(frozen=True)
class ExposureCCSDiagnostic:
    flows: tuple[CCSValuedFlow, ...]
    npv_base: Mapping[str, float]
    source_sha256: Mapping[str, str]
    max_forward_rate_residual: float
    base_currency: str
    unfulfilled_analytics: tuple[str, ...] = (
        "curves", "simulation", "xva", "reset FX/rate covariance and stochastic convexity")
    scope: str = "deterministic_pricing_diagnostic_original_ccs_no_full_analytic_acceptance"

    def __post_init__(self) -> None:
        object.__setattr__(self, "npv_base", MappingProxyType(dict(self.npv_base)))
        object.__setattr__(self, "source_sha256", MappingProxyType(dict(self.source_sha256)))


def _qd(day: date) -> ql.Date:
    return ql.Date.from_date(day)


def _pd(day: ql.Date) -> date:
    return date(day.year(), day.month(), day.dayOfMonth())


def _rate(index_name: str, fixing_day: date, accrual_start: date,
          accrual_end: date, asof: date,
          projection: ql.YieldTermStructure,
          fixings: Mapping[tuple[str, date], float], *, wrapped: bool=False) -> tuple[float, float, float]:
    if fixing_day < asof:
        try:
            fixing=fixings[index_name, fixing_day]
            return fixing, 0.0, fixing
        except KeyError as exc:
            raise ExposureCCSPricingError(f"missing historical fixing {index_name} {fixing_day}") from exc
    handle = ql.YieldTermStructureHandle(projection)
    index = make_index(index_name, forwarding_curve=handle)
    value, projection_end, tau = ql_ibor_coupon_projection_period(
        index, _qd(fixing_day), _qd(accrual_end), fixing_days=index.fixingDays(), at_par=True)
    coupon = ql.IborCoupon(_qd(accrual_end), 1.0, _qd(accrual_start),
                           _qd(accrual_end), index.fixingDays(), index, 1.0, 0.0,
                           dayCounter=ql.Actual360())
    ql.setCouponPricer(ql.Leg([coupon]), ql.BlackIborCouponPricer())
    if _pd(coupon.fixingDate()) != fixing_day:
        raise ExposureCCSPricingError("source coupon fixing date differs from at-par construction")
    # The source loader has excluded observed as-of values (or failed closed).
    # Forecast today's fixing directly from its at-par curve period, rather
    # than accidentally consuming unrelated process-global QL history.
    independent = (projection.discount(value) / projection.discount(projection_end) - 1.0) / tau
    forward = float(independent if fixing_day == asof else coupon.indexFixing())
    if not isfinite(forward):
        raise ExposureCCSPricingError("nonfinite projected fixing")
    # Native cashflowutils reports the bare named-index fixing for a wrapped
    # FX-linked floating coupon, and the effective at-par fixing for an IborCoupon.
    report_fixing=float(index.fixing(_qd(fixing_day), True)) if wrapped else float(forward)
    if not isfinite(report_fixing):
        raise ExposureCCSPricingError("nonfinite native report fixing")
    return float(forward), abs(float(forward - independent)), report_fixing


def _reset_source_fx(reset, convention, asof: date, pricing,
                     fixings: Mapping[tuple[str, date], float]) -> float:
    fixing_day = reset.fixing_date
    pair = (reset.fx_base_currency, reset.fx_quote_currency)
    if pair != (convention.base_currency, convention.quote_currency):
        raise ExposureCCSPricingError("FX reset orientation differs from selected convention")
    if fixing_day < asof:
        try:
            source = fixings[reset.source_fx_index, fixing_day]
        except KeyError as exc:
            raise ExposureCCSPricingError(f"missing historical FX fixing {fixing_day}") from exc
        if source <= 0:
            raise ExposureCCSPricingError("nonpositive historical FX fixing")
        return source
    # FxIndex forecasts an oriented quote at settlement from the selected
    # discount curves. No assumption about which currency is model domestic.
    base, quote = pair
    base_df, quote_df = pricing.discount_curves[base], pricing.discount_curves[quote]
    spot = pricing.local_to(base, quote)
    spot_date = _qd(convention.spot_value_date(asof))
    value_date = _qd(convention.value_date(fixing_day))
    if value_date < spot_date or spot <= 0:
        raise ExposureCCSPricingError("invalid FX forward value date or spot")
    value = (spot * base_df.discount(value_date) * quote_df.discount(spot_date)
             / base_df.discount(spot_date) / quote_df.discount(value_date))
    if not isfinite(value) or value <= 0:
        raise ExposureCCSPricingError("nonpositive projected FX fixing")
    return value


def price_original_exposure_ccs(
    ore_xml: Path, *, market: ExposureMarketAssembly | None = None,
    book: CCSContractBook | None = None,
    include_asof_principal: bool = False,
) -> ExposureCCSDiagnostic:
    """Value original CCS cashflows; return diagnostic, never analytic acceptance."""
    entrypoint = Path(ore_xml).resolve()
    market = market or assemble_exposure_market(entrypoint)
    if (not isinstance(market, (ExposureMarketAssembly, OrdinaryCCSPricingMarket))
            or market.entrypoint != entrypoint):
        raise ExposureCCSPricingError("resolved CCS pricing market identity differs")
    market.assert_sources_unchanged()
    validate_standard_index_conventions(market, lane="CCS pricing lane")
    base = market.report_request.base_currency
    if ("Swap" not in market.product_types or not base
            or (book is None and set(market.product_types) != {"Swap"})):
        raise ExposureCCSPricingError("CCS pricing requires selected swaps and NPV currency")
    pricing = market.roles["pricing"]
    # An externally supplied resolved assembly must not silently replace a
    # chosen projection curve or source role, even by another valid curve.
    raw_roles = resolve_market_roles(ET.fromstring(entrypoint.read_bytes()),
                                     market.source_files["marketConfigFile"])
    if pricing.selector != raw_roles["pricing"]:
        raise ExposureCCSPricingError("CCS selected pricing role differs from configured raw source")
    if pricing.missing and (book is None or set(market.product_types) == {"Swap"}):
        raise ExposureCCSPricingError(f"unexpected selected market dependencies {pricing.missing}")
    portfolio = market.source_files["portfolioFile"].read_bytes()
    conventions = market.source_files["conventionsFile"].read_bytes()
    selected = tuple(contract.trade_id for contract in book.contracts) if book is not None else None
    compiled = compile_exposure_ccs(portfolio, conventions, trade_ids=selected)
    if book is not None and book != compiled:
        raise ExposureCCSPricingError("provided CCS contracts differ from raw source compilation")
    book = compiled
    if (book.source_sha256 != market.source_sha256["portfolioFile"]
            or book.fx_convention_sha256 != market.source_sha256["conventionsFile"]):
        raise ExposureCCSPricingError("CCS contracts differ from source portfolio identity")
    projections = dict(pricing.index_curves)
    fixings, fixing_digest, _fixings_path = _source_fixings(market, book)
    fx_indices = {flow.reset_notional.source_fx_index
                  for contract in book.contracts
                  for flow in (*contract.coupons, *contract.principal_events)
                  if flow.reset_notional}
    fx_conventions = resolve_ore_fx_fixing_conventions(conventions, fx_indices) if fx_indices else {}
    required_curves = {currency for contract in book.contracts for currency in contract.currencies}
    required_indices = {coupon.index for contract in book.contracts for coupon in contract.coupons if coupon.index}
    if not required_curves <= set(pricing.discount_curves) or not required_indices <= set(projections):
        raise ExposureCCSPricingError("CCS source-selected discount or projection curves are missing")
    for currency in required_curves:
        pricing.local_to(currency, base)
    selected_references = {pricing.selector.objects["DiscountingCurves"].values[c] for c in required_curves}
    selected_references |= {pricing.selector.objects["IndexForwardingCurves"].values[i] for i in required_indices}
    rows: list[CCSValuedFlow] = []
    residuals: list[float] = []
    previous_date = ql.Settings.instance().evaluationDate
    previous_coupon_mode = ql.IborCoupon.usingAtParCoupons()
    ql.Settings.instance().evaluationDate = _qd(market.asof)
    ql.IborCoupon.createAtParCoupons()
    try:
        for contract in book.contracts:
            for coupon in contract.coupons:
                if coupon.payment_date <= market.asof:
                    continue
                source_fx = None
                report_fixing = None
                notional = coupon.fixed_notional
                if coupon.reset_notional is not None:
                    source_fx = _reset_source_fx(coupon.reset_notional,
                        fx_conventions[coupon.reset_notional.source_fx_index], market.asof,
                        pricing, fixings)
                    notional = coupon.reset_notional.amount(source_fx)
                assert notional is not None
                if coupon.index is None:
                    assert coupon.fixed_rate is not None
                    rate = coupon.fixed_rate
                else:
                    assert coupon.fixing_date is not None
                    forward, residual, report_fixing = _rate(coupon.index, coupon.fixing_date,
                                              coupon.accrual_start, coupon.accrual_end,
                                              market.asof, projections[coupon.index], fixings,
                                              wrapped=coupon.reset_notional is not None)
                    residuals.append(residual)
                    rate = forward + coupon.spread
                signed = signed_coupon_amount(notional, coupon.accrual, rate, coupon.payer)
                df = pricing.discount_curves[coupon.currency].discount(_qd(coupon.payment_date))
                fx = pricing.local_to(coupon.currency, base)
                pv = discounted_cashflow_value(signed, df, fx)
                rows.append(CCSValuedFlow(contract.trade_id,
                    f"{contract.trade_id}:{coupon.leg_no}:{coupon.number}:coupon", "coupon",
                    coupon.payment_date, coupon.currency, signed, df, fx, pv,
                    coupon.fixing_date, rate, source_fx, report_fixing))
            for principal in contract.principal_events:
                if (principal.payment_date < market.asof
                        or principal.payment_date == market.asof and not include_asof_principal):
                    continue
                source_fx = None
                if principal.reset_notional is not None:
                    source_fx = _reset_source_fx(principal.reset_notional,
                        fx_conventions[principal.reset_notional.source_fx_index],
                        market.asof, pricing, fixings)
                signed = principal.signed_amount(source_fx)
                df = pricing.discount_curves[principal.currency].discount(_qd(principal.payment_date))
                fx = pricing.local_to(principal.currency, base)
                rows.append(CCSValuedFlow(contract.trade_id, principal.event_id, "principal",
                    principal.payment_date, principal.currency, signed, df, fx,
                    discounted_cashflow_value(signed, df, fx),
                    source_fx_quote=source_fx))
    finally:
        ql.Settings.instance().evaluationDate = previous_date
        if previous_coupon_mode:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
    totals = {contract.trade_id: sum(row.present_value_base for row in rows
                                     if row.trade_id == contract.trade_id)
              for contract in book.contracts}
    if not all(isfinite(value) for value in totals.values()):
        raise ExposureCCSPricingError("nonfinite CCS result")
    hashes = dict(market.source_sha256)
    hashes.update({"portfolioFile": book.source_sha256, "fixingDataFile": fixing_digest})
    for reference in selected_references:
        digest = market.curve_quote_key_sha256.get(reference.rsplit("/", 1)[-1])
        if digest:
            hashes[f"curve_quote_keys:{reference}"] = digest
    market.assert_sources_unchanged()
    return ExposureCCSDiagnostic(tuple(rows), totals, hashes,
                                 max(residuals, default=0.0), base)
