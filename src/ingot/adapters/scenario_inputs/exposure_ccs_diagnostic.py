"""Deterministic pricing diagnostic for the three unchanged Exposure CCS trades.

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

import QuantLib as ql

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_exercise_conventions import validate_standard_index_conventions
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.product_inputs.ore_ccs import compile_exposure_ccs
from ingot.products.ccs import CCSContractBook
from ingot.adapters.scenario_inputs.exposure_ccs_path_source import _source_fixings
from ingot.adapters.scenario_inputs.ore_ccs_lgm_schedule import resolve_ore_fx_fixing_conventions
from ingot.conventions.indices import make_index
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
    fx_local_to_eur: float
    present_value_eur: float
    fixing_date: date | None = None
    rate: float | None = None
    source_fx_quote: float | None = None


@dataclass(frozen=True)
class ExposureCCSDiagnostic:
    flows: tuple[CCSValuedFlow, ...]
    npv_eur: Mapping[str, float]
    source_sha256: Mapping[str, str]
    max_forward_rate_residual: float
    unfulfilled_analytics: tuple[str, ...] = (
        "curves", "simulation", "xva", "reset FX/rate covariance and stochastic convexity")
    scope: str = "deterministic_pricing_diagnostic_original_ccs_no_full_analytic_acceptance"

    def __post_init__(self) -> None:
        object.__setattr__(self, "npv_eur", MappingProxyType(dict(self.npv_eur)))
        object.__setattr__(self, "source_sha256", MappingProxyType(dict(self.source_sha256)))


def _qd(day: date) -> ql.Date:
    return ql.Date.from_date(day)


def _pd(day: ql.Date) -> date:
    return date(day.year(), day.month(), day.dayOfMonth())


def _rate(index_name: str, fixing_day: date, accrual_start: date,
          accrual_end: date, asof: date,
          projection: ql.YieldTermStructure,
          fixings: Mapping[tuple[str, date], float]) -> tuple[float, float]:
    if fixing_day < asof:
        try:
            return fixings[index_name, fixing_day], 0.0
        except KeyError as exc:
            raise ExposureCCSPricingError(f"missing historical fixing {index_name} {fixing_day}") from exc
    handle = ql.YieldTermStructureHandle(projection)
    index = make_index(index_name, forwarding_curve=handle)
    calendar = index.fixingCalendar()
    value = index.valueDate(_qd(fixing_day))
    next_fixing = calendar.advance(_qd(accrual_end), -index.fixingDays(), ql.Days)
    projection_end = max(calendar.advance(next_fixing, index.fixingDays(), ql.Days),
                         value + 1)
    tau = index.dayCounter().yearFraction(value, projection_end)
    if tau <= 0:
        raise ExposureCCSPricingError("nonpositive named-index accrual")
    coupon = ql.IborCoupon(_qd(accrual_end), 1.0, _qd(accrual_start),
                           _qd(accrual_end), index.fixingDays(), index, 1.0, 0.0,
                           dayCounter=ql.Actual360())
    ql.setCouponPricer(ql.Leg([coupon]), ql.BlackIborCouponPricer())
    if _pd(coupon.fixingDate()) != fixing_day:
        raise ExposureCCSPricingError("source coupon fixing date differs from at-par construction")
    forward = float(coupon.indexFixing())
    if not isfinite(forward):
        raise ExposureCCSPricingError("nonfinite projected fixing")
    # Check QuantLib's named-index forecast against direct source DF algebra.
    independent = (projection.discount(value) / projection.discount(projection_end) - 1.0) / tau
    return float(forward), abs(float(forward - independent))


def _reset_source_fx(reset, convention, asof: date, spot_usd_per_eur: float,
                     eur_discount: ql.YieldTermStructure,
                     usd_discount: ql.YieldTermStructure,
                     fixings: Mapping[tuple[str, date], float]) -> float:
    fixing_day = reset.fixing_date
    if fixing_day < asof:
        try:
            source = fixings[reset.source_fx_index, fixing_day]
        except KeyError as exc:
            raise ExposureCCSPricingError(f"missing historical FX fixing {fixing_day}") from exc
        if source <= 0:
            raise ExposureCCSPricingError("nonpositive historical FX fixing")
        return source
    # ORE buildFxIndex resolves USD foreign -> EUR domestic, using its USD/EUR
    # index and cross-currency discount curves. Spot is for the settlement date.
    calendar = convention.fixing_calendar
    spot_value = calendar.advance(calendar.adjust(_qd(asof)), convention.settlement_days, ql.Days)
    fixing_value = calendar.advance(_qd(fixing_day), convention.settlement_days, ql.Days)
    if fixing_value < spot_value or spot_usd_per_eur <= 0:
        raise ExposureCCSPricingError("invalid FX forward value date or spot")
    eur_per_usd = (1.0 / spot_usd_per_eur
                   * usd_discount.discount(fixing_value) * eur_discount.discount(spot_value)
                   / usd_discount.discount(spot_value) / eur_discount.discount(fixing_value))
    if not isfinite(eur_per_usd) or eur_per_usd <= 0:
        raise ExposureCCSPricingError("nonpositive projected FX fixing")
    return 1.0 / eur_per_usd if reset.fx_base_currency == "EUR" else eur_per_usd


def price_original_exposure_ccs(
    ore_xml: Path, *, market: ExposureMarketAssembly | None = None,
    book: CCSContractBook | None = None,
) -> ExposureCCSDiagnostic:
    """Value original CCS cashflows; return diagnostic, never analytic acceptance."""
    entrypoint = Path(ore_xml).resolve()
    market = market or assemble_exposure_market(entrypoint)
    if not isinstance(market, ExposureMarketAssembly) or market.entrypoint != entrypoint:
        raise ExposureCCSPricingError("resolved Exposure CCS market identity differs")
    market.assert_sources_unchanged()
    validate_standard_index_conventions(market, lane="CCS pricing lane")
    if set(market.product_types) != {"Swap"} or market.report_request.base_currency != "EUR":
        raise ExposureCCSPricingError("bounded CCS pricing requires swaps and EUR valuation units")
    pricing = market.roles["pricing"]
    if pricing.missing:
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
    if any(set(contract.currencies) != {"EUR", "USD"} for contract in book.contracts):
        raise ExposureCCSPricingError("bounded CCS pricing supports EUR/USD contracts only")
    usd_selector = pricing.selector.objects["IndexForwardingCurves"].values.get("USD-LIBOR-6M")
    usd6 = market.usd6m_projection_closure
    if (usd_selector != "Yield/USD/USD6M" or usd6 is None
            or usd6.asof != market.asof
            or pricing.index_curves.get("USD-LIBOR-6M") is not usd6.usd6m):
        raise ExposureCCSPricingError("USD6M source does not match selected projection role")
    projections = dict(pricing.index_curves)
    fixings, fixing_digest, fixings_path = _source_fixings(market, book)
    fx_indices = {c.reset_notional.source_fx_index for t in book.contracts
                  for c in t.coupons if c.reset_notional}
    fx_conventions = resolve_ore_fx_fixing_conventions(conventions, fx_indices) if fx_indices else {}
    eur_discount = pricing.discount_curves["EUR"]
    usd_discount = pricing.discount_curves["USD"]
    spot = pricing.fx_spots["EURUSD"]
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
                notional = coupon.fixed_notional
                if coupon.reset_notional is not None:
                    source_fx = _reset_source_fx(coupon.reset_notional,
                        fx_conventions[coupon.reset_notional.source_fx_index], market.asof,
                        spot, eur_discount, usd_discount, fixings)
                    notional = coupon.reset_notional.amount(source_fx)
                assert notional is not None
                if coupon.index is None:
                    assert coupon.fixed_rate is not None
                    rate = coupon.fixed_rate
                else:
                    assert coupon.fixing_date is not None
                    forward, residual = _rate(coupon.index, coupon.fixing_date,
                                              coupon.accrual_start, coupon.accrual_end,
                                              market.asof, projections[coupon.index], fixings)
                    residuals.append(residual)
                    rate = forward + coupon.spread
                signed = signed_coupon_amount(notional, coupon.accrual, rate, coupon.payer)
                df = (eur_discount if coupon.currency == "EUR" else usd_discount).discount(
                    _qd(coupon.payment_date))
                fx = pricing.local_to_eur(coupon.currency)
                pv = discounted_cashflow_value(signed, df, fx)
                rows.append(CCSValuedFlow(contract.trade_id,
                    f"{contract.trade_id}:{coupon.leg_no}:{coupon.number}:coupon", "coupon",
                    coupon.payment_date, coupon.currency, signed, df, fx, pv,
                    coupon.fixing_date, rate, source_fx))
            for principal in contract.principal_events:
                if principal.payment_date <= market.asof:
                    continue
                source_fx = None
                if principal.reset_notional is not None:
                    source_fx = _reset_source_fx(principal.reset_notional,
                        fx_conventions[principal.reset_notional.source_fx_index],
                        market.asof, spot, eur_discount, usd_discount, fixings)
                signed = principal.signed_amount(source_fx)
                df = (eur_discount if principal.currency == "EUR" else usd_discount).discount(
                    _qd(principal.payment_date))
                fx = pricing.local_to_eur(principal.currency)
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
    totals = {contract.trade_id: sum(row.present_value_eur for row in rows
                                     if row.trade_id == contract.trade_id)
              for contract in book.contracts}
    if not all(isfinite(value) for value in totals.values()):
        raise ExposureCCSPricingError("nonfinite CCS result")
    hashes = dict(market.source_sha256)
    hashes.update({"portfolioFile": book.source_sha256, "fixingDataFile": fixing_digest,
                   "USD6M_quote_keys": market.curve_quote_key_sha256["USD6M"]})
    return ExposureCCSDiagnostic(tuple(rows), totals, hashes,
                                 max(residuals, default=0.0))
