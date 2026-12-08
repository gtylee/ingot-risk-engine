"""Source-selected pricing ledger for simple FRA and overnight portfolios."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_exercise_conventions import validate_standard_index_conventions
from ingot.adapters.product_inputs.ore_fra_overnight import resolve_fra, resolve_overnight_swap
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.product_inputs.exposure_trade_partition import (
    ExposureTradeKind, partition_exposure_portfolio, source_portfolio_root, require_exposure_engine,
)
from ingot.conventions.indices import make_index
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.ore_exposure_simulation_market import ExposureSimulationMarket
from ingot.products.fra import fra_settlement_amount
from ingot.cashflows.amounts import discounted_cashflow_value, signed_coupon_amount
from ingot.cashflows.overnight import log_discount_growth, simple_rate_from_log_growth


class ExposureFraPricingError(ValueError):
    """The selected FRA/overnight portfolio cannot be priced from its market."""


@dataclass(frozen=True)
class ExposureFraCashflow:
    trade_id: str
    leg_number: int
    payment_date: date
    accrual_start: date
    accrual_end: date
    currency: str
    amount_local: float
    discount_factor: float
    fx_local_to_base: float
    present_value_base: float
    accrual_fraction: float
    product_type: str
    index_name: str | None = None
    fixing_date: date | None = None
    projected_rate: float | None = None


@dataclass(frozen=True)
class ExposureFraPricingDiagnostic:
    market: ExposureMarketAssembly
    cashflows: tuple[ExposureFraCashflow, ...]
    npv_base: Mapping[str, float]
    max_independent_rate_residual: float
    unfulfilled_analytics: tuple[str, ...]
    scope: str = "deterministic_pricing_only_source_selected_fra_overnight"
    simulation_market: ExposureSimulationMarket | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "npv_base", MappingProxyType(dict(self.npv_base)))
        if self.simulation_market is not None:
            if (self.simulation_market.asof != self.market.asof
                    or not self.simulation_market.source_sha256
                    or ({f"discount:{row.currency}" for row in self.cashflows} |
                        {f"index:{row.index_name}" for row in self.cashflows if row.index_name})
                    != set(self.simulation_market.source_curve_fingerprints)):
                raise ValueError("sampled FRA valuation market is incomplete or mismatched")

    @property
    def curve_kind(self) -> str:
        return "source_resampled_simulation_t0" if self.simulation_market else "ordinary_pricing"

    @property
    def asof(self) -> date:
        """Resolved ORE valuation clock used by the supplied-path adapter."""
        return self.market.asof

    @property
    def valuation_role(self):
        return self.simulation_market.selected_role if self.simulation_market else self.market.roles["pricing"]

    @property
    def valuation_digest(self) -> str:
        """Bind raw source bytes, valuation basis, sampled curve values and priced rows."""
        basis = self.simulation_market
        sampled_inputs = None
        if basis is not None:
            role = basis.selected_role
            curves = []
            for label, mapping in (("discount", role.discount_curves),
                                   ("index", role.index_curves)):
                for name, curve in sorted(mapping.items()):
                    node_dates = tuple(curve.dates())
                    dates = tuple((day.year(), day.month(), day.dayOfMonth())
                                  for day in node_dates)
                    discounts = tuple(float(curve.discount(day)) for day in node_dates)
                    reference = curve.referenceDate()
                    no_jump = ql.DiscountCurve(list(node_dates), list(discounts),
                                               curve.dayCounter(), ql.NullCalendar(),
                                               ql.LogLinear())
                    no_jump.enableExtrapolation()
                    last = max(row.payment_date for row in self.cashflows)
                    day = _pd(reference)
                    while day <= last:
                        qday = _qd(day)
                        actual, expected = curve.discount(qday), no_jump.discount(qday)
                        if not isfinite(actual) or abs(actual - expected) > 1e-12 * max(1.0, abs(expected)):
                            raise ExposureFraPricingError(
                                f"sampled {label}:{name} departs from no-jump log-linear pricing curve on {day}")
                        day += timedelta(days=1)
                    curves.append((label, name, type(curve).__name__,
                                   (reference.year(), reference.month(), reference.dayOfMonth()),
                                   dates, discounts, curve.dayCounter().name(),
                                   "source-sampled-LogLinearDiscount"))
            sampled_inputs = (tuple(curves), tuple(sorted(role.fx_spots.items())))
        payload = (tuple(sorted(self.market.source_sha256.items())), self.curve_kind,
                   basis.source_sha256 if basis else None,
                   tuple(sorted(basis.source_curve_fingerprints.items())) if basis else None,
                   sampled_inputs,
                   self.cashflows, tuple(sorted(self.npv_base.items())))
        return sha256(repr(payload).encode("utf-8")).hexdigest()


def _qd(value: date) -> ql.Date:
    return ql.Date.from_date(value)


def _pd(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _forecast_rate(index: ql.InterestRateIndex, fixing: ql.Date,
                   projection: ql.YieldTermStructure) -> tuple[float, float]:
    if fixing < ql.Settings.instance().evaluationDate:
        raise ExposureFraPricingError(f"historical fixing {_pd(fixing)} requires supplied history")
    ql_rate = float(index.fixing(fixing, True))
    value = index.valueDate(fixing)
    maturity = index.maturityDate(value)
    tau = index.dayCounter().yearFraction(value, maturity)
    independent = (projection.discount(value) / projection.discount(maturity) - 1.0) / tau
    residual = abs(ql_rate - independent)
    if not isfinite(residual) or residual > 1e-10:
        raise ExposureFraPricingError(f"{index.name()} fixing differs from source DF forward: {residual}")
    return ql_rate, residual


def _fra_row(trade_id, terms, pricing, asof, base):
    projection = pricing.index_curves[terms.index_name]
    discount = pricing.discount_curves[terms.currency]
    index = make_index(terms.index_name, forwarding_curve=projection)
    if terms.start <= asof or terms.fixing <= asof:
        raise ExposureFraPricingError("past or same-day FRA fixing requires an explicit historical settlement adapter")
    rate, residual = _forecast_rate(index, _qd(terms.fixing), projection)
    amount = fra_settlement_amount(terms.notional, terms.strike, rate, terms.accrual,
                                   long=terms.long, settled_in_advance=True)
    df = float(discount.discount(_qd(terms.start)))
    fx = pricing.local_to(terms.currency, base)
    return ExposureFraCashflow(trade_id, 0, terms.start, terms.start, terms.adjusted_end,
        terms.currency, amount, df, fx, discounted_cashflow_value(amount, df, fx),
        terms.accrual, "ForwardRateAgreement", terms.index_name, terms.fixing, rate), residual


def _swap_rows(trade_id, legs, pricing, asof, base, history):
    rows, residuals = [], []
    for leg_number, leg in enumerate(legs):
        discount = pricing.discount_curves[leg.currency]
        fx = pricing.local_to(leg.currency, base)
        for coupon in leg.coupons:
            if coupon.payment <= asof:
                continue
            if coupon.start < asof:
                raise ExposureFraPricingError("started coupon requires source fixing/accrued history")
            projected = fixing = None
            if leg.index_name is None:
                rate = leg.fixed_rate
            else:
                projection = pricing.index_curves[leg.index_name]
                # Native average pricer uses weighted past observations and
                # endpoint log discount growth. Native compounded pricer
                # multiplies accrued factors by the future discount ratio.
                index = make_index(leg.index_name)
                dc=index.dayCounter()
                realized=0.0 if leg.averaged else 1.0
                first=0
                for i, fixing_date in enumerate(coupon.fixing_dates):
                    key=(leg.index_name,fixing_date)
                    if fixing_date<asof or (fixing_date==asof and key in history):
                        if key not in history:
                            raise ExposureFraPricingError("overnight coupon requires historical fixing")
                        tau=float(dc.yearFraction(_qd(coupon.value_dates[i]),_qd(coupon.value_dates[i+1])))
                        if leg.averaged:
                            realized+=history[key]*tau
                        else:
                            factor=1.0+history[key]*tau
                            if factor<=0:
                                raise ExposureFraPricingError("nonpositive overnight compound factor")
                            realized*=factor
                        first=i+1
                    else:
                        break
                discounts = [float(projection.discount(_qd(day))) for day in coupon.value_dates[first:]]
                rate_tau = float(dc.yearFraction(
                    _qd(coupon.value_dates[0]), _qd(coupon.value_dates[-1])))
                growth = log_discount_growth(discounts) if len(discounts)>1 else 0.
                independent = sum(log_discount_growth((a,b)) for a,b in zip(discounts,discounts[1:]))
                residuals.append(abs(growth-independent))
                if leg.averaged:
                    rate = simple_rate_from_log_growth(realized+growth, rate_tau, spread=leg.spread)
                else:
                    ratio=discounts[0]/discounts[-1] if len(discounts)>1 else 1.0
                    rate=(realized*ratio-1.0)/rate_tau+leg.spread
                projected, fixing = rate, coupon.fixing_dates[0]
            amount = signed_coupon_amount(leg.notional, coupon.accrual, rate, leg.payer)
            df = float(discount.discount(_qd(coupon.payment)))
            rows.append(ExposureFraCashflow(
                trade_id, leg_number, coupon.payment, coupon.start, coupon.end, leg.currency,
                amount, df, fx, discounted_cashflow_value(amount, df, fx),
                coupon.accrual, "Swap", leg.index_name, fixing, projected))
    if not rows:
        raise ExposureFraPricingError("swap has no supported future coupon payments")
    return rows, residuals


def price_exposure_fra_overnight_portfolio(ore_xml: Path, *, simulation_market_t0: bool = False) -> ExposureFraPricingDiagnostic:
    """Price source-selected FRA and simple fixed/averaged or compounded overnight swaps.

    Ordinary pricing is independent of portfolio filename, trade IDs, order,
    currency and notionals. The optional sampled t0 diagnostic retains its
    distinct legacy supplied-path market scope; calibrated stochastic XVA
    consumes these resolved terms on the shared source-selected simulation.
    """
    market = assemble_exposure_market(ore_xml)
    validate_standard_index_conventions(market,lane="FRA/overnight lane")
    selection = partition_exposure_portfolio(market)
    if not selection.kinds <= {ExposureTradeKind.FRA,ExposureTradeKind.OVERNIGHT_SWAP,ExposureTradeKind.FIXED_SWAP}:
        raise ExposureFraPricingError("FRA/overnight pricing accepts only supported product families")
    return price_exposure_fra_overnight_partition(market,selection.trade_ids,
                                                  simulation_market_t0=simulation_market_t0)


def price_exposure_fra_overnight_partition(market, trade_ids: tuple[str, ...], *,
                                           simulation_market_t0: bool = False) -> ExposureFraPricingDiagnostic:
    """Price selected FRA/ON terms against one already-assembled source market."""
    validate_standard_index_conventions(market,lane="FRA/overnight lane")
    require_exposure_engine(market,"Swap","DiscountedCashflows","DiscountingSwapEngine")
    selection=partition_exposure_portfolio(market)
    permitted=set(selection.select(ExposureTradeKind.FRA))|set(selection.select(ExposureTradeKind.OVERNIGHT_SWAP))|set(selection.select(ExposureTradeKind.FIXED_SWAP))
    if not trade_ids or len(trade_ids)!=len(set(trade_ids)) or not set(trade_ids)<=permitted:
        raise ExposureFraPricingError("selected FRA/ON source trade IDs differ from supported contracts")
    complete=set(trade_ids)==set(selection.trade_ids)
    if simulation_market_t0 and not complete:
        raise ExposureFraPricingError("sampled standalone FRA diagnostic requires its complete source portfolio")
    if simulation_market_t0:
        from ingot.adapters.ore_exposure_simulation_market import build_exposure_fra_simulation_market
        sampled_market = build_exposure_fra_simulation_market(market)
        pricing = sampled_market.selected_role
    else:
        sampled_market = None
        pricing = market.roles["pricing"]
    if complete and pricing.missing:
        raise ExposureFraPricingError(f"pricing market dependencies missing: {pricing.missing}")
    base = market.report_request.base_currency
    root = source_portfolio_root(market)
    by_id={node.get("id"):node for node in root.findall("./Trade")}
    trades=tuple(by_id[key] for key in trade_ids)
    history = {key:value for key, value in load_exposure_fixings(market).items()
               if key[0] in pricing.index_curves}
    old_date = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = _qd(market.asof)
    try:
        rows, residuals = [], []
        for trade in trades:
            identifier, kind = trade.get("id"), trade.findtext("TradeType")
            try:
                if kind == "ForwardRateAgreement":
                    row,residual = _fra_row(identifier, resolve_fra(trade), pricing, market.asof, base)
                    rows.append(row); residuals.append(residual)
                elif kind == "Swap":
                    values, errors = _swap_rows(identifier, resolve_overnight_swap(trade), pricing, market.asof, base, history)
                    rows.extend(values); residuals.extend(errors)
                else:
                    raise ExposureFraPricingError(f"unsupported product {kind!r}")
            except (KeyError, RuntimeError, UnsupportedInputError) as exc:
                raise ExposureFraPricingError(f"{identifier}: {exc}") from exc
        npvs = {trade.get("id"): sum(row.present_value_base for row in rows if row.trade_id == trade.get("id"))
                for trade in trades}
        market.assert_sources_unchanged()
        return ExposureFraPricingDiagnostic(market, tuple(rows), npvs,
            max(residuals, default=0.0),
            (f"curves: {len(market.curve_report_blockers)} report dependencies remain, including calibration output",
             "simulation: the ordinary pricing ledger does not generate configured stochastic paths",
             "xva: netting, credit and exposure aggregation require the calibrated path route",
             "reports: ordinary ledger requires separate report serialization"),
            simulation_market=sampled_market)
    finally:
        ql.Settings.instance().evaluationDate = old_date


__all__ = ["ExposureFraCashflow", "ExposureFraPricingDiagnostic", "ExposureFraPricingError",
           "price_exposure_fra_overnight_portfolio"]


def main(argv: list[str] | None = None) -> int:
    """Emit a pricing-only JSON diagnostic; never write requested ORE reports."""
    import argparse
    import json
    from dataclasses import asdict

    parser = argparse.ArgumentParser(description="Price source-selected FRA and overnight portfolio only")
    parser.add_argument("ore_xml", type=Path)
    args = parser.parse_args(argv)
    result = price_exposure_fra_overnight_portfolio(args.ore_xml)
    print(json.dumps({
        "scope": result.scope,
        "entrypoint": str(result.market.entrypoint),
        "source_sha256": dict(result.market.source_sha256),
        "npv_base": dict(result.npv_base),
        "cashflows": [asdict(row) for row in result.cashflows],
        "max_independent_rate_residual": result.max_independent_rate_residual,
        "unfulfilled_analytics": result.unfulfilled_analytics,
    }, default=lambda value: value.isoformat() if isinstance(value, date) else value,
       indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
