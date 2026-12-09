"""Established repo remaining-payment marks on one exact native LGM market.

The cash leg is financing, not a new security exchange. The optional ORE-style
security contribution is the opposite cash direction times the full remaining
bond PV until the financing's adjusted repayment date. The *whole* repo then
terminates. Bond cashflows beyond repayment are curve queries, not extra repo
payment or observation events. This is not a GMRA collateral or CSA model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

from ingot.cashflows.ore_swap import PreparedSwapLegGeometry
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import resolve_index
from ingot.domain.cashflows import CashflowSpec
from ingot.domain.validation import _date, _finite, _text
from ingot.errors import UnsupportedAnalyticsError
from ingot.products.bond_cashflows import compile_bond_cashflows
from ingot.products.bond_repo_terms import BondRepoContract
from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.lgm_swap_paths import (
    IndexBackfill, IndexPeriod, LgmCouponPathBindings, LgmSwapPathMarks,
)
from ingot.scenario_pricing.native_financing_payments import (
    LocalPayment, iter_native_coupon_local_amounts, price_local_payment_ledger,
)


@dataclass(frozen=True, slots=True)
class LgmBondRepoPathPlan:
    """Resolved repo cash leg and optional signed, still-live security ledger.

    All rows are generated from the immutable contract. Financing coupons use
    the outer trade ID; nested bond payments are not independently attributed
    holdings. The original positive cash notional (including any negotiated
    haircut) generates final principal, independent of security face/PV.
    """

    contract: BondRepoContract
    asof: date
    cash_projection_curve_id: str | None = None
    security_spread: float = 0.0
    use_at_par_coupons_trades: bool = False
    cashflows: tuple[CashflowSpec, ...] = field(init=False)
    cash_principal: LocalPayment = field(init=False)
    security_payments: tuple[LocalPayment, ...] = field(init=False)
    fixing_days_by_leg: Mapping[tuple[str, int], int] = field(init=False)

    def __post_init__(self) -> None:
        contract = self.contract
        if type(contract) is not BondRepoContract:
            raise TypeError("native LGM repo path requires a BondRepoContract")
        _date(self.asof, "repo path asof")
        _finite(self.security_spread, "repo security spread")
        bond, terms = contract.bond, contract.cash_leg
        if contract.trade_id == bond.trade_id:
            raise ValueError("repo outer trade ID must differ from nested bond trade ID")
        if self.security_spread != 0.0 or bond.credit_curve_id is not None:
            raise UnsupportedAnalyticsError("repo paths exclude issuer hazard and security spread")
        if bond.ex_coupon_terms is not None:
            raise UnsupportedAnalyticsError("repo paths exclude ex-coupon entitlement")
        if bond.floating_indices:
            raise UnsupportedAnalyticsError("repo paths currently require fixed-rate or zero-coupon security")
        if type(self.use_at_par_coupons_trades) is not bool or self.use_at_par_coupons_trades:
            raise UnsupportedAnalyticsError("native repo paths require indexed, not at-par, coupon mode")
        if (terms.index_name is None) != (self.cash_projection_curve_id is None):
            raise ValueError("floating repo requires its explicit financing projection curve")
        if self.cash_projection_curve_id is not None:
            object.__setattr__(self, "cash_projection_curve_id", _text(
                self.cash_projection_curve_id, "repo cash projection curve ID"))
            index_spec = resolve_index(terms.index_name)
            if index_spec.overnight:
                raise UnsupportedAnalyticsError("repo paths exclude overnight financing coupons")
            if day_counter(terms.coupon_day_count).name() not in {
                "Actual/360", "Actual/365 (Fixed)", "Actual/Actual (ISDA)",
            }:
                raise UnsupportedAnalyticsError("unsupported indexed financing coupon day count")
        geometry = PreparedSwapLegGeometry(terms)
        coupons = geometry.coupons
        if not coupons or any(a.payment_date >= b.payment_date for a, b in zip(coupons, coupons[1:])):
            raise ValueError("repo requires strictly increasing adjusted financing payments")
        repayment = coupons[-1].payment_date
        compiled = compile_bond_cashflows(bond)
        if not bond.issue_date <= self.asof or not coupons[0].accrual_start <= self.asof < repayment:
            raise UnsupportedAnalyticsError("repo paths require established, unexpired financing")
        if repayment >= compiled.maturity:
            raise UnsupportedAnalyticsError("adjusted repo repayment must precede underlying final payment")

        flows, fixing_days = [], {}
        for coupon in coupons:
            if coupon.payment_date <= self.asof:
                continue
            index = coupon.index_dates
            if terms.index_name is not None:
                if index is None:
                    raise ValueError("indexed repo coupon requires compiled term-index geometry")
                fixing_days[(contract.trade_id, 1)] = (
                    index.convention.fixing_days if terms.fixing_days is None else terms.fixing_days)
            flows.append(CashflowSpec(
                trade_id=contract.trade_id, leg_no=1, cashflow_no=coupon.number,
                pay_date=coupon.payment_date, accrual_start=coupon.accrual_start,
                accrual_end=coupon.accrual_end, accrual=coupon.coupon_accrual,
                notional=terms.notional, payer=terms.payer, currency=bond.currency,
                fixed_rate=terms.fixed_rate, index=terms.index_name, spread=terms.spread,
                fixing_date=index.fixing_date if index is not None else None,
                index_maturity_date=index.maturity_date if index is not None else None,
                index_value_date=index.value_date if index is not None else None,
                index_accrual=index.index_accrual if index is not None else None,
                index_day_count=index.convention.day_count if index is not None else None,
                coupon_day_count=terms.coupon_day_count,
            ))
        cash_sign = -1.0 if terms.payer else 1.0
        principal = LocalPayment(
            payment_date=repayment, currency=bond.currency,
            signed_amount=cash_sign * terms.notional, curve_id=bond.income_curve_id,
            kind="repo_principal",
        )
        security = []
        if contract.include_security_leg:
            security_scale = -cash_sign * bond.holdings
            for row in compiled.coupons:
                coupon, effective_terms = row.coupon, row.terms
                if coupon.payment_date > self.asof:
                    security.append(LocalPayment(
                        payment_date=coupon.payment_date, currency=bond.currency,
                        signed_amount=(security_scale * effective_terms.notional
                                       * coupon.coupon_accrual * effective_terms.fixed_rate),
                        curve_id=bond.reference_curve_id, kind="security_coupon",
                    ))
            for row in compiled.principal.repayments:
                if row.payment_date > self.asof:
                    security.append(LocalPayment(
                        payment_date=row.payment_date, currency=bond.currency,
                        signed_amount=security_scale * row.cash_amount,
                        curve_id=bond.reference_curve_id, kind="security_principal",
                    ))
        object.__setattr__(self, "cashflows", tuple(flows))
        object.__setattr__(self, "cash_principal", principal)
        object.__setattr__(self, "security_payments", tuple(sorted(security,
            key=lambda row: row.payment_date)))
        object.__setattr__(self, "fixing_days_by_leg", MappingProxyType(fixing_days))

    @property
    def trade_id(self) -> str:
        return self.contract.trade_id

    @property
    def currency(self) -> str:
        return self.contract.currency

    @property
    def reference_curve_id(self) -> str:
        return self.contract.bond.reference_curve_id

    @property
    def income_curve_id(self) -> str:
        return self.contract.bond.income_curve_id

    @property
    def repayment_date(self) -> date:
        return self.cash_principal.payment_date

    @property
    def payment_dates(self) -> tuple[date, ...]:
        """Actual payments while the repo is alive; repayment is the final event."""
        return tuple(sorted({self.repayment_date, *(flow.pay_date for flow in self.cashflows),
            *(row.payment_date for row in self.security_payments
              if row.payment_date < self.repayment_date)}))

    @property
    def query_dates(self) -> tuple[date, ...]:
        """Full future reference-bond horizon, and future cash index period dates."""
        dates = {row.payment_date for row in self.security_payments}
        dates.update(day for flow in self.cashflows if flow.fixing_date is not None
                     and flow.fixing_date > self.asof
                     for day in (flow.index_value_date, flow.index_maturity_date))
        return tuple(sorted(dates))

    @property
    def yield_curve_roles(self) -> Mapping[str, str]:
        roles = {self.income_curve_id: self.currency}
        if self.contract.include_security_leg:
            roles[self.reference_curve_id] = self.currency
        if self.cash_projection_curve_id is not None:
            roles[self.cash_projection_curve_id] = self.currency
        return MappingProxyType(roles)

    @property
    def mark_basis(self) -> str:
        return "ore_include_security_leg" if self.contract.include_security_leg else "cash_only"


def compile_lgm_bond_repo_path_plan(
    contract: BondRepoContract, *, asof: date,
    cash_projection_curve_id: str | None = None, security_spread: float = 0.0,
    use_at_par_coupons_trades: bool = False,
) -> LgmBondRepoPathPlan:
    """Compile an explicit established financing contract, not a new repo position."""
    return LgmBondRepoPathPlan(
        contract=contract, asof=asof, cash_projection_curve_id=cash_projection_curve_id,
        security_spread=security_spread,
        use_at_par_coupons_trades=use_at_par_coupons_trades,
    )


@dataclass(frozen=True, slots=True)
class LgmBondRepoPathMarks(LgmSwapPathMarks):
    """Raw total reporting marks with signed local component diagnostics."""

    cash_local_marks: Mapping[str, np.ndarray]
    security_local_marks: Mapping[str, np.ndarray]
    mark_basis: Mapping[str, str]
    repayment_dates: Mapping[str, date]

    def __post_init__(self) -> None:
        LgmSwapPathMarks.__post_init__(self)
        keys = set(self.marks)
        basis = dict(self.mark_basis)
        if (set(basis) != keys
                or any(value not in {"cash_only", "ore_include_security_leg"} for value in basis.values())):
            raise ValueError("repo mark basis must identify every outer trade")
        object.__setattr__(self, "mark_basis", MappingProxyType(basis))
        repayments = dict(self.repayment_dates)
        if set(repayments) != keys or any(day not in self.dates[1:] for day in repayments.values()):
            raise ValueError("repo repayment dates must identify every outer trade on the live grid")
        object.__setattr__(self, "repayment_dates", MappingProxyType(repayments))
        for trade, repayment in repayments.items():
            if np.any(self.marks[trade][self.dates.index(repayment):]):
                raise ValueError("repo total mark must terminate at repayment")
        for attr in ("cash_local_marks", "security_local_marks"):
            values = getattr(self, attr)
            if set(values) != keys:
                raise ValueError("repo component marks must cover the same outer trades")
            validated = {}
            for trade, matrix in values.items():
                result = np.array(matrix, dtype=float, copy=True)
                if result.shape != self.marks[trade].shape or not np.isfinite(result).all():
                    raise ValueError("repo component marks must be finite [date,path] arrays")
                if attr == "security_local_marks" and basis[trade] == "cash_only" and np.any(result):
                    raise ValueError("cash-only financing includes no security mark")
                if np.any(result[self.dates.index(repayments[trade]):]):
                    raise ValueError("repo component mark must terminate at repayment")
                result.setflags(write=False)
                validated[trade] = result
            object.__setattr__(self, attr, MappingProxyType(validated))


def _require_market(plans, market):
    if not isinstance(market, LgmScenarioMarket):
        raise TypeError("repo paths require a selected LGM scenario market")
    if (market.conditional_curve_grid is not None or market.conditional_discount_curves
            or market.conditional_projection_curves):
        raise UnsupportedAnalyticsError("repo paths require native exact-event curves, not ORE moving grids")
    dates = set(market.paths.grid.calendar_dates)
    for plan in plans:
        if plan.asof != market.paths.identity.clock_reference_date:
            raise ValueError("repo plan asof differs from scenario market")
        if plan.currency not in market.discount_curves:
            raise ValueError("repo currency is missing from scenario market")
        if not set(plan.payment_dates) <= dates:
            raise ValueError("repo scenario grid must contain actual live payment dates")
        for curve_id in plan.yield_curve_roles:
            market.yield_curve(plan.currency, curve_id=curve_id)
        for flow in plan.cashflows:
            if flow.index is not None:
                projection = market.projection_curves.get(flow.index)
                if (projection is None or projection.currency != plan.currency
                        or projection.reference != plan.cash_projection_curve_id):
                    raise ValueError("repo financing projection role differs from scenario market")
                if flow.fixing_date > plan.asof and flow.fixing_date not in dates:
                    raise ValueError("repo scenario grid must contain exact future fixing dates")


def _require_bindings(plans, market, bindings):
    flows = tuple(flow for plan in plans for flow in plan.cashflows)
    if isinstance(bindings,LgmCouponPathBindings):
        bindings.require_term_only()
    if (not isinstance(bindings, LgmCouponPathBindings) or bindings.market is not market
            or bindings.cashflows != flows
            or bindings.asof_fixing_treatment is not AsOfFixingTreatment.RESOLVED_AT_T0):
        raise ValueError("repo coupon binding must cover exactly these financing coupons and market")
    leg_days = {key: value for plan in plans for key, value in plan.fixing_days_by_leg.items()}
    if dict(bindings.fixing_days_by_leg) != leg_days:
        raise ValueError("repo financing coupon fixing-day settings differ from plan")
    expected = {
        (flow.trade_id, flow.leg_no, flow.cashflow_no): (
            flow.fixing_date, IndexPeriod(flow.index_value_date, flow.index_maturity_date, flow.index_accrual))
        for flow in flows if flow.index is not None and flow.fixing_date > plans[0].asof
    }
    periods = {key: period for key, (_, period) in expected.items()}
    backfills = {key: IndexBackfill(fixing, fixing, period) for key, (fixing, period) in expected.items()}
    if dict(bindings.index_periods) != periods or dict(bindings.index_backfills) != backfills:
        raise ValueError("repo coupon binding must retain exact-event indexed reset geometry")


def price_lgm_bond_repo_path_marks(
    plans: Sequence[LgmBondRepoPathPlan], market: LgmScenarioMarket, *,
    coupon_bindings: LgmCouponPathBindings,
) -> LgmBondRepoPathMarks:
    """Revalue signed cash and optional security components on one shared path set.

    Discount the financing on income and the security on reference; convert
    combined local PV to reporting currency once, without deflation. Zero all
    components at and after adjusted repayment, even if the security lives on.
    """
    rows = tuple(plans)
    if (not rows or any(not isinstance(plan, LgmBondRepoPathPlan) for plan in rows)
            or len({plan.trade_id for plan in rows}) != len(rows)):
        raise ValueError("repo marks require a nonempty set of unique compiled repos")
    _require_market(rows, market)
    _require_bindings(rows, market, coupon_bindings)
    dates = market.paths.grid.calendar_dates
    shape = len(dates), len(market.paths.path_ids)
    by_id = {plan.trade_id: plan for plan in rows}
    cash = {key: np.zeros(shape) for key in by_id}
    security = {key: np.zeros(shape) for key in by_id}
    totals = {key: np.zeros(shape) for key in by_id}
    with market.reuse_bonds_by_row():
        for flow, row, amount in iter_native_coupon_local_amounts(coupon_bindings):
            plan = by_id[flow.trade_id]
            cash[plan.trade_id][row] += market.local_cashflow_mark(
                plan.currency, amount, dates[row], flow.pay_date, curve_id=plan.income_curve_id)
        for row, valuation_date in enumerate(dates):
            for plan in rows:
                if valuation_date >= plan.repayment_date:
                    continue
                key = plan.trade_id
                cash[key][row] += price_local_payment_ledger(
                    (plan.cash_principal,), market, currency=plan.currency, valuation_date=valuation_date)
                if plan.security_payments:
                    security[key][row] = price_local_payment_ledger(
                        plan.security_payments, market, currency=plan.currency, valuation_date=valuation_date)
                totals[key][row] = market.local_to_reporting(
                    plan.currency, cash[key][row] + security[key][row], valuation_date)
    return LgmBondRepoPathMarks(
        dates=dates, identity=market.paths.identity, marks=totals,
        model_spec_fingerprint=market.paths.model_spec_fingerprint,
        cash_local_marks=cash, security_local_marks=security,
        mark_basis={plan.trade_id: plan.mark_basis for plan in rows},
        repayment_dates={plan.trade_id: plan.repayment_date for plan in rows},
    )


__all__ = ["LgmBondRepoPathPlan", "LgmBondRepoPathMarks",
           "compile_lgm_bond_repo_path_plan", "price_lgm_bond_repo_path_marks"]
