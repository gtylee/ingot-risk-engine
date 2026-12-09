"""Exact-event native LGM cash-bond marks using shared coupon and principal geometry.

The cash-bond holding's value is the full remaining payment PV (not settlement
clean or dirty price per 100). Only explicitly selected model discount and
term-index projection curves enter these marks; issuer credit and financing
are intentionally outside this first path-pricing contract.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Mapping, Sequence, TYPE_CHECKING

import numpy as np

from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import resolve_index
from ingot.domain.cashflows import CashflowSpec
from ingot.domain.validation import _currency, _date, _finite, _positive, _text
from ingot.errors import UnsupportedAnalyticsError
from ingot.products.bond_cashflows import compile_bond_cashflows
from ingot.products.bond_terms import BondContract
from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.lgm_swap_paths import (
    IndexBackfill, IndexPeriod, LgmSwapPathMarks, iter_swap_path_contributions,
)

if TYPE_CHECKING:
    from ingot.scenario_pricing.lgm_swap_paths import LgmCouponPathBindings


@dataclass(frozen=True, slots=True)
class BondPrincipalPayment:
    """An instrument-level principal payment, already scaled by redemption price.

    This is not a synthetic coupon: there is no fixing, accrual, interest rate
    or payer flag. The holding multiplier applies once to the total bond PV.
    """

    pay_date: date
    amount: float

    def __post_init__(self) -> None:
        _date(self.pay_date, "principal payment date")
        _positive(self.amount, "principal payment amount")


@dataclass(frozen=True, slots=True)
class LgmBondPathPlan:
    """Compiled live coupons and contract principal for one holding."""

    trade_id: str
    currency: str
    asof: date
    holdings: float
    reference_curve_id: str
    projection_curve_ids: Mapping[str, str]
    cashflows: tuple[CashflowSpec, ...]
    principal_payments: tuple[BondPrincipalPayment, ...]
    fixing_days_by_leg: Mapping[tuple[str, int], int]

    def __post_init__(self) -> None:
        object.__setattr__(self, "trade_id", _text(self.trade_id, "bond trade ID"))
        object.__setattr__(self, "currency", _currency(self.currency, "bond path currency"))
        object.__setattr__(self, "reference_curve_id", _text(
            self.reference_curve_id, "bond reference curve ID"))
        _date(self.asof, "bond path asof")
        _finite(self.holdings, "bond holdings")
        flows, principal = tuple(self.cashflows), tuple(self.principal_payments)
        if (not principal or any(not isinstance(row, BondPrincipalPayment)
                                or row.pay_date <= self.asof for row in principal)
                or any(a.pay_date >= b.pay_date for a, b in zip(principal, principal[1:]))):
            raise ValueError("bond path plan requires strictly ordered live principal payments")
        keys = []
        for flow in flows:
            if (not isinstance(flow, CashflowSpec) or flow.trade_id != self.trade_id
                    or flow.currency != self.currency or flow.payer or flow.pay_date <= self.asof
                    or flow.pay_date > principal[-1].pay_date):
                raise ValueError("bond path plan requires live receiver coupons on the same holding")
            keys.append((flow.leg_no, flow.cashflow_no))
        if len(keys) != len(set(keys)):
            raise ValueError("bond path coupon identities must be unique")
        if not isinstance(self.projection_curve_ids, Mapping):
            raise TypeError("bond path plan requires named projection roles")
        projections = {_text(key, "projection index"): _text(value, "projection curve ID")
                       for key, value in self.projection_curve_ids.items()}
        if any(flow.index not in projections for flow in flows if flow.index is not None):
            raise ValueError("bond path plan lacks a selected projection role")
        leg_days = dict(self.fixing_days_by_leg)
        if (set(leg_days) != {(flow.trade_id, flow.leg_no) for flow in flows if flow.index is not None}
                or any(type(value) is not int or value < 0 for value in leg_days.values())):
            raise ValueError("bond path fixing-day settings must match live floating legs")
        object.__setattr__(self, "cashflows", flows)
        object.__setattr__(self, "principal_payments", principal)
        object.__setattr__(self, "projection_curve_ids", MappingProxyType(projections))
        object.__setattr__(self, "fixing_days_by_leg", MappingProxyType(leg_days))

    @property
    def payment_dates(self) -> tuple[date, ...]:
        return tuple(sorted({row.pay_date for row in self.cashflows}
                            | {row.pay_date for row in self.principal_payments}))


def compile_lgm_bond_path_plan(
    contract: BondContract, *, asof: date, model_discount_curve_id: str,
    projection_curve_ids: Mapping[str, str], security_spread: float = 0.0,
    use_at_par_coupons_trades: bool = False,
) -> LgmBondPathPlan:
    """Lower an issued, live fixed/zero or indexed term FRN to path cashflows.

    The shared bond compiler owns the adjusted schedule, effective step rates,
    amortisation timing and redemption prices. Historical fixing resolution
    belongs to the common native coupon binder on the exact simulation grid.
    """
    if not isinstance(contract, BondContract):
        raise TypeError("native LGM bond paths require a BondContract")
    _date(asof, "bond path asof")
    _finite(security_spread, "bond security spread")
    if security_spread != 0.0 or contract.credit_curve_id is not None:
        raise UnsupportedAnalyticsError("native LGM cash-bond paths exclude issuer hazard and security spread")
    if contract.ex_coupon_terms is not None:
        raise UnsupportedAnalyticsError("native LGM cash-bond paths exclude ex-coupon entitlement")
    if type(use_at_par_coupons_trades) is not bool or use_at_par_coupons_trades:
        raise UnsupportedAnalyticsError("native LGM cash-bond paths require indexed, not at-par, coupon mode")
    if contract.reference_curve_id != _text(model_discount_curve_id, "model discount curve ID"):
        raise UnsupportedAnalyticsError("bond reference curve must equal its selected model discount curve")
    if not isinstance(projection_curve_ids, Mapping):
        raise TypeError("bond projection roles require an explicit index-to-curve mapping")
    projections = {key: _text(value, "bond projection curve ID")
                   for key, value in projection_curve_ids.items()}
    if set(projections) != set(contract.floating_indices):
        raise ValueError("bond projection roles must cover every contractual floating index exactly")
    for index in contract.floating_indices:
        if resolve_index(index).overnight:
            raise UnsupportedAnalyticsError("native LGM cash-bond paths exclude overnight FRNs")

    compiled = compile_bond_cashflows(contract)
    if not contract.issue_date <= asof < compiled.maturity:
        raise UnsupportedAnalyticsError("native LGM cash-bond path requires an issued, live holding")
    flows: list[CashflowSpec] = []
    fixing_days = {}
    for plan in compiled.coupons:
        coupon, terms = plan.coupon, plan.terms
        if coupon.payment_date <= asof:
            continue
        index = coupon.index_dates
        if terms.index_name is not None:
            if index is None:
                raise UnsupportedAnalyticsError("indexed FRN coupon has no resolved term-index geometry")
            # Deterministic native bond coupons accept these clocks from the
            # existing indexed-coupon evaluator; keep path scope identical.
            if day_counter(terms.coupon_day_count).name() not in {
                    "Actual/360", "Actual/365 (Fixed)", "Actual/Actual (ISDA)"}:
                raise UnsupportedAnalyticsError("unsupported indexed FRN coupon day count")
            fixing_days[(contract.trade_id, plan.leg_number)] = (
                index.convention.fixing_days if terms.fixing_days is None else terms.fixing_days)
        # Coupon carries adjusted geometry; terms carry effective balance and
        # rate/spread, including reductions and steps. Do not use the original
        # schedule's opening notional or fixed rate for every coupon.
        flows.append(CashflowSpec(
            trade_id=contract.trade_id, leg_no=plan.leg_number, cashflow_no=coupon.number,
            pay_date=coupon.payment_date, accrual_start=coupon.accrual_start,
            accrual_end=coupon.accrual_end, accrual=coupon.coupon_accrual,
            notional=terms.notional, payer=False, currency=contract.currency,
            fixed_rate=terms.fixed_rate, index=terms.index_name, spread=terms.spread,
            fixing_date=index.fixing_date if index is not None else None,
            index_maturity_date=index.maturity_date if index is not None else None,
            index_value_date=index.value_date if index is not None else None,
            index_accrual=index.index_accrual if index is not None else None,
            index_day_count=index.convention.day_count if index is not None else None,
            coupon_day_count=terms.coupon_day_count,
        ))
    principal = tuple(BondPrincipalPayment(row.payment_date, row.cash_amount)
                      for row in compiled.principal.repayments if row.payment_date > asof)
    return LgmBondPathPlan(
        trade_id=contract.trade_id, currency=contract.currency, asof=asof,
        holdings=contract.holdings, reference_curve_id=contract.reference_curve_id,
        projection_curve_ids=projections, cashflows=tuple(flows),
        principal_payments=principal, fixing_days_by_leg=fixing_days)


def _require_market(plans: tuple[LgmBondPathPlan, ...], market: LgmScenarioMarket) -> None:
    if not isinstance(market, LgmScenarioMarket):
        raise TypeError("cash-bond paths require a selected LGM scenario market")
    if (market.conditional_curve_grid is not None or market.conditional_discount_curves
            or market.conditional_projection_curves):
        raise UnsupportedAnalyticsError("cash-bond paths currently use native exact-event curves, not ORE moving grids")
    dates = set(market.paths.grid.calendar_dates)
    for plan in plans:
        if plan.asof != market.paths.identity.clock_reference_date:
            raise ValueError("bond path plan asof differs from scenario market")
        binding = market.discount_curves.get(plan.currency)
        if (binding is None or binding.reference != plan.reference_curve_id
                or market.paths.curve_fingerprints.get(binding.reference)
                != market.paths.curve_fingerprints.get(plan.currency)):
            raise ValueError("bond path reference differs from scenario model discount curve")
        if not set(plan.payment_dates) <= dates:
            raise ValueError("bond path scenario grid must contain exact live payment dates")
        for flow in plan.cashflows:
            if flow.index is None:
                continue
            projection = market.projection_curves.get(flow.index)
            if (projection is None or projection.reference != plan.projection_curve_ids[flow.index]
                    or projection.currency != plan.currency):
                raise ValueError("bond path projection role differs from selected scenario market")
            if flow.fixing_date > plan.asof and flow.fixing_date not in dates:
                raise ValueError("bond path scenario grid must contain exact future fixing dates")


def _require_bindings(plans, market, coupon_bindings):
    flows = tuple(flow for plan in plans for flow in plan.cashflows)
    if not flows:
        if coupon_bindings is not None:
            raise ValueError("principal-only bond portfolio requires no coupon binding")
        return
    from ingot.scenario_pricing.lgm_swap_paths import LgmCouponPathBindings

    if isinstance(coupon_bindings,LgmCouponPathBindings):
        coupon_bindings.require_term_only()
    if (not isinstance(coupon_bindings, LgmCouponPathBindings)
            or coupon_bindings.market is not market
            or coupon_bindings.cashflows != flows
            or coupon_bindings.asof_fixing_treatment is not AsOfFixingTreatment.RESOLVED_AT_T0):
        raise ValueError("bond coupon binding must cover exactly these coupons and the native exact-event market")
    expected_days = {key: value for plan in plans for key, value in plan.fixing_days_by_leg.items()}
    if dict(coupon_bindings.fixing_days_by_leg) != expected_days:
        raise ValueError("bond coupon binding fixing-day settings differ from compiled geometry")
    expected = {
        (flow.trade_id, flow.leg_no, flow.cashflow_no): (
            flow.fixing_date, IndexPeriod(flow.index_value_date, flow.index_maturity_date, flow.index_accrual))
        for flow in flows if flow.index is not None and flow.fixing_date > plans[0].asof
    }
    periods = {key: period for key, (_, period) in expected.items()}
    backfills = {key: IndexBackfill(fixing, fixing, period) for key, (fixing, period) in expected.items()}
    if (dict(coupon_bindings.index_periods) != periods
            or dict(coupon_bindings.index_backfills) != backfills):
        raise ValueError("bond coupon binding must retain exact-event indexed reset geometry")


def price_lgm_bond_path_marks(
    plans: Sequence[LgmBondPathPlan], market: LgmScenarioMarket, *,
    coupon_bindings: LgmCouponPathBindings | None,
) -> LgmSwapPathMarks:
    """Raw measure-currency remaining-payment marks, before deflation/netting.

    Principal is valued directly by the same conditional market as coupons,
    and FX conversion occurs only in that market. The holdings multiplier
    scales the finished instrument PV exactly once (including zero holdings).
    """
    rows = tuple(plans)
    if (not rows or any(not isinstance(plan, LgmBondPathPlan) for plan in rows)
            or len({plan.trade_id for plan in rows}) != len(rows)):
        raise ValueError("bond path marks require a nonempty portfolio of unique compiled bonds")
    _require_market(rows, market)
    _require_bindings(rows, market, coupon_bindings)
    dates = market.paths.grid.calendar_dates
    values = {plan.trade_id: np.zeros((len(dates), len(market.paths.path_ids)), dtype=float)
              for plan in rows}
    with market.reuse_bonds_by_row():
        if coupon_bindings is not None:
            for trade_id, row, contribution in iter_swap_path_contributions(
                    coupon_bindings.cashflows, dates, market, coupon_bindings.observed_fixings,
                    coupon_bindings.index_periods, coupon_bindings.index_backfills,
                    coupon_bindings.asof_fixing_treatment):
                values[trade_id][row] += contribution
        for row, valuation_date in enumerate(dates):
            for plan in rows:
                for payment in plan.principal_payments:
                    if payment.pay_date > valuation_date:
                        values[plan.trade_id][row] += market.cashflow_mark(
                            plan.currency, payment.amount, valuation_date, payment.pay_date)
    for plan in rows:
        values[plan.trade_id] *= plan.holdings
    return LgmSwapPathMarks(
        dates, market.paths.identity, values, market.paths.model_spec_fingerprint)


__all__ = ["BondPrincipalPayment", "LgmBondPathPlan", "compile_lgm_bond_path_plan",
           "price_lgm_bond_path_marks"]
