"""Fixed-income forward marks on native exact-event LGM paths.

Reference, income and payoff-discount curve roles are distinct. ORE's
forward entitlement cutoff is contractual maturity F, not rolling bond
delivery. F freezes the local payoff before any payment exclusion; a delayed
cash receivable exists only under a separately opted-in native convention.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

from ingot.domain.validation import _currency, _date, _finite, _positive, _text
from ingot.errors import UnsupportedAnalyticsError
from ingot.products.bond_cashflows import compile_bond_cashflows
from ingot.products.bond_forward_geometry import (
    delivery_accrued_amount, resolve_bond_forward_geometry, resolved_coupon_at_rate,
)
from ingot.products.bond_forward_terms import BondForwardContract
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.lgm_bond_forward_receipts import (
    ForwardRealisedPayoff, LgmBondForwardPathMarks,
)
from ingot.scenario_pricing.lgm_yield_roles import yield_role_fingerprint_key


@dataclass(frozen=True, slots=True)
class BondForwardEntitledPayment:
    """Instrument-level coupon or principal, strictly after forward maturity."""

    payment_date: date
    amount: float
    flow_type: str

    def __post_init__(self) -> None:
        _date(self.payment_date, "entitled payment date")
        _finite(self.amount, "entitled bond payment amount")
        if self.flow_type not in {"Coupon", "Principal"}:
            raise ValueError("forward entitlement requires a coupon or principal payment")
        if self.flow_type == "Principal":
            _positive(self.amount, "entitled principal")


@dataclass(frozen=True, slots=True)
class LgmBondForwardPathPlan:
    """One forward's resolved fixed/zero entitlement and distinct curve roles."""

    trade_id: str
    currency: str
    asof: date
    forward_maturity: date
    delivery_date: date
    payoff_date: date
    settlement_type: str
    holdings: float
    direction: float
    dirty_strike_amount: float
    effective_face_at_delivery: float
    accrued_amount_at_delivery: float
    model_discount_curve_id: str
    reference_curve_id: str
    income_curve_id: str
    discount_curve_id: str
    entitled_payments: tuple[BondForwardEntitledPayment, ...]
    compensation_amount: float
    compensation_date: date | None
    frozen_cash_receivable: bool = False

    def __post_init__(self) -> None:
        for name in ("trade_id", "model_discount_curve_id", "reference_curve_id",
                     "income_curve_id", "discount_curve_id"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        object.__setattr__(self, "currency", _currency(self.currency, "forward currency"))
        for name in ("asof", "forward_maturity", "delivery_date", "payoff_date"):
            _date(getattr(self, name), name)
        if not self.asof < self.forward_maturity <= min(self.payoff_date, self.delivery_date):
            raise ValueError("forward plan requires ordered valuation, maturity and payoff")
        _positive(self.holdings, "forward underlying holdings")
        _positive(self.effective_face_at_delivery, "forward effective face")
        for name in ("dirty_strike_amount", "accrued_amount_at_delivery", "compensation_amount"):
            _finite(getattr(self, name), name)
        if (self.direction not in {-1., 1.} or type(self.direction) is bool
                or self.settlement_type not in {"Cash", "Physical"}
                or type(self.frozen_cash_receivable) is not bool):
            raise ValueError("explicit forward direction, settlement and fixing policy required")
        if self.payoff_date > self.forward_maturity:
            if self.settlement_type != "Cash" or not self.frozen_cash_receivable:
                raise UnsupportedAnalyticsError("delayed payoff requires an explicit frozen cash receivable")
        elif self.frozen_cash_receivable:
            raise ValueError("same-day payoff does not require a frozen cash receivable")
        if self.settlement_type == "Physical" and self.delivery_date != self.payoff_date:
            raise ValueError("physical payoff date differs from bond delivery")
        amounts = tuple(self.entitled_payments)
        if (not amounts or any(not isinstance(row, BondForwardEntitledPayment)
                               or row.payment_date <= self.forward_maturity for row in amounts)
                or not any(row.flow_type == "Principal" for row in amounts)):
            raise ValueError("forward entitlement must contain remaining principal and strictly post-F payments")
        if self.compensation_date is not None:
            _date(self.compensation_date, "forward compensation date")
            if not self.asof < self.compensation_date <= self.forward_maturity:
                raise ValueError("live compensation must lie between asof and forward maturity")
        if ((self.compensation_date is None) != (self.compensation_amount == 0.)
                or self.direction * self.compensation_amount > 0.):
            raise ValueError("forward compensation is a separate signed payment by the long")
        object.__setattr__(self, "entitled_payments", amounts)

    @property
    def plan_fingerprint(self) -> str:
        """Digest of the exact immutable resolved entitlement and contract roles."""
        return sha256(repr(self).encode("utf-8")).hexdigest()

    @property
    def event_dates(self) -> tuple[date, ...]:
        days = {self.forward_maturity, self.payoff_date}
        if self.compensation_date is not None:
            days.add(self.compensation_date)
        return tuple(sorted(days))

    @property
    def payment_dates(self) -> tuple[date, ...]:
        """Contractual event grid dates, including the payoff fixing date."""
        return self.event_dates

    @property
    def query_dates(self) -> tuple[date, ...]:
        """Underlying entitlement extends curve horizons, not the simulation grid."""
        return tuple(sorted({row.payment_date for row in self.entitled_payments}))

    @property
    def required_curve_ids(self) -> Mapping[str, str]:
        return MappingProxyType({key: self.currency for key in (
            self.reference_curve_id, self.income_curve_id, self.discount_curve_id)})


def compile_lgm_bond_forward_path_plan(
    contract: BondForwardContract, *, asof: date, model_discount_curve_id: str,
    security_spread: float = 0., use_at_par_coupons_trades: bool = False,
    allow_frozen_cash_receivable: bool = False,
) -> LgmBondForwardPathPlan:
    """Compile only credit-free fixed/zero underlying with explicit roles.

    Distinct same-currency reference, income and payoff curves can be moved
    on the shared LGM state with deterministic basis. No security spread,
    issuer hazard, ex-coupon, floating coupon or delayed physical settlement
    is approximated.
    """
    if type(contract) is not BondForwardContract:
        raise TypeError("native LGM financing paths require BondForwardContract")
    _date(asof, "forward path asof")
    _finite(security_spread, "forward security spread")
    if (security_spread != 0. or contract.bond.credit_curve_id is not None
            or contract.bond.ex_coupon_terms is not None):
        raise UnsupportedAnalyticsError("bond forward paths exclude issuer credit, spread and ex-coupon terms")
    if contract.bond.floating_indices:
        raise UnsupportedAnalyticsError("bond forward paths currently require fixed or zero-coupon underlying")
    if type(use_at_par_coupons_trades) is not bool or use_at_par_coupons_trades:
        raise UnsupportedAnalyticsError("native financing paths require indexed coupon settings")
    if type(allow_frozen_cash_receivable) is not bool:
        raise ValueError("frozen cash receivable allowance must be explicit boolean")
    bond = contract.bond
    if not bond.issue_date <= asof < contract.forward_maturity:
        raise UnsupportedAnalyticsError("bond forward paths require an issued bond and pre-F valuation")
    compiled = compile_bond_cashflows(bond)
    geometry = resolve_bond_forward_geometry(contract, compiled)
    delayed = geometry.payoff_date > contract.forward_maturity
    if delayed and (contract.settlement_type != "Cash" or not allow_frozen_cash_receivable):
        raise UnsupportedAnalyticsError("delayed physical payoff is unsupported; delayed cash requires explicit frozen receivable")
    # The native entitlement date and rolling bond delivery date deliberately
    # differ. Payoff uses only payments strictly after F, even where a coupon
    # or principal payment on F is before the rolling settlement date.
    entitled = []
    for plan in compiled.coupons:
        if plan.coupon.payment_date > contract.forward_maturity:
            amount = float(resolved_coupon_at_rate(plan, plan.terms.fixed_rate).amount())
            entitled.append(BondForwardEntitledPayment(plan.coupon.payment_date, amount, "Coupon"))
    entitled.extend(BondForwardEntitledPayment(row.payment_date, row.cash_amount, "Principal")
                    for row in compiled.principal.repayments if row.payment_date > contract.forward_maturity)
    accrual = delivery_accrued_amount(geometry, holdings=bond.holdings,
        coupon_rate=geometry.accrued_coupon_plan.terms.fixed_rate if geometry.accrued_coupon_plan else None)
    dirty_strike = geometry.strike_amount + (accrual if contract.price_basis == "clean" else 0.)
    compensation = (contract.compensation_amount if contract.compensation_amount
                    and contract.compensation_date > asof else 0.)
    return LgmBondForwardPathPlan(
        trade_id=contract.trade_id, currency=bond.currency, asof=asof,
        forward_maturity=geometry.forward_maturity, delivery_date=geometry.delivery_date,
        payoff_date=geometry.payoff_date, settlement_type=contract.settlement_type,
        holdings=bond.holdings, direction=geometry.direction, dirty_strike_amount=dirty_strike,
        effective_face_at_delivery=geometry.effective_face_at_delivery,
        accrued_amount_at_delivery=accrual, model_discount_curve_id=model_discount_curve_id,
        reference_curve_id=bond.reference_curve_id, income_curve_id=bond.income_curve_id,
        discount_curve_id=contract.discount_curve_id,
        entitled_payments=tuple(sorted(entitled, key=lambda row: row.payment_date)),
        compensation_amount=-geometry.direction * compensation,
        compensation_date=contract.compensation_date if compensation else None,
        frozen_cash_receivable=delayed)


def _require_market(plans, market):
    if not isinstance(market, LgmScenarioMarket):
        raise TypeError("bond forward paths require a shared native LGM scenario market")
    if (market.conditional_curve_grid is not None or market.conditional_discount_curves
            or market.conditional_projection_curves):
        raise UnsupportedAnalyticsError("bond forward paths use native exact events, not ORE moving grids")
    dates = set(market.paths.grid.calendar_dates)
    for plan in plans:
        model_role = market.discount_curves.get(plan.currency)
        if (plan.asof != market.paths.identity.clock_reference_date or model_role is None
                or model_role.reference != plan.model_discount_curve_id):
            raise ValueError("forward plan asof/model discount differs from shared scenario market")
        if not set(plan.event_dates) <= dates:
            raise ValueError("forward maturity, payoff and compensation must lie on the exact event grid")
        for role in plan.required_curve_ids:
            market.yield_curve(plan.currency, curve_id=role)
            if yield_role_fingerprint_key(role, plan.currency) not in market.paths.curve_fingerprints:
                raise ValueError("forward requires explicitly source-bound yield role fingerprints")


def _forward_amount(plan, market, valuation_date):
    """Local signed forward payoff estimate before discounting to S."""
    entitled = np.zeros(len(market.paths.path_ids), dtype=float)
    for payment in plan.entitled_payments:
        discount = market.conditional_yield_bond(
            plan.currency, valuation_date, payment.payment_date, curve_id=plan.reference_curve_id)
        entitled += payment.amount * discount
    income = market.conditional_yield_bond(
        plan.currency, valuation_date, plan.forward_maturity, curve_id=plan.income_curve_id)
    dirty = plan.holdings * entitled / income
    amount = plan.direction * (dirty - plan.dirty_strike_amount)
    if not np.isfinite(amount).all():
        raise ValueError("bond forward conditional payoff must be finite")
    return amount


def price_lgm_bond_forward_path_marks(
    plans: Sequence[LgmBondForwardPathPlan], market: LgmScenarioMarket,
) -> LgmBondForwardPathMarks:
    """Reprice each live forward and freeze its separately recorded F payoff.

    The local payoff discounted to S and any compensation are summed before
    the single reporting-currency conversion. Ex-payment exposure is exactly
    zero once paid, including F=S, while the F payoff ledger remains intact.
    """
    rows = tuple(plans)
    if (not rows or any(not isinstance(plan, LgmBondForwardPathPlan) for plan in rows)
            or len({plan.trade_id for plan in rows}) != len(rows)):
        raise ValueError("bond forward paths require a nonempty collection of unique plans")
    _require_market(rows, market)
    dates, identity = market.paths.grid.calendar_dates, market.paths.identity
    count = len(identity.path_ids)
    values = {plan.trade_id: np.zeros((len(dates), count)) for plan in rows}
    realised = {}
    frozen_dates = {plan.trade_id: [] for plan in rows}
    frozen_discounts = {plan.trade_id: [] for plan in rows}
    with market.reuse_bonds_by_row():
        for row, valuation in enumerate(dates):
            for plan in rows:
                if valuation <= plan.forward_maturity:
                    amount = _forward_amount(plan, market, valuation)
                    if valuation == plan.forward_maturity:
                        realised[plan.trade_id] = amount.copy()
                elif valuation < plan.payoff_date:
                    amount = realised[plan.trade_id]
                else:
                    continue
                if valuation >= plan.payoff_date:
                    continue
                # This is the exact discount vector used in the mark, not a
                # derived/recomputed ratio that fails for a zero payoff.
                discount = market.conditional_yield_bond(
                    plan.currency, valuation, plan.payoff_date, curve_id=plan.discount_curve_id)
                local = amount * discount
                if valuation >= plan.forward_maturity:
                    frozen_dates[plan.trade_id].append(valuation)
                    frozen_discounts[plan.trade_id].append(discount)
                if plan.compensation_date is not None and valuation < plan.compensation_date:
                    local = local + market.local_cashflow_mark(
                        plan.currency, plan.compensation_amount, valuation, plan.compensation_date,
                        curve_id=plan.discount_curve_id)
                values[plan.trade_id][row] = market.local_to_reporting(
                    plan.currency, local, valuation)
    receipts = {}
    for plan in rows:
        key = plan.trade_id
        receipts[key] = ForwardRealisedPayoff(
            trade_id=key, currency=plan.currency, fixing_date=plan.forward_maturity,
            payment_date=plan.payoff_date, identity=identity, signed_local_amount=realised[key],
            settlement_type=plan.settlement_type,
            frozen_cash_receivable=plan.frozen_cash_receivable,
            compensation_date=plan.compensation_date, compensation_amount=plan.compensation_amount,
            payoff_discount_curve_id=plan.discount_curve_id,
            payoff_discount_curve_fingerprint=market.paths.curve_fingerprints[
                yield_role_fingerprint_key(plan.discount_curve_id, plan.currency)],
            frozen_discount_dates=tuple(frozen_dates[key]),
            frozen_discount_factors=np.asarray(frozen_discounts[key], dtype=float).reshape((-1, count)),
            plan_fingerprint=plan.plan_fingerprint)
    digests = {key: receipt.receipt_digest for key, receipt in receipts.items()}
    return LgmBondForwardPathMarks(
        dates, identity, values, market.paths.model_spec_fingerprint, receipts, digests)


__all__ = ["BondForwardEntitledPayment", "LgmBondForwardPathPlan", "ForwardRealisedPayoff",
           "LgmBondForwardPathMarks", "compile_lgm_bond_forward_path_plan", "price_lgm_bond_forward_path_marks"]
