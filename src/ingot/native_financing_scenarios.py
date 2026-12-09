"""Compile and value financing obligations on the shared native LGM event grid."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

from ingot.domain.financing_lineage import RepoMarkReceipt
from ingot.products.bond_forward_terms import BondForwardContract
from ingot.products.bond_repo_terms import BondRepoContract

if TYPE_CHECKING:
    from ingot.domain.mixed_bond_analytics import MixedAssetLgmRequest
    from ingot.scenario_pricing.lgm_bond_forward_paths import LgmBondForwardPathPlan
    from ingot.scenario_pricing.lgm_bond_repo_paths import LgmBondRepoPathPlan


@dataclass(frozen=True, slots=True)
class FinancingPathPlans:
    """Only actual live events enter the Sobol grid; query dates remain role-bound."""

    forwards: tuple[LgmBondForwardPathPlan, ...] = ()
    repos: tuple[LgmBondRepoPathPlan, ...] = ()

    @property
    def cashflows(self):
        return tuple(flow for plan in self.repos for flow in plan.cashflows)

    @property
    def fixing_days_by_leg(self):
        return {key: value for plan in self.repos for key, value in plan.fixing_days_by_leg.items()}

    @property
    def payment_dates(self) -> tuple[date, ...]:
        return tuple(sorted({day for plan in (*self.forwards, *self.repos)
                             for day in plan.payment_dates}))

    @property
    def yield_roles(self) -> dict[str, str]:
        roles = {}
        for bindings in (*(plan.required_curve_ids for plan in self.forwards),
                         *(plan.yield_curve_roles for plan in self.repos)):
            for key, currency in bindings.items():
                if roles.setdefault(key, currency) != currency:
                    raise ValueError("financing curve role cannot belong to multiple currencies")
        return roles

    @property
    def query_dates_by_curve(self) -> dict[str, tuple[date, ...]]:
        dates = {}
        for plan in self.forwards:
            dates.setdefault(plan.reference_curve_id, set()).update(plan.query_dates)
        for plan in self.repos:
            if plan.contract.include_security_leg:
                dates.setdefault(plan.reference_curve_id, set()).update(
                    payment.payment_date for payment in plan.security_payments)
            if plan.cash_projection_curve_id is not None:
                dates.setdefault(plan.cash_projection_curve_id, set()).update(
                    day for flow in plan.cashflows if flow.fixing_date is not None
                    and flow.fixing_date > plan.asof
                    for day in (flow.index_value_date, flow.index_maturity_date))
        return {key: tuple(sorted(days)) for key, days in dates.items()}


def compile_financing_paths(request: MixedAssetLgmRequest) -> FinancingPathPlans:
    if not request.financing_trades:
        return FinancingPathPlans()
    from ingot.scenario_pricing.lgm_bond_forward_paths import compile_lgm_bond_forward_path_plan
    from ingot.scenario_pricing.lgm_bond_repo_paths import compile_lgm_bond_repo_path_plan

    attribution = {row.trade_id: row for row in request.financing_attributions}
    forwards, repos = [], []
    for trade in request.financing_trades:
        spread = request.product_market.security_for(trade.bond).security_spread
        if isinstance(trade, BondForwardContract):
            forwards.append(compile_lgm_bond_forward_path_plan(contract=trade,
                asof=request.context.asof,
                model_discount_curve_id=request.model.model_discount_curves[trade.currency],
                security_spread=spread, use_at_par_coupons_trades=request.settings.use_at_par_coupons_trades,
                allow_frozen_cash_receivable=attribution[trade.trade_id].allow_frozen_cash_receivable))
        elif isinstance(trade, BondRepoContract):
            index = trade.cash_leg.index_name
            repos.append(compile_lgm_bond_repo_path_plan(contract=trade, asof=request.context.asof,
                cash_projection_curve_id=(request.market_configuration.projection_curves[index]
                                          if index is not None else None),
                security_spread=spread, use_at_par_coupons_trades=request.settings.use_at_par_coupons_trades))
        else:
            raise TypeError("unsupported financing path contract")
    return FinancingPathPlans(tuple(forwards), tuple(repos))


def price_financing_paths(*, plans, market, repo_binding):
    """Retain only outer trade marks and actual payoff/component evidence."""
    marks, forward_receipts, forward_digests, repo_receipts = {}, {}, {}, {}
    paths = market.paths

    def accept(priced, expected_ids):
        if (priced.identity != paths.identity or priced.dates != paths.grid.calendar_dates
                or priced.model_spec_fingerprint != paths.model_spec_fingerprint
                or set(priced.marks) != set(expected_ids)):
            raise ValueError("financing marks must cover outer obligations on the common scenario")
        marks.update(priced.marks)

    if plans.forwards:
        from ingot.scenario_pricing.lgm_bond_forward_paths import price_lgm_bond_forward_path_marks

        priced = price_lgm_bond_forward_path_marks(plans=plans.forwards, market=market)
        accept(priced, tuple(plan.trade_id for plan in plans.forwards))
        forward_receipts.update(priced.payoff_receipts)
        forward_digests.update(priced.payoff_receipt_digests)
    if plans.repos:
        from ingot.scenario_pricing.lgm_bond_repo_paths import price_lgm_bond_repo_path_marks

        priced = price_lgm_bond_repo_path_marks(plans=plans.repos, market=market,
                                               coupon_bindings=repo_binding)
        accept(priced, tuple(plan.trade_id for plan in plans.repos))
        for plan in plans.repos:
            key = plan.trade_id
            repo_receipts[key] = RepoMarkReceipt(trade_id=key, currency=plan.currency,
                repayment_date=priced.repayment_dates[key], identity=paths.identity,
                dates=paths.grid.calendar_dates, mark_basis=priced.mark_basis[key],
                cash_local_marks=priced.cash_local_marks[key], security_local_marks=priced.security_local_marks[key])
    return marks, forward_receipts, forward_digests, repo_receipts
