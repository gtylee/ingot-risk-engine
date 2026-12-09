"""Opt-in mixed cash holdings and derivative LGM analytics on one exact grid.

Contractual financing marks require an explicit selected mark basis and
netting attestation where applicable. This is not issuer-credit XVA,
GMRA/CSA closeout or an extension of the ordinary scenario API's contract.
"""
from __future__ import annotations

import numpy as np

from ingot.domain.mixed_bond_analytics import BondExposureAttribution, MixedAssetLgmRequest
from ingot.domain.mixed_bond_results import HoldingSleeveDistribution, MixedAssetLgmResult
from ingot.domain.financing_exposure import FinancingExposureAttribution, CrossProductNettingAttestation
from ingot.domain.mixed_bond_lineage import signed_sleeve_marks
from ingot.domain.trades import Swap, FXForward
from ingot.errors import UnsupportedAnalyticsError
from ingot.exposure.native import (
    raw_mark_cube, exposure_from_mark_assignments, xva_for_assignments,
)
from ingot.native_coupon_bindings import (
    bind_native_coupon_paths, native_swap_fixing_days, select_native_coupon_bindings,
)
from ingot.native_scenarios import build_native_lgm_market, compile_native_swap_cashflows
from ingot.native_financing_scenarios import compile_financing_paths, price_financing_paths
from ingot.scenario_pricing.lgm_bond_paths import (
    compile_lgm_bond_path_plan, price_lgm_bond_path_marks,
)
from ingot.scenario_pricing.lgm_fx import price_lgm_fx_forward
from ingot.scenario_pricing.lgm_swap_paths import price_lgm_swap_path_marks


def _bond_plans(request: MixedAssetLgmRequest):
    projections = request.market_configuration.projection_curves
    return tuple(compile_lgm_bond_path_plan(
        contract=bond, asof=request.context.asof,
        model_discount_curve_id=request.model.model_discount_curves[bond.currency],
        projection_curve_ids={index: projections[index] for index in bond.floating_indices},
        security_spread=request.product_market.security_for(bond).security_spread,
        use_at_par_coupons_trades=request.settings.use_at_par_coupons_trades,
    ) for bond in request.bonds)


def _sleeves(request, bond_cube, paths):
    """Retain signed distributions; no positive-part clipping or legal netting."""
    memberships = {}
    for row in request.bond_attributions:
        if row.purpose == "holding_sleeve":
            memberships.setdefault(row.sleeve_id, []).append(row.trade_id)
    result = {}
    for sleeve_id, trade_ids in memberships.items():
        signed = signed_sleeve_marks(bond_cube=bond_cube, trade_ids=trade_ids)
        quantiles = np.quantile(signed, (.05, .5, .95), axis=0, method="linear")
        result[sleeve_id] = HoldingSleeveDistribution(
            sleeve_id=sleeve_id, trade_ids=tuple(trade_ids), dates=paths.grid.calendar_dates,
            identity=paths.identity, signed_marks=signed, mean=tuple(np.mean(signed, axis=0)),
            q05=tuple(quantiles[0]), median=tuple(quantiles[1]), q95=tuple(quantiles[2]),
        )
    return result


def _aggregate(request, paths, raw_marks, assignments, credit):
    if not assignments:
        return None, None
    selected = {row.trade_id: raw_marks[row.trade_id] for row in assignments}
    exposure = exposure_from_mark_assignments(paths=paths, marks=selected, assignments=assignments,
        quantile=request.scenario.pfe_quantile, observations=request.scenario.observation_dates)
    return exposure, xva_for_assignments(
        credit=credit, exposure=exposure, assignments=assignments)


def run_mixed_asset_lgm(request: MixedAssetLgmRequest) -> MixedAssetLgmResult:
    """Generate exactly one market and coupon fixing ledger, then value and attribute.

    All products use the same raw reporting-currency scenario marks; FX
    conversion happens in the product kernels only. Each XVA calculation
    deflates raw marks exactly once using the domestic LGM numeraire. The
    envelope-validation output can never alter the ordinary derivative XVA.
    """
    if not isinstance(request, MixedAssetLgmRequest):
        raise TypeError("run_mixed_asset_lgm requires a typed MixedAssetLgmRequest")
    swaps = tuple(t for t in request.derivatives if isinstance(t, Swap))
    forwards = tuple(t for t in request.derivatives if isinstance(t, FXForward))
    asof = request.context.asof
    bond_plans = _bond_plans(request)
    swap_flows = compile_native_swap_cashflows(swaps, request.settings)
    bond_flows = tuple(flow for plan in bond_plans for flow in plan.cashflows)
    financing_plans = compile_financing_paths(request)
    repo_flows = financing_plans.cashflows
    flows = swap_flows + bond_flows + repo_flows
    additional_dates = (tuple(day for plan in bond_plans for day in plan.payment_dates)
                        + tuple(trade.maturity for trade in forwards)
                        + financing_plans.payment_dates)
    if not any(flow.pay_date > asof for flow in flows) and not any(
            day > asof for day in additional_dates):
        raise UnsupportedAnalyticsError("mixed LGM requires live contractual payments")
    market, _samples = build_native_lgm_market(
        request, flows, {curve.curve_id: curve.resolve(asof) for curve in request.market.curves},
        initial_fx_spots={factor.pair: spot.rate for factor, spot in
                          zip(request.model.fx_factors, request.spots, strict=True)},
        additional_payment_dates=additional_dates,
        additional_curve_query_dates=financing_plans.query_dates_by_curve,
        additional_yield_curves=financing_plans.yield_roles,
    )
    paths = market.paths
    swap_marks, bond_marks = {}, {}
    swap_binding, bond_binding, repo_binding = None, None, None
    if flows:
        fixing_days = native_swap_fixing_days(swaps)
        fixing_days.update({key: value for plan in bond_plans
                            for key, value in plan.fixing_days_by_leg.items()})
        fixing_days.update(financing_plans.fixing_days_by_leg)
        combined = bind_native_coupon_paths(flows, market, fixing_days_by_leg=fixing_days,
            fixings=request.market.fixings, today_fixing=request.settings.today_fixing)
        if swap_flows:
            swap_binding = select_native_coupon_bindings(combined, flows=swap_flows, as_swaps=True)
        if bond_flows:
            bond_binding = select_native_coupon_bindings(combined, flows=bond_flows)
        if repo_flows:
            repo_binding = select_native_coupon_bindings(combined, flows=repo_flows)
    if swap_binding is not None:
        swap_marks.update(price_lgm_swap_path_marks(swap_binding).marks)
    for trade in forwards:
        swap_marks[trade.trade_id] = price_lgm_fx_forward(trade, trade.maturity, market)
    if bond_plans:
        priced = price_lgm_bond_path_marks(bond_plans, market, coupon_bindings=bond_binding)
        if priced.identity != paths.identity or priced.dates != paths.grid.calendar_dates:
            raise ValueError("cash-bond marks must bind the single shared LGM grid")
        bond_marks.update(priced.marks)
    derivative_exposure, derivative_xva = _aggregate(
        request, paths, swap_marks, request.derivative_assignments, request.derivative_credit)
    financing_marks, forward_receipts, forward_digests, repo_receipts = price_financing_paths(
        plans=financing_plans, market=market, repo_binding=repo_binding)
    contractual_marks = swap_marks | financing_marks
    contractual_exposure, contractual_xva = _aggregate(
        request, paths, contractual_marks, request.contractual_assignments, request.contractual_credit)
    financing_cube = (raw_mark_cube(paths=paths, marks=financing_marks,
        trade_ids=tuple(trade.trade_id for trade in request.financing_trades)) if financing_marks else None)
    envelope_exposure, envelope_xva = (None, None)
    if request.envelope_bonds:
        envelope_exposure, envelope_xva = _aggregate(
            request, paths, contractual_marks | bond_marks, request.envelope_assignments,
            request.envelope_credit)
    bond_cube = (raw_mark_cube(paths=paths, marks=bond_marks,
                              trade_ids=tuple(bond.trade_id for bond in request.bonds))
                 if bond_marks else None)
    sleeves = _sleeves(request, bond_cube, paths)
    return MixedAssetLgmResult(paths=paths, derivative_exposure=derivative_exposure,
        derivative_xva=derivative_xva, derivative_assignments=request.derivative_assignments,
        derivative_credit=request.derivative_credit, bond_marks=bond_cube,
        bond_attributions=request.bond_attributions, holding_sleeves=sleeves,
        envelope_exposure=envelope_exposure, envelope_xva=envelope_xva,
        envelope_assignments=request.envelope_assignments if request.envelope_bonds else (),
        envelope_credit=request.envelope_credit,
        contractual_exposure=contractual_exposure, contractual_xva=contractual_xva,
        contractual_assignments=request.contractual_assignments, contractual_credit=request.contractual_credit,
        financing_marks=financing_cube, financing_attributions=request.financing_attributions,
        cross_product_netting_attestations=request.cross_product_netting_attestations,
        forward_payoff_receipts=forward_receipts, forward_payoff_receipt_digests=forward_digests,
        repo_mark_receipts=repo_receipts)


__all__ = ["BondExposureAttribution", "HoldingSleeveDistribution", "MixedAssetLgmRequest",
           "MixedAssetLgmResult", "FinancingExposureAttribution",
           "CrossProductNettingAttestation", "run_mixed_asset_lgm"]
