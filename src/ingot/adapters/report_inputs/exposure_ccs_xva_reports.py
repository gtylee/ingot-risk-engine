"""Adapt source-bound CCS XVA results to the generic report serializers."""
from __future__ import annotations

from typing import Mapping

from ingot.adapters.report_inputs.exposure_ccs_xva import ExposureCCSXvaRun, _RUN_SCOPE
from ingot.adapters.report_inputs.exposure_linear_xva_controls import read_allocation_controls
from ingot.reports.exposure import rows_from_deflated_profile
from ingot.reports.active_exposure_xva import render_active_csa_diagnostic_reports
from ingot.reports.exposure_xva import render_exposure_xva_bundle
from ingot.exposure.ore_credit import calculate_ore_static_credit_book
from ingot.reports.native_exposure_xva import (
    NativeInactiveCsaXvaReportInputs, render_native_inactive_csa_xva_reports,
)
from ingot.reports.xva import XVA_FIELDS, XvaRow, render_xva


def render_original_exposure_ccs_native_reports(
    run: ExposureCCSXvaRun, *, netting_profiles: bool = True, trade_profiles: bool = True,
) -> Mapping[str, str]:
    """Bind raw source-validated CCS CVA results to generic native reports."""
    if not isinstance(run, ExposureCCSXvaRun) or run.scope != _RUN_SCOPE:
        raise ValueError("native-compatible CCS reports require source-bound results")
    maturities = run.trade_book.maturities
    funding_fields = set(run.computed_adjustments) - {"CVA", "DVA"}
    net_adjustments = {}
    if run.computed_adjustments != ("CVA",) or run.active_exposure_by_netting_set:
        for net in run.profiles_by_netting_set:
            net_adjustments[net] = {
                **{name: run.funding_by_netting_set[net][name] for name in funding_fields},
                **(run.active_collateral_adjustments_by_netting_set.get(
                    net, {"COLVA": 0.0, "CollateralFloor": 0.0})
                   if run.active_exposure_by_netting_set else {})
            }
    trade_adjustments = {trade: {name: run.funding_by_trade[trade][name]
                                for name in funding_fields}
                         for trade in run.profiles_by_trade} if funding_fields else {}
    allocation_method, allocation_limit = read_allocation_controls(run.entrypoint)
    inputs = NativeInactiveCsaXvaReportInputs(
        discounted_cube=run.discounted_cube, assignments=run.assignments,
        credit_book=calculate_ore_static_credit_book(
            run.discounted_cube, run.assignments, run.profiles_by_netting_set,
            run.profiles_by_trade, run.credit_by_netting_set,
            allocation_method=allocation_method, marginal_limit=allocation_limit,
            active_exposure_by_netting_set=run.active_exposure_by_netting_set,
            netting_credit=run.native_credit_by_netting_set),
        netting_maturities=run.netting_maturities,
        trade_maturities=maturities,
        discount_factors=run.base_currency_discount_factors,
        discount_reference=run.base_currency_discount_reference,
        active_adjustments=((*run.computed_adjustments, "COLVA", "CollateralFloor")
                            if run.active_exposure_by_netting_set else run.computed_adjustments),
        computed_adjustments_by_netting_set=net_adjustments,
        computed_adjustments_by_trade=trade_adjustments,
        expected_collateral_by_netting_set={net: value.expected_collateral
            for net, value in run.active_exposure_by_netting_set.items()},
        allocation_method=allocation_method,
    )
    return render_native_inactive_csa_xva_reports(
        inputs, netting_profiles=netting_profiles, trade_profiles=trade_profiles)


def render_original_exposure_ccs_xva_reports(run: ExposureCCSXvaRun) -> Mapping[str, str]:
    """Bind CCS provenance and calculated rows to shared report renderers."""
    if not isinstance(run, ExposureCCSXvaRun) or run.scope != _RUN_SCOPE:
        raise TypeError("source-bound CCS zero-MPOR XVA result is required")
    if run.active_exposure_by_netting_set:
        return render_active_ccs_diagnostic_reports(run)
    first_profile = next(iter(run.profiles_by_netting_set.values()))
    asof = first_profile.dates[0]
    net_rows, trade_rows, xva_rows = {}, {}, []
    for net, profile in run.profiles_by_netting_set.items():
        rows, basel = rows_from_deflated_profile(
            profile, discount_factors=run.base_currency_discount_factors,
            discount_reference=run.base_currency_discount_reference,
            contract_maturity=run.netting_maturities[net], key=net,
            netting=True, expected_collateral=(run.active_exposure_by_netting_set[net].expected_collateral
                if net in run.active_exposure_by_netting_set else tuple(0.0 for _ in profile.dates)),
        )
        net_rows[net] = rows
        adjustment = run.adjustments_by_netting_set[net]
        values = {field: None for field in XVA_FIELDS}
        values.update({
            "CVA": adjustment.cva, "DVA": adjustment.dva,
            "AllocatedCVA": adjustment.cva, "AllocatedDVA": adjustment.dva,
            "BaselEPE": basel[0], "BaselEEPE": basel[1],
        })
        xva_rows.append(XvaRow(None, net, profile.currency, "None", values))
    for trade_id, trade_profile in run.profiles_by_trade.items():
        rows, _ = rows_from_deflated_profile(
            trade_profile, discount_factors=run.base_currency_discount_factors,
            discount_reference=run.base_currency_discount_reference,
            contract_maturity=run.trade_book.maturities[trade_id], key=trade_id, netting=False,
        )
        trade_rows[trade_id] = rows
    status = (
        ("Status", "DIAGNOSTIC_NOT_NATIVE_PARITY"),
        ("Scope", run.scope),
        ("PathCount", str(len(run.raw_cube.path_ids))),
        ("PathIdRange", f"{run.raw_cube.path_ids[0]}..{run.raw_cube.path_ids[-1]}"),
        ("FactorOrder", "|".join(run.market_run.generated_paths.factor_order)),
        ("PathAlgorithm", run.market_run.generated_paths.stream_algorithm),
        ("PathSeed", str(run.market_run.generated_paths.stream_seed)),
        ("Measure", run.raw_cube.identity.measure),
        ("Currency", run.raw_cube.currency),
        ("NettingSets", "|".join(run.profiles_by_netting_set)),
        ("MPOR", "source Symmetric active CSA" if run.active_exposure_by_netting_set else "0W"),
        ("GapCashflows", "source Symmetric stored-default cube" if run.active_exposure_by_netting_set else "none; zero-MPOR same-date closeout"),
        ("RequestedAdjustments", "|".join(run.requested_adjustments)),
        ("DVA", "not requested by source XML"),
        ("T0Valuation", "ordinary pricing NPVs and ScenarioSimMarket cube NPVs are separate"),
        ("T0OrdinaryVsCubeMaxAbsoluteDifferenceBase",
         f"{run.max_t0_ordinary_vs_cube_base:.12g}"),
        ("CreditProvenance", run.credit_provenance),
        ("NativeComparison", "saved scenario, raw-cube and trade-profile diagnostics; full XVA parity not established"),
    )
    return render_exposure_xva_bundle(
        asof=asof, maturity=first_profile.dates[-1], reporting_currency=first_profile.currency,
        netting_rows=net_rows, trade_rows=trade_rows,
        xva_rows=tuple(xva_rows), status_fields=status, source_sha256=run.source_sha256,
    )


__all__ = ["render_original_exposure_ccs_native_reports", "render_original_exposure_ccs_xva_reports"]

def render_active_ccs_diagnostic_reports(run: ExposureCCSXvaRun) -> Mapping[str, str]:
    """Publish only computed netting results, in explicitly diagnostic filenames."""
    return render_active_csa_diagnostic_reports(
        profiles_by_netting_set=run.profiles_by_netting_set,
        adjustments_by_netting_set=run.adjustments_by_netting_set,
        netting_maturities=run.netting_maturities,
        expected_collateral_by_active_netting={net: active.expected_collateral
            for net, active in run.active_exposure_by_netting_set.items()},
        discount_factors=run.base_currency_discount_factors,
        discount_reference=run.base_currency_discount_reference,
        currency=run.raw_cube.currency,
    )
