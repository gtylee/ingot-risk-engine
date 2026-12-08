"""Adapt source-bound CCS XVA results to the generic report serializers."""
from __future__ import annotations

from typing import Mapping

from ingot.adapters.report_inputs.exposure_ccs_xva import ExposureCCSXvaRun, _RUN_SCOPE
from ingot.reports.exposure import rows_from_deflated_profile, render_netting_exposure
from ingot.reports.exposure_xva import render_exposure_xva_bundle
from ingot.reports.native_exposure_xva import (
    NativeInactiveCsaXvaReportInputs, render_native_inactive_csa_xva_reports,
)
from ingot.reports.xva import XVA_FIELDS, XvaRow, render_xva


def render_original_exposure_ccs_native_reports(
    run: ExposureCCSXvaRun,
) -> Mapping[str, str]:
    """Bind raw source-validated CCS CVA results to generic native reports."""
    if (not isinstance(run, ExposureCCSXvaRun) or run.scope != _RUN_SCOPE
            or run.requested_adjustments != ("CVA",) or run.active_exposure_by_netting_set):
        raise ValueError("native-compatible CCS reports require source-bound CVA-only results")
    maturities = run.trade_book.maturities
    inputs = NativeInactiveCsaXvaReportInputs(
        discounted_cube=run.discounted_cube, assignments=run.assignments,
        profiles_by_netting_set=run.profiles_by_netting_set,
        profiles_by_trade=run.profiles_by_trade,
        netting_maturities=run.netting_maturities,
        trade_maturities=maturities,
        discount_factors=run.base_currency_discount_factors,
        discount_reference=run.base_currency_discount_reference,
        credit_by_netting_set=run.credit_by_netting_set,
        active_adjustments=run.requested_adjustments,
    )
    return render_native_inactive_csa_xva_reports(inputs)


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
    if not run.active_exposure_by_netting_set:
        raise ValueError("active CSA results required")
    reports = {}
    xva = []
    for net, profile in run.profiles_by_netting_set.items():
        active = run.active_exposure_by_netting_set.get(net)
        rows, basel = rows_from_deflated_profile(profile,
            discount_factors=run.base_currency_discount_factors,
            discount_reference=run.base_currency_discount_reference,
            contract_maturity=run.netting_maturities[net], key=net, netting=True,
            expected_collateral=(active.expected_collateral if active else
                (profile.epe[0] - profile.ene[0], *((0.0,) * (len(profile.dates) - 1)))))
        reports[f"exposure_nettingset_{net}_diagnostic.csv"] = render_netting_exposure(
            profile.dates[0], profile.dates[-1], profile.currency, rows)
        fields = {key: None for key in XVA_FIELDS}
        fields.update(CVA=run.adjustments_by_netting_set[net].cva, BaselEPE=basel[0], BaselEEPE=basel[1])
        xva.append(XvaRow(None, net, profile.currency, "None", fields))
    reports["xva_diagnostic.csv"] = render_xva(run.raw_cube.currency, xva)
    return reports
