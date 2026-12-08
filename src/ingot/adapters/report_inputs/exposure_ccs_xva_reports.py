"""Adapt source-bound CCS XVA results to the generic report serializers."""
from __future__ import annotations

from typing import Mapping

from ingot.adapters.report_inputs.exposure_ccs_xva import ExposureCCSXvaRun, _RUN_SCOPE
from ingot.reports.exposure import rows_from_deflated_profile
from ingot.reports.exposure_xva import render_exposure_xva_bundle
from ingot.reports.xva import XVA_FIELDS, XvaRow


def render_original_exposure_ccs_xva_reports(run: ExposureCCSXvaRun) -> Mapping[str, str]:
    """Bind CCS provenance and calculated rows to shared report renderers."""
    if not isinstance(run, ExposureCCSXvaRun) or run.scope != _RUN_SCOPE:
        raise TypeError("source-bound CCS zero-MPOR XVA result is required")
    profile = run.profiles_by_netting_set[run.netting_set]
    asof = profile.dates[0]
    net_rows, basel = rows_from_deflated_profile(
        profile, discount_factors=run.base_currency_discount_factors,
        discount_reference=run.base_currency_discount_reference,
        contract_maturity=run.portfolio_maturity, key=run.netting_set,
        netting=True, expected_collateral=tuple(0.0 for _ in profile.dates),
    )
    trade_rows = {}
    for trade_id, trade_profile in run.profiles_by_trade.items():
        rows, _ = rows_from_deflated_profile(
            trade_profile, discount_factors=run.base_currency_discount_factors,
            discount_reference=run.base_currency_discount_reference,
            contract_maturity=run.portfolio_maturity, key=trade_id, netting=False,
        )
        trade_rows[trade_id] = rows
    values = {field: None for field in XVA_FIELDS}
    values.update({
        "CVA": run.closeout.cva, "DVA": run.closeout.dva,
        "AllocatedCVA": run.closeout.cva, "AllocatedDVA": run.closeout.dva,
        "BaselEPE": basel[0], "BaselEEPE": basel[1],
    })
    xva_rows = (XvaRow(None, run.netting_set, profile.currency, "None", values),)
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
        ("NettingSet", run.netting_set),
        ("MPOR", "0W"),
        ("GapCashflows", "none; zero-MPOR same-date closeout"),
        ("RequestedAdjustments", "|".join(run.requested_adjustments)),
        ("DVA", "diagnostic only; not requested by source XML"),
        ("T0Valuation", "ordinary pricing NPVs and ScenarioSimMarket cube NPVs are separate"),
        ("T0OrdinaryVsCubeMaxAbsoluteDifferenceEUR",
         f"{run.max_t0_ordinary_vs_cube_eur:.12g}"),
        ("CreditProvenance", run.credit_provenance),
        ("NativeComparison", "saved scenario, raw-cube and trade-profile diagnostics; full XVA parity not established"),
    )
    return render_exposure_xva_bundle(
        asof=asof, maturity=profile.dates[-1], reporting_currency=profile.currency,
        netting_rows={run.netting_set: net_rows}, trade_rows=trade_rows,
        xva_rows=xva_rows, status_fields=status, source_sha256=run.source_sha256,
    )


__all__ = ["render_original_exposure_ccs_xva_reports"]
