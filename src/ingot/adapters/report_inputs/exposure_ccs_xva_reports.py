"""Adapt source-bound CCS XVA results to the generic report serializers."""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping

import numpy as np

from ingot.adapters.report_inputs.exposure_ccs_xva import ExposureCCSXvaRun, _RUN_SCOPE
from ingot.exposure.kernels import CreditInputs, DeflatedExposureProfiles, compute_cva_dva
from ingot.reports.exposure import (
    rows_from_deflated_profile, render_netting_exposure, render_trade_exposure,
)
from ingot.reports.exposure_xva import render_exposure_xva_bundle
from ingot.reports.xva import TRADE_ABSENT, XVA_FIELDS, XvaRow, render_xva


def _published_profile(profile: DeflatedExposureProfiles) -> DeflatedExposureProfiles:
    # ORE uses float-backed exposure cubes for EPE and ENE. PFE and the
    # time-weighted Basel calculations retain their independently accumulated
    # double values; those are based on the original profile, not this copy.
    return replace(profile,
                   epe=tuple(float(np.float32(value)) for value in profile.epe),
                   ene=tuple(float(np.float32(value)) for value in profile.ene))


def render_original_exposure_ccs_native_reports(
    run: ExposureCCSXvaRun, credit: CreditInputs,
) -> Mapping[str, str]:
    """Publish source-requested inactive-CSA CVA and exposure report rows.

    This route explicitly excludes unrequested DVA and funding/collateral
    adjustments. ORE renders their inactive fields as zero, not a computed
    DVA value from the diagnostic.
    """
    if (not isinstance(run, ExposureCCSXvaRun) or run.scope != _RUN_SCOPE
            or run.requested_adjustments != ("CVA",)
            or not isinstance(credit, CreditInputs)
            or credit.provenance != run.credit_provenance):
        raise ValueError("native-compatible CCS reports require source-bound CVA-only results")
    profile = run.profiles_by_netting_set[run.netting_set]
    asof, horizon = profile.dates[0], profile.dates[-1]
    t0_net = sum(float(trade[0][0]) for trade in run.discounted_cube.values)
    output = {}
    xva_rows = []

    def rows_and_xva(key, raw_profile, maturity, *, netting):
        rows, basel = rows_from_deflated_profile(
            raw_profile, discount_factors=run.base_currency_discount_factors,
            discount_reference=run.base_currency_discount_reference,
            contract_maturity=maturity, key=key, netting=netting,
            expected_collateral=(t0_net, *((0.0,) * (len(profile.dates) - 1)))
            if netting else None,
        )
        published = _published_profile(raw_profile)
        rendered_rows = tuple(replace(
            row, values=dict(row.values, EPE=published.epe[i], ENE=published.ene[i],
                             **({} if netting else {"AllocatedEPE": 0.0, "AllocatedENE": 0.0})))
            for i, row in enumerate(rows))
        cva = compute_cva_dva(published, credit).cva
        values = {field: (None if not netting and field in TRADE_ABSENT else 0.0)
                  for field in XVA_FIELDS}
        values.update(CVA=cva, AllocatedCVA=cva if netting else 0.0,
                      BaselEPE=basel[0], BaselEEPE=basel[1])
        xva_rows.append(XvaRow(None if netting else key, run.netting_set,
                              profile.currency, "None", values))
        return rendered_rows

    net_rows = rows_and_xva(run.netting_set, profile, run.portfolio_maturity, netting=True)
    output[f"exposure_nettingset_{run.netting_set}.csv"] = render_netting_exposure(
        asof, horizon, profile.currency, net_rows)
    for contract in run.trade_book.contracts:
        maturity = max(flow.payment_date for flow in (*contract.coupons, *contract.principal_events))
        rows = rows_and_xva(contract.trade_id, run.profiles_by_trade[contract.trade_id],
                            maturity, netting=False)
        output[f"exposure_trade_{contract.trade_id}.csv"] = render_trade_exposure(
            asof, horizon, profile.currency, rows)
    output["xva.csv"] = render_xva(profile.currency, xva_rows)
    return output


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


__all__ = ["render_original_exposure_ccs_native_reports", "render_original_exposure_ccs_xva_reports"]
