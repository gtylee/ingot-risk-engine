"""Bind linear LGM exposure and XVA values to the shared ORE CSV serializers."""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping

from ingot.adapters.report_inputs.exposure_linear_lgm_xva import ExposureLinearLgmXvaRun
from ingot.reports.exposure import rows_from_deflated_profile
from ingot.reports.exposure_xva import render_exposure_xva_bundle
from ingot.reports.xva import TRADE_ABSENT, XVA_FIELDS, XvaRow


def render_original_exposure_linear_lgm_reports(run: ExposureLinearLgmXvaRun) -> Mapping[str, str]:
    """Render core exposure and XVA reports; side analytics remain explicit gaps."""
    if not isinstance(run, ExposureLinearLgmXvaRun):
        raise TypeError("resolved original linear LGM XVA run is required")
    currency = run.raw_cube.currency
    dates = run.raw_cube.dates
    netting_rows, trade_rows, xva_rows = {}, {}, []
    assignments = dict(zip(run.assignments.trade_ids, run.assignments.netting_sets))
    for net_id, profile in sorted(run.profiles_by_netting_set.items()):
        trades = tuple(key for key, value in assignments.items() if value == net_id)
        maturity = max(run.maturity_by_trade[key] for key in trades)
        # Native inactive-CSA output stores the initial signed netting mark
        # as its date-zero ExpectedCollateral field, zero on future dates.
        initial_net = profile.epe[0] - profile.ene[0]
        rows, basel = rows_from_deflated_profile(
            profile, discount_factors=run.base_currency_discount_factors,
            discount_reference=run.base_currency_discount_reference,
            contract_maturity=maturity, key=net_id, netting=True,
            expected_collateral=(initial_net, *([0.0] * (len(dates)-1))),
        )
        netting_rows[net_id] = rows
        adjustment = run.adjustments_by_netting_set[net_id]
        fields = {name: 0.0 for name in XVA_FIELDS}
        fields.update(run.funding_by_netting_set[net_id])
        fields.update(CVA=adjustment.cva, DVA=adjustment.dva,
                      AllocatedCVA=adjustment.cva, AllocatedDVA=adjustment.dva,
                      BaselEPE=basel[0], BaselEEPE=basel[1])
        xva_rows.append(XvaRow(None, net_id, currency, "None", fields))
        for key in trades:
            rows, basel = rows_from_deflated_profile(
                run.profiles_by_trade[key], discount_factors=run.base_currency_discount_factors,
                discount_reference=run.base_currency_discount_reference,
                contract_maturity=run.maturity_by_trade[key], key=key, netting=False,
            )
            # The selected source's allocation method is None. Native
            # NoneExposureAllocator leaves allocated trade EPE/ENE at zero.
            trade_rows[key] = tuple(replace(row, values={
                **row.values, "AllocatedEPE": 0.0, "AllocatedENE": 0.0,
            }) for row in rows)
            adjustment = run.adjustments_by_trade[key]
            fields = {name: None if name in TRADE_ABSENT else 0.0 for name in XVA_FIELDS}
            fields.update(run.funding_by_trade[key])
            fields.update(CVA=adjustment.cva, DVA=adjustment.dva,
                          BaselEPE=basel[0], BaselEEPE=basel[1])
            xva_rows.append(XvaRow(key, net_id, currency, "None", fields))
    generated = run.source.calibrated_run.generated_paths
    status = (
        ("Status", "SOURCE_STATIC_CREDIT_CORE_DIAGNOSTIC"),
        ("Scope", "Inactive-CSA static credit and named funding; full mixed-asset or side-report parity not claimed"),
        ("PathCount", str(len(run.raw_cube.path_ids))),
        ("PathSeed", str(generated.stream_seed)),
        ("PathAlgorithm", generated.stream_algorithm),
        ("FactorOrder", "|".join(generated.factor_order)),
        ("FullSobolFactorOrder", "|".join(generated.full_factor_order)),
        ("OmittedTrailingFactors", "|".join(run.source.projection.omitted_factors)),
        ("IgnoredInactiveCreditCorrelations", repr(run.source.projection.ignored_inactive_correlations)),
        ("ExcludedExpiredTrades", "|".join(run.excluded_expired_trades)),
        ("RequestedAdjustments", "|".join(run.requested_adjustments)),
        ("ComputedAdjustments", "|".join(run.computed_adjustments)),
        ("UnsupportedOutputs", "|".join(run.unsupported_outputs)),
        ("CreditProvenance", run.credit_provenance),
    )
    return render_exposure_xva_bundle(
        asof=dates[0], maturity=dates[-1], reporting_currency=currency,
        netting_rows=netting_rows, trade_rows=trade_rows, xva_rows=xva_rows,
        status_fields=status, source_sha256=run.source_sha256,
    )
