"""Bind original linear LGM exposure inputs to the shared native report schema."""
from __future__ import annotations

from typing import Mapping

from ingot.adapters.report_inputs.exposure_linear_lgm_xva import ExposureLinearLgmXvaRun
from ingot.adapters.report_inputs.exposure_linear_xva_controls import (
    read_allocation_controls, require_requested_adjustments_computed,
)
from ingot.reports.active_csa_side import render_active_csa_side_reports
from ingot.reports.active_exposure_xva import render_active_csa_diagnostic_reports
from ingot.exposure.ore_credit import calculate_ore_static_credit_book
from ingot.reports.native_exposure_xva import (
    NativeInactiveCsaXvaReportInputs, render_native_inactive_csa_xva_reports,
)


def render_original_exposure_linear_lgm_reports(run: ExposureLinearLgmXvaRun) -> Mapping[str, str]:
    """Render the native static-credit and named-funding reports."""
    if not isinstance(run, ExposureLinearLgmXvaRun):
        raise TypeError("resolved original linear LGM XVA run is required")
    require_requested_adjustments_computed(run.requested_adjustments,run.computed_adjustments)
    funding_fields = set(run.computed_adjustments) - {"CVA", "DVA"}
    report_adjustments = tuple(run.computed_adjustments)
    net_adjustments = {net: {name: values[name] for name in funding_fields}
                       for net, values in run.funding_by_netting_set.items()}
    trade_adjustments = {trade: {name: values[name] for name in funding_fields}
                         for trade, values in run.funding_by_trade.items()}
    if run.active_exposure_by_netting_set:
        report_adjustments = (*report_adjustments, "COLVA", "CollateralFloor")
        for net in run.profiles_by_netting_set:
            net_adjustments.setdefault(net, {}).update(
                run.active_collateral_adjustments_by_netting_set.get(
                    net, {"COLVA": 0.0, "CollateralFloor": 0.0}))
    allocation_method, allocation_limit = read_allocation_controls(run.source.assembly.entrypoint)
    credit_book = calculate_ore_static_credit_book(
        run.discounted_cube, run.assignments, run.profiles_by_netting_set, run.profiles_by_trade,
        run.credit_by_netting_set, double_precision=run.double_precision_cubes,
        allocation_method=allocation_method, marginal_limit=allocation_limit,
        active_exposure_by_netting_set=run.active_exposure_by_netting_set,
    )
    native_inputs = NativeInactiveCsaXvaReportInputs(
        run.discounted_cube, run.assignments, credit_book,
        run.netting_maturities, run.maturity_by_trade,
        run.base_currency_discount_factors, run.base_currency_discount_reference,
        report_adjustments,
        net_adjustments, trade_adjustments,
        {net: active.expected_collateral
         for net, active in run.active_exposure_by_netting_set.items()},
        allocation_method=allocation_method,
    )
    return render_native_inactive_csa_xva_reports(native_inputs)


def render_active_linear_csa_diagnostic_reports(run: ExposureLinearLgmXvaRun) -> Mapping[str, str]:
    """Bind the common active-CSA ledger results to diagnostic reports."""
    if not isinstance(run, ExposureLinearLgmXvaRun) or not run.active_exposure_by_netting_set:
        raise ValueError("source-bound active linear CSA exposure required")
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



def render_linear_collateral_companions(run: ExposureLinearLgmXvaRun, *, cva_sensitivity_active: bool):
    """Render the default-date collateral ledger and respect the CVA request."""
    dates = run.discounted_cube.dates
    zero_intervals = (0.0,) * (len(dates) - 1)
    reports = {}
    for net in sorted(run.profiles_by_netting_set):
        active = run.active_exposure_by_netting_set.get(net)
        expected = active.expected_collateral[1:] if active is not None else zero_intervals
        increments = run.active_collateral_increments_by_netting_set.get(net, (zero_intervals, zero_intervals))
        _, companion = render_active_csa_side_reports(net, dates, expected, *increments)
        if cva_sensitivity_active:
            del companion[f"cva_sensitivity_nettingset_{net}.csv"]
        reports.update(companion)
    return reports
