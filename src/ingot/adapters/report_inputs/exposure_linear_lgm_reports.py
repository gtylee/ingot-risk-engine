"""Bind original linear LGM exposure inputs to the shared native report schema."""
from __future__ import annotations

from collections import defaultdict
from typing import Mapping

from ingot.adapters.report_inputs.exposure_linear_lgm_xva import ExposureLinearLgmXvaRun
from ingot.adapters.report_inputs.exposure_linear_xva_controls import require_requested_adjustments_computed
from ingot.reports.native_exposure_xva import (
    NativeInactiveCsaXvaReportInputs, render_native_inactive_csa_xva_reports,
)


def render_original_exposure_linear_lgm_reports(run: ExposureLinearLgmXvaRun) -> Mapping[str, str]:
    """Render the native static-credit and named-funding reports."""
    if not isinstance(run, ExposureLinearLgmXvaRun):
        raise TypeError("resolved original linear LGM XVA run is required")
    require_requested_adjustments_computed(run.requested_adjustments,run.computed_adjustments)
    trade_to_net = dict(zip(run.assignments.trade_ids, run.assignments.netting_sets))
    by_net = defaultdict(list)
    for trade, maturity in run.maturity_by_trade.items():
        by_net[trade_to_net[trade]].append(maturity)
    funding_fields = set(run.computed_adjustments) - {"CVA", "DVA"}
    native_inputs = NativeInactiveCsaXvaReportInputs(
        run.discounted_cube, run.assignments, run.profiles_by_netting_set, run.profiles_by_trade,
        {net: max(maturities) for net, maturities in by_net.items()}, run.maturity_by_trade,
        run.base_currency_discount_factors, run.base_currency_discount_reference,
        run.credit_by_netting_set, run.computed_adjustments,
        {net: {name: values[name] for name in funding_fields}
         for net, values in run.funding_by_netting_set.items()},
        {trade: {name: values[name] for name in funding_fields}
         for trade, values in run.funding_by_trade.items()},
    )
    return render_native_inactive_csa_xva_reports(native_inputs)
