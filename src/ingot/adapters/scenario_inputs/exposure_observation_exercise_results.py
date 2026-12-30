"""Assemble exposure result contracts from the represented exercise marks."""
from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

import numpy as np

from ingot.adapters.product_inputs.ore_bermudan_observation_terms import (
    native_wrapper_has_noncontractual_delivery,
)
from ingot.adapters.scenario_inputs.exposure_exercise_credit import resolve_exercise_credit
from ingot.adapters.scenario_inputs.exposure_observation_exercise import ObservationExerciseExposure, _qdate
from ingot.adapters.scenario_inputs.exposure_product_closeout import _mark_cube
from ingot.exposure import (
    CreditInputs, NettingAssignments, aggregate_exposures, aggregate_raw_exposures,
    compute_cva_dva, deflate_marks, numeraire_paths_from_date_path,
)
from ingot.lifecycle.exercise import ExerciseSettlement


def assemble_observation_exercise_result(
    *, run, csa, quantile, marks, exercises, trade_models, flow_map, assignments,
    options, live, all_assignments, counterparties, exclusions, historical_maturities,
    recorded_cash_payments, recorded_physical_payments,
) -> ObservationExerciseExposure:
    """Bind marks to paths, netting, credit, maturity and source lineage."""
    assembly, market = run.assembly, run.calibrated_run.pricing_market
    asof, currency = assembly.asof, market.measure_currency
    dates = market.paths.grid.calendar_dates
    identity = market.paths.identity
    ids = tuple(sorted(assignments))
    raw_cube = _mark_cube(ids, dates, marks, identity)
    assoc = NettingAssignments(ids, tuple(assignments[tid] for tid in ids))
    numeraire = numeraire_paths_from_date_path(dates, market.paths.numeraires[currency],
        clock_id=identity.day_counter, identity=identity)
    raw_profiles = aggregate_raw_exposures(raw_cube, assoc, quantile=quantile)
    deflated = {tid: marks[tid] / market.paths.numeraires[currency] for tid in marks}
    for value in deflated.values(): value.setflags(write=False)
    discounted_cube = deflate_marks(raw_cube, numeraire)
    profile = aggregate_exposures(discounted_cube, assoc, quantile=quantile)
    credit = resolve_exercise_credit(assembly, csa, set(assignments.values()), counterparties, dates)
    credits = {ns: CreditInputs(dates,survival,(1.,)*len(dates),curve.recovery,
        1.,identity.day_counter,curve.source_digest) for ns,(curve,survival) in credit.items()}
    adjustments = {ns:compute_cva_dva(item, credits[ns]) for ns,item in profile.items()}
    stored = replace(discounted_cube, values=np.asarray(discounted_cube.values, dtype=np.float32))
    stored_trade_profiles = aggregate_exposures(stored, NettingAssignments(ids, ids), quantile=quantile)
    stored_net_profiles = aggregate_exposures(stored, assoc, quantile=quantile)
    maturities = dict(historical_maturities)
    for tid in assignments:
        if tid in live:
            maturities[tid] = max(flow.pay_date for flow in flow_map[live[tid]])
        if tid in options:
            item, key, residuals = options[tid]
            if item.terms.settlement == ExerciseSettlement.CASH:
                maturity = item.terms.option_payment_dates[-1]
            else:
                maturity = max(flow.pay_date for residual in residuals for flow in flow_map[residual])
            maturities[tid] = max(maturity, maturities.get(tid, asof), item.premium_date or asof)
    price_selector = assembly.roles["pricing"].selector
    sim_selector = assembly.roles["simulation"].selector
    discount_ref = price_selector.objects["DiscountingCurves"].values.get(currency)
    if discount_ref != sim_selector.objects["DiscountingCurves"].values.get(currency):
        raise ValueError("observation report requires shared pricing/simulation discount curve")
    curve = assembly.available_curves.get(discount_ref)
    if curve is None:
        curve = assembly.ccs_calibration_market.curve_objects.get(discount_ref)
    if curve is None:
        raise ValueError("selected report discount curve was not assembled")
    factors = tuple(float(curve.discount(_qdate(day))) for day in dates)
    complete = tuple(ns for ns in raw_profiles if all(tid in assignments for tid, assigned in all_assignments.items() if assigned == ns))
    hashes = dict(assembly.source_sha256) | dict(run.calibrated_run.generated_paths.source_sha256) | {"csaFile":csa.sha256}
    assembly.assert_sources_unchanged()
    csa.assert_unchanged()
    native_wrapper_noncontractual = tuple(sorted(
        tid for tid,(item,_,_) in options.items()
        if tid in assignments and native_wrapper_has_noncontractual_delivery(item)
    ))
    result = ObservationExerciseExposure(dates, MappingProxyType(marks), MappingProxyType(deflated), MappingProxyType(exercises),
        MappingProxyType(raw_profiles), MappingProxyType(adjustments), complete, MappingProxyType(exclusions),numeraire,MappingProxyType(hashes), MappingProxyType(trade_models),
        assoc, tuple(dict.fromkeys(all_assignments.values())), stored, MappingProxyType(stored_trade_profiles), MappingProxyType(stored_net_profiles),
        MappingProxyType(credits), MappingProxyType(maturities), factors, discount_ref, run, csa,
        native_wrapper_noncontractual_trades=native_wrapper_noncontractual,
        recorded_cash_payments=MappingProxyType(recorded_cash_payments),
        recorded_physical_payments=MappingProxyType(recorded_physical_payments))
    if set(result.source_netting_sets) & csa.active_netting_sets:
        from ingot.adapters.scenario_inputs.exposure_recorded_bermudan_active import apply_recorded_bermudan_active_csa
        result = apply_recorded_bermudan_active_csa(result, quantile=quantile)
    elif assembly.report_request.active_by_name["xva"].parameter("collateralBalancesFile"):
        raise ValueError("opening collateral requires a complete active legal netting set")
    return result
