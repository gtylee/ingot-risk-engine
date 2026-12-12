"""Publish explicit scoped observation-exercise reports without claiming a complete gate."""
from __future__ import annotations

import csv
from io import StringIO
import json
from types import MappingProxyType
from typing import Mapping

from ingot.adapters.scenario_inputs.exposure_observation_exercise import ObservationExerciseExposure
from ingot.reports.native_exposure_xva import (
    NativeInactiveCsaXvaReportInputs, render_native_inactive_csa_xva_reports,
)
from ingot.reports.ore_cube import render_ore_cube_reports


def _filter_rows(value: str, keep) -> str:
    source = csv.reader(StringIO(value))
    result = StringIO(newline="")
    writer = csv.writer(result, lineterminator="\n")
    writer.writerow(next(source))
    writer.writerows(row for row in source if keep(row))
    return result.getvalue()


def render_observation_exercise_scoped_reports(run: ObservationExerciseExposure) -> Mapping[str, str]:
    """Produce native-schema trade reports and complete netting sets only.

    Every filename is visibly scoped even if an individual report contains all
    rows for a supported trade. Never publish incomplete netting totals as
    native full-portfolio results or represent a missing trade as zero.
    """
    if not isinstance(run, ObservationExerciseExposure):
        raise TypeError("source-resolved observation exercise result is required")
    trade_to_net = dict(zip(run.assignments.trade_ids, run.assignments.netting_sets, strict=True))
    net_maturities = {
        net: max(run.maturity_by_trade[tid] for tid, name in trade_to_net.items() if name == net)
        for net in set(trade_to_net.values())}
    complete = set(run.complete_netting_sets)
    native = render_native_inactive_csa_xva_reports(NativeInactiveCsaXvaReportInputs(
        run.stored_discounted_cube, run.assignments, run.profiles_by_netting_set,
        run.profiles_by_trade, net_maturities, run.maturity_by_trade,
        run.discount_factors, run.discount_reference, run.credit_by_netting_set))
    output = {
        name.removesuffix(".csv") + "_observation_scoped.csv": value
        for name, value in native.items()
        if name.startswith("exposure_trade_") or
        (name.startswith("exposure_nettingset_") and
         name.removeprefix("exposure_nettingset_").removesuffix(".csv") in complete)
    }
    output["xva_observation_scoped.csv"] = _filter_rows(
        native["xva.csv"], lambda row: row[0] or row[1] in complete)
    raw, net = render_ore_cube_reports(run.stored_discounted_cube, run.assignments)
    output["rawcube_observation_scoped.csv"] = raw
    output["netcube_observation_scoped.csv"] = _filter_rows(net, lambda row: row[0] in complete)
    output["observation_exercise_coverage.json"] = json.dumps({
        "scope": run.scope,
        "complete_portfolio": not run.excluded,
        "coverage_meaning": "priced source coverage, not independent numerical acceptance",
        "strict_parity_claim": False,
        "trade_specific_coterminal_models": sorted(run.option_calibrations),
        "included_trades": sorted(trade_to_net),
        "excluded_trades": dict(run.excluded),
        "complete_netting_sets": sorted(complete),
        "omitted_incomplete_netting_sets": sorted(set(run.source_netting_sets) - complete),
        "computed_adjustments": ["CVA"],
        "recorded_cash_exercise_trades": sorted(run.recorded_cash_payments),
        "cash_settlement_policy": "ex-payment observation marks; no intervening payment ledger",
        "native_wrapper_noncontractual_trades": run.native_wrapper_noncontractual_trades,
        "native_wrapper_exercise_counts": {
            tid: {"by_notice": {
                day.isoformat(): run.exercises[tid].exercise_event_by_path.count(i)
                for i,day in enumerate(run.exercises[tid].notice_dates)},
                "not_exercised": run.exercises[tid].exercise_event_by_path.count(-1)}
            for tid in run.native_wrapper_noncontractual_trades
        },
        "native_wrapper_delivery_note": (
            "Native observation compatibility only: option continuation includes source broken-coupon "
            "proration and dated fees. Native OptionWrapper then retains a whole-coupon residual swap "
            "without the conditional fee ledger. This is not the distinct contractual-date economic ledger."
            if run.native_wrapper_noncontractual_trades else None),
        "source_sha256": dict(run.source_sha256),
    }, indent=2, sort_keys=True) + "\n"
    return MappingProxyType(output)
