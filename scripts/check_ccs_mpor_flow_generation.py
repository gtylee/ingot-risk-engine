"""Opt-in differential: source-generated MPOR coupon/principal flow depths."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from ingot.adapters.exposure_calendar_guard import exposure_calendar_preflight
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.scenario_inputs.exposure_swap_mark_run import build_calibrated_swap_marks
from ingot.adapters.scenario_inputs.exposure_swap_path_marks import source_bound_ccs_path_bindings
from ingot.adapters.scenario_inputs.exposure_swap_portfolio import compile_exposure_swap_portfolio
from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker
from ingot.ore_definitions.simulation_artifacts import read_ore_npv_cube
from ingot.scenario_pricing.ccs_lgm import _flows
from ingot.scenario_pricing.ccs_lgm_cashflows import CcsPathCashflows
from ingot.scenario_pricing.lgm_swap_paths import (
    _evaluate_forward, build_lgm_swap_path_bindings, local_swap_coupon_amount,
)
from ingot.scenario_pricing.lgm_swap_terms import (
    ResolvedForwardSource, _backfill_sources, iter_resolved_swap_terms,
)


def flow_row(dates, payment):
    """Positive future row of (valuation, next valuation], or no stored flow."""
    row = bisect_left(dates, payment) - 1
    return row if 1 <= row < len(dates) - 1 else None


def generate_flow_depths(source: Path):
    """Source-only diagnostic for the classic, unpaired, single default grid."""
    with _isolated_cli_calendar_worker(), exposure_calendar_preflight(source, "exposure_ccs_original"):
        assembly = assemble_exposure_market(source)
        simulation = ET.parse(assembly.simulation_source.path).getroot().find("Parameters")
        if (simulation is None or simulation.find("CloseOutLag") is not None
                or simulation.findtext("MporMode", "ActualDate") != "ActualDate"):
            raise ValueError("diagnostic requires ActualDate without a paired closeout grid")
        book = compile_exposure_swap_portfolio(assembly)
        run, _, _, default_cube = build_calibrated_swap_marks(assembly, book)
        market = run.pricing_market
        dates = market.paths.grid.calendar_dates
        samples = len(market.paths.path_ids)
        grouped = defaultdict(lambda: np.zeros(samples))
        bindings = source_bound_ccs_path_bindings(assembly, run, book.cross_currency)
        evaluator = CcsPathCashflows(bindings)
        rates, fx = evaluator.backfilled_rates(), evaluator.backfilled_fx()
        for contract in bindings.book.contracts:
            for payment, kind, flow in _flows(contract):
                row = flow_row(dates, payment)
                if row is not None:
                    # Swap::build appends principal-exchange legs separately.
                    # Combine opposite reset exchanges within that actual leg
                    # before splitting signs; never net with its coupon leg.
                    key = contract.trade_id, row, flow.leg_no, flow.currency, kind
                    grouped[key] += evaluator.flow_amount(flow, kind, dates[row], rates, fx)
        if book.ordinary is not None:
            src = book.ordinary
            active = tuple(f for f in src.cashflows if f.index is not None and f.pay_date > assembly.asof)
            swap = build_lgm_swap_path_bindings(
                src.cashflows, market,
                ibor_indices={f.index: src.ibor_indices[f.index] for f in active},
                fixing_days_by_leg={(f.trade_id, f.leg_no): src.fixing_days_by_leg[f.trade_id, f.leg_no]
                                    for f in active},
                observed_fixings=src.observed_fixings,
            )
            swap.require_term_only()
            backfill = _backfill_sources(swap.cashflows, swap.index_backfills)
            for term in iter_resolved_swap_terms(
                    swap.cashflows, dates, swap.observed_fixings, swap.index_periods,
                    swap.index_backfills, swap.asof_fixing_treatment, backfill_sources=backfill):
                row, flow = term.row, term.flow
                if row != flow_row(dates, flow.pay_date):
                    continue
                rate = _evaluate_forward(market, term.rate) if isinstance(
                    term.rate, ResolvedForwardSource) else term.rate
                scale = flow.notional * flow.accrual * (-1 if flow.payer else 1)
                key = flow.trade_id, row, flow.leg_no, flow.currency, "coupon"
                grouped[key] += local_swap_coupon_amount(scale, rate, flow.spread, flow.gearing)

        ids = tuple(book.trade_ids)
        index = {trade: i for i, trade in enumerate(ids)}
        values = np.zeros((len(ids), len(dates) - 1, samples, 2))
        for (trade, row, _, currency, _), local in grouped.items():
            converted = market.local_to_reporting(currency, local, dates[row])
            values[index[trade], row - 1, :, 0] += np.maximum(converted, 0.)
            values[index[trade], row - 1, :, 1] += np.minimum(converted, 0.)
        numeraire = market.paths.numeraires[market.measure_currency]
        flows = (values / numeraire[None, 1:, :, None]).astype("float32")
        source_hashes = {**assembly.source_sha256, "simulationFile": assembly.simulation_source.source_sha256}
        currency = assembly.currency_configuration_evidence
        if currency is not None:
            source_hashes["currencyConfiguration"] = currency.source_sha256
        return ids, dates[1:], flows, default_cube, source_hashes


def compare(source: Path, oracle: Path):
    """Compare after independent generation; the reference cannot enter pricing."""
    ids, dates, flows, marks, hashes = generate_flow_depths(source.resolve())
    oracle_digest = sha256(oracle.read_bytes()).hexdigest()
    native = read_ore_npv_cube(oracle)
    if (not native.store_flows or native.depth != 3 or native.uses_double_precision
            or native.dates != dates or native.samples != flows.shape[2] or set(native.ids) != set(ids)):
        raise ValueError("reference must be a matching three-depth float32 native flow cube")
    order = [native.ids.index(trade) for trade in ids]
    expected = native.values[order, :, :, 1:].astype("float32")
    actual_pv = np.asarray(marks.values, dtype="float32").transpose(0, 2, 1)[:, 1:]
    native_pv = native.values[order, :, :, 0].astype("float32")
    differences = np.argwhere(flows != expected)
    if sha256(oracle.read_bytes()).hexdigest() != oracle_digest:
        raise ValueError("reference cube changed during comparison")
    return {
        "native_cube_sha256": oracle_digest, "candidate_source_sha256": hashes,
        "trades": list(ids), "future_dates": len(dates), "paths": native.samples,
        "signed_flow_cells": flows.size, "nonzero_flow_cells": int(np.count_nonzero(flows)),
        "unequal_flow_cells": len(differences), "max_flow_difference": float(np.max(abs(flows - expected))),
        "unequal_default_mark_cells": int(np.count_nonzero(actual_pv != native_pv)),
        "max_default_mark_difference": float(np.max(abs(actual_pv - native_pv))),
        "first_flow_differences": [
            {"trade": ids[i], "valuation_date": dates[j].isoformat(), "path": int(k),
             "depth": int(g + 1), "actual": float(flows[i,j,k,g]), "native": float(expected[i,j,k,g])}
            for i,j,k,g in sorted(differences, key=lambda x: (x[1], x[2], x[0], x[3]))[:8]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("producer_xml", type=Path, help="source-compatible copy with explicit NPV analytic")
    parser.add_argument("native_cube", type=Path, help="independent ORE cube containing flow depths")
    args = parser.parse_args()
    result = compare(args.producer_xml, args.native_cube)
    print(json.dumps(result, indent=2, sort_keys=True))
    return int(result["unequal_flow_cells"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
