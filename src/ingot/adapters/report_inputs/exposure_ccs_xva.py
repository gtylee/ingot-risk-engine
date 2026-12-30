"""Source-bound swaps on configured CCS paths and zero-MPOR credit exposure."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql
import numpy as np

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.errors import UnsupportedCcsPaymentControlError, UnsupportedInputError
from ingot.adapters.ccs_payment_controls import read_ccs_payment_controls
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.scenario_inputs.active_csa_mpor_ccs import (
    _source_remuneration_ledger, build_active_csa_mpor_netting_result,
)
from ingot.collateral.active_adjustments import active_collateral_adjustments, active_collateral_increments
from ingot.reports.active_csa_side import render_active_csa_side_reports
from ingot.adapters.report_inputs.exposure_ccs_mpor_producer import build_ccs_mpor_producer_depths
from ingot.adapters.scenario_inputs.exposure_ccs_mpor_flows import gap_cashflows_from_signed_depths
from ingot.exposure.kernels import (
    CreditInputs, NettingAssignments, aggregate_exposures,
)
from ingot.exposure.ore_credit import calculate_ore_static_credit
from ingot.adapters.scenario_inputs.exposure_swap_mark_run import build_calibrated_swap_marks
from ingot.adapters.report_inputs.exposure_local_swap_reports import price_local_exposure_swaps
from ingot.adapters.scenario_inputs.exposure_ccs_diagnostic import price_original_exposure_ccs
from ingot.adapters.report_inputs.exposure_ccs_xva_types import (
    ExposureCCSXvaRun, _RUN_SCOPE,
)
from ingot.adapters.report_inputs.exposure_ccs_xva_source import (
    build_selected_ccs_credit, source_netting_contract,
)
from ingot.adapters.report_inputs.exposure_linear_funding import (
    funding_adjustments, resolve_funding_views,
)
from ingot.adapters.report_inputs.exposure_linear_xva_controls import (
    FUNDING_FIELDS, require_requested_adjustments_computed,
)


def build_original_exposure_ccs_xva(
    ore_xml: Path, *, market: ExposureMarketAssembly | None = None,
    path_batch_size: int | None = None,
    scenario_backend: str = "numpy",
) -> ExposureCCSXvaRun:
    """Run the original configured CCS sample/path grid through generic XVA kernels.

    This bounded route accepts inactive CSAs and scoped active
    Symmetric stored-default-cube CSA profiles. It returns a diagnostic,
    not a claim of native report or full ORE path numerical parity. Path
    batching bounds the pricing slab (not the fully materialized outputs),
    preserves the full source simulation, and aggregates all samples together.
    ``path_batch_size`` is an optional execution-only override of the adaptive
    default; it never changes the configured sample count or path IDs.
    """
    assembly = market or assemble_exposure_market(Path(ore_xml))
    if assembly.entrypoint != Path(ore_xml).resolve():
        raise UnsupportedInputError("CCS market assembly differs from source entrypoint")
    assembly.assert_sources_unchanged()
    source = source_netting_contract(assembly)
    book, xva_params = source.book, source.params
    payments = read_ccs_payment_controls(assembly.report_request)
    include_payment_date = payments.exposure_include_payment_date
    if include_payment_date and (scenario_backend != "numpy" or source.active_terms):
        raise UnsupportedCcsPaymentControlError(
            "CCS simulation payment-date inclusion requires NumPy and inactive CSA")
    if scenario_backend == "torch-cpu" and source.active_terms:
        raise UnsupportedInputError("Torch source swap route supports inactive CSA only")
    market_run, raw_marks, raw_cube, stored = build_calibrated_swap_marks(
        assembly, book, path_batch_size=path_batch_size, scenario_backend=scenario_backend,
        include_payment_date=include_payment_date)
    if raw_cube.currency != xva_params["baseCurrency"]:
        raise UnsupportedInputError("CCS XVA reporting currency differs from configured model measure")
    deterministic = price_original_exposure_ccs(
        assembly.entrypoint, market=assembly, book=book.cross_currency,
        include_asof_principal=payments.ordinary_include_payment_date)
    local_reports = price_local_exposure_swaps(assembly, book.ordinary)
    ordinary_t0_npvs = {**deterministic.npv_base, **{r.trade_id: r.npv_base for r in local_reports.npv}}
    if set(ordinary_t0_npvs) != set(raw_cube.trade_ids):
        raise UnsupportedInputError("CCS deterministic and pathwise time-zero trades differ")
    cube_t0_npvs = {
        trade: float(raw_cube.marks[index][0][0])
        for index, trade in enumerate(raw_cube.trade_ids)
    }
    max_t0_difference = max(
        abs(ordinary_t0_npvs[trade] - cube_t0_npvs[trade])
        for trade in raw_cube.trade_ids
    )
    assignments = NettingAssignments(book.trade_ids, tuple(book.bindings[t][1] for t in book.trade_ids))
    quantile = float(xva_params.get("quantile", "0.95"))
    net_profiles = aggregate_exposures(stored, assignments, quantile=quantile)
    trade_profiles = aggregate_exposures(stored, NettingAssignments(book.trade_ids, book.trade_ids),
                                         quantile=quantile)
    credit_dates = raw_cube.dates
    obligors = set(source.counterparty_by_netting_set.values())
    own_obligor = xva_params.get("dvaName", "")
    if own_obligor:
        obligors.add(own_obligor)
    # ORE PostProcess uses the simulation market for default and recovery.
    # Do not conflate that with the separately shared report/funding curves.
    survival, recoveries, credit_refs, credit_provenance = build_selected_ccs_credit(
        assembly, tuple(sorted(obligors)), credit_dates, market_role="simulation")
    credit_by_netting = {
        net: CreditInputs(credit_dates, survival[credit_refs[cp]],
                          survival[credit_refs[own_obligor]] if own_obligor else (1.0,) * len(credit_dates),
                          recoveries[credit_refs[cp]], recoveries[credit_refs[own_obligor]] if own_obligor else 0.0,
                          raw_cube.clock_id, credit_provenance)
        for net, cp in source.counterparty_by_netting_set.items()
    }
    sim = assembly.report_request.active_by_name.get("simulation")
    flow_flag = sim.parameter("storeFlows", "N") if sim is not None else "N"
    if flow_flag not in {"Y", "N"}:
        raise UnsupportedInputError("unsupported ordinary CCS MPOR flow storage flag")
    if flow_flag == "N" and xva_params.get("mporCashFlowMode", "BothPay") != "BothPay":
        raise UnsupportedInputError("ordinary CCS MPOR cashflow modes require storeFlows=Y")
    flow_depths = (build_ccs_mpor_producer_depths(assembly, source, market_run, stored)
                   if flow_flag == "Y" else None)
    gap = (gap_cashflows_from_signed_depths(flow_depths.bind(stored)[:, :, 1:, :],
                                          xva_params.get("mporCashFlowMode", "BothPay"))
           if flow_depths is not None else None)
    mpor_side_reports = {}
    active_exposures = {}
    native_credit = {}
    collateral_adjustments = {}
    history = load_exposure_fixings(assembly) if source.active_terms else {}
    for net, terms in source.active_terms.items():
        ledger = _source_remuneration_ledger(market_run.pricing_market, terms,
            historical_fixings=history, asof=assembly.asof,
            source_hashes=tuple(sorted(assembly.source_sha256.items())))
        maturity = max(book.maturities[t] for t in book.trade_ids if book.bindings[t][1] == net)
        result = build_active_csa_mpor_netting_result(stored, assignments, terms, ledger,
            credit_by_netting[net], maturity=maturity, quantile=quantile,
            calculation_type=xva_params["calculationType"], gap_cashflows=gap, native_credit=True)
        active = active_exposures[net] = result.exposure
        assert result.native_credit is not None
        native_credit[net] = result.native_credit
        numeraires = market_run.generated_paths.scenarios.numeraires[raw_cube.currency].T
        if flow_depths is None:
            collateral_adjustments[net] = active_collateral_adjustments(
                active, terms, ledger, numeraires)
        else:
            increments = active_collateral_increments(active, terms, ledger, numeraires)
            collateral_adjustments[net], companion = render_active_csa_side_reports(
                net, stored.dates, active.expected_collateral[1:], *increments)
            mpor_side_reports.update(companion)
        net_profiles[net] = active.profiles
    native_credit.update({net: calculate_ore_static_credit(profile, credit_by_netting[net])
                          for net, profile in net_profiles.items() if net not in native_credit})
    maturities = {net: max(book.maturities[t] for t in book.trade_ids if book.bindings[t][1] == net)
                  for net in net_profiles}
    assembly.assert_sources_unchanged()
    if sha256(source.path.read_bytes()).hexdigest() != source.sha256:
        raise UnsupportedInputError("CCS netting source changed during the run")
    source_hashes = dict(assembly.source_sha256)
    source_hashes["nettingFile"] = source.sha256
    source_hashes["creditSelection"] = credit_provenance
    requested = tuple(name.upper() for name, enabled in (
        ("cva", xva_params.get("cva") == "Y"),
        ("dva", xva_params.get("dva") == "Y"),
        ("fva", xva_params.get("fva") == "Y"),
    ) if enabled)
    views = resolve_funding_views(assembly, params=xva_params,
                                  identity=market_run.generated_paths.scenarios.identity,
                                  dates=raw_cube.dates)
    numeraires = market_run.generated_paths.scenarios.numeraires[raw_cube.currency].T
    def funding(signed_marks, net):
        cp = source.counterparty_by_netting_set[net]
        return funding_adjustments(
            views=views, identity=market_run.generated_paths.scenarios.identity,
            dates=raw_cube.dates, signed_marks=signed_marks, numeraires=numeraires,
            counterparty_survival=survival[credit_refs[cp]],
            own_survival=survival[credit_refs[own_obligor]] if own_obligor else (1.0,) * len(credit_dates))

    funding_by_net = {}
    for net in net_profiles:
        members = [i for i, label in enumerate(assignments.netting_sets) if label == net]
        if net in active_exposures:
            exposure = np.asarray(active_exposures[net].stored_exposure, dtype=float).T
            net_marks = np.concatenate((np.zeros((len(raw_cube.path_ids), 1)),
                                        exposure * numeraires[:, 1:]), axis=1)
        else:
            net_marks = np.sum(np.asarray([raw_cube.marks[i] for i in members]), axis=0)
        funding_by_net[net] = funding(net_marks, net)
    funding_by_trade = {
        trade: funding(np.asarray(raw_cube.marks[index]), assignments.netting_sets[index])
        for index, trade in enumerate(raw_cube.trade_ids)
    }
    computed = ("CVA", *(('DVA',) if own_obligor else ()), *(FUNDING_FIELDS if views is not None else ()))
    require_requested_adjustments_computed(requested, computed)
    base = raw_cube.currency
    pricing_role, simulation_role = assembly.roles["pricing"], assembly.roles["simulation"]
    price_reference = pricing_role.selector.objects["DiscountingCurves"].values.get(base)
    simulation_reference = simulation_role.selector.objects["DiscountingCurves"].values.get(base)
    base_curve = pricing_role.discount_curves.get(base)
    if not price_reference or price_reference != simulation_reference or base_curve is None:
        raise UnsupportedInputError(
            "CCS exposure reporting requires one shared configured base-currency pricing/simulation discount role")
    if base_curve.referenceDate() != ql.Date(assembly.asof.day, assembly.asof.month, assembly.asof.year):
        raise UnsupportedInputError("selected CCS report discount curve has the wrong reference date")
    discount_factors = tuple(
        float(base_curve.discount(ql.Date(day.day, day.month, day.year),
                                  bool(base_curve.allowsExtrapolation())))
        for day in raw_cube.dates
    )
    return ExposureCCSXvaRun(
        entrypoint=assembly.entrypoint,
        market_run=market_run,
        trade_book=book,
        ordinary_pricing_t0_npv_base=ordinary_t0_npvs,
        scenario_market_cube_t0_npv_base=cube_t0_npvs,
        max_t0_ordinary_vs_cube_base=max_t0_difference,
        raw_marks=raw_marks,
        raw_cube=raw_cube,
        discounted_cube=stored,
        profiles_by_netting_set=net_profiles,
        profiles_by_trade=trade_profiles,
        assignments=assignments,
        credit_by_netting_set=credit_by_netting,
        native_credit_by_netting_set=native_credit,
        counterparty_by_netting_set=source.counterparty_by_netting_set,
        netting_maturities=maturities,
        base_currency_discount_factors=discount_factors,
        base_currency_discount_reference=price_reference,
        source_sha256=tuple(sorted(source_hashes.items())),
        credit_provenance=credit_provenance,
        requested_adjustments=requested,
        active_exposure_by_netting_set=active_exposures,
        active_collateral_adjustments_by_netting_set=collateral_adjustments,
        computed_adjustments=computed,
        mpor_flow_depths=flow_depths,
        mpor_collateral_side_reports=mpor_side_reports,
        funding_by_netting_set=funding_by_net,
        funding_by_trade=funding_by_trade,
    )


__all__ = [
    "ExposureCCSXvaRun", "build_original_exposure_ccs_xva",
]
