"""Bind typed CCS MPOR inputs to the common exposure and ORE report paths."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import QuantLib as ql

from ingot.adapters.report_inputs.exposure_ccs_mpor_collateral import iter_ccs_mpor_collateral_inputs
from ingot.adapters.report_inputs.exposure_ccs_saved_policy import SavedCcsReplayPolicy
from ingot.adapters.report_inputs.exposure_ccs_xva_source import build_selected_ccs_credit
from ingot.adapters.scenario_inputs.active_csa_mpor_ccs import build_active_csa_mpor_netting_result
from ingot.adapters.scenario_inputs.exposure_ccs_mpor_flows import gap_cashflows_from_signed_depths
from ingot.collateral.active_adjustments import active_collateral_increments
from ingot.errors import UnsupportedInputError
from ingot.exposure.kernels import (
    CreditInputs, DiscountedMarkCube, NettingAssignments, TradeMarkCube, aggregate_exposures,
)
from ingot.ore_definitions.simulation_artifacts import OreAggregationScenarioData
from ingot.exposure.native_paired_closeout import NativeRawCloseoutCube
from ingot.reports.active_csa_side import render_active_csa_side_reports
from ingot.exposure.ore_credit import calculate_ore_static_credit_book
from ingot.reports.native_exposure_xva import (
    NativeInactiveCsaXvaReportInputs, render_native_inactive_csa_xva_reports,
)
from ingot.reports.ore_cube import (
    stream_ore_cube_reports, stream_ore_net_cube_with_collateral, stream_ore_paired_raw_cube,
)
from ingot.reports.ore_request import xva_exposure_profile_flags
from ingot.reports.publication import report_filename


def ccs_report_filename(name: str) -> str:
    if not report_filename(name) or Path(name).name != name:
        raise UnsupportedInputError("CCS XVA cube and report names must be local filenames")
    return name


@dataclass(frozen=True, slots=True)
class CcsMporCubeInputs:
    default: DiscountedMarkCube
    scenarios: OreAggregationScenarioData
    scenario_sha256: str
    flows: np.ndarray | None = None
    raw_closeout: TradeMarkCube | NativeRawCloseoutCube | None = None
    closeout: DiscountedMarkCube | None = None


def bind_paired_closeout(default: DiscountedMarkCube, raw: TradeMarkCube | NativeRawCloseoutCube,
                         scenarios: OreAggregationScenarioData) -> DiscountedMarkCube:
    """Deflate stored raw float32 closeouts with same-row default numeraires."""
    if (raw.dates != default.dates or raw.identity != default.identity
            or raw.trade_ids != default.trade_ids or raw.clock_id != default.clock_id
            or raw.currency != default.currency or raw.path_ids != default.path_ids
            or scenarios.dim_dates != len(default.dates) - 1
            or scenarios.dim_samples != len(default.path_ids)
            or (2, "") not in scenarios.keys):
        raise UnsupportedInputError("paired CCS raw and default scenario coordinates differ")
    numeraires = scenarios.values[:, :, scenarios.keys.index((2, ""))]
    if not np.all(np.isfinite(numeraires) & (numeraires > 0)):
        raise UnsupportedInputError("paired CCS default numeraires must be finite and positive")
    # Widen native storage before division. Never apply the closeout-date numeraire.
    deflated = raw.marks.array.astype(np.float64, copy=True)
    deflated[:, :, 1:] /= numeraires.T[None, ...]
    return DiscountedMarkCube(raw.trade_ids, raw.dates, deflated, raw.currency, raw.clock_id,
                              raw.path_ids, raw.identity)


def _netting_gap_cashflows(flows, assignments: NettingAssignments, label: str,
                           policy: SavedCcsReplayPolicy):
    """Select signed flow depths by legal set before applying the payment mode."""
    if not policy.applies_gap_flows or policy.payment == "BothPay":
        return None
    members = [i for i, netting in enumerate(assignments.netting_sets) if netting == label]
    if not members:
        raise UnsupportedInputError("CCS MPOR cashflows require an assigned netting set")
    selected = flows
    if selected is not None and len(members) != len(assignments.netting_sets):
        selected = selected[members[0]:members[0]+1] if len(members) == 1 else selected[members]
    return gap_cashflows_from_signed_depths(selected, policy.payment)


def _inactive_gap_marks(cube: DiscountedMarkCube, assignments: NettingAssignments,
                        label: str, gap: np.ndarray) -> DiscountedMarkCube:
    """Inactive paired exposure uses default marks plus that legal net's gap."""
    members = [i for i, netting in enumerate(assignments.netting_sets) if netting == label]
    values = (cube.values.array[members[0]].astype(np.float64, copy=True) if len(members) == 1
              else np.sum(cube.values.array[members], axis=0, dtype=np.float64))
    if gap.shape != values[:, 1:].T.shape:
        raise UnsupportedInputError("inactive net gap does not match the source cube axes")
    values[:, 1:] += gap.T
    return DiscountedMarkCube((label,), cube.dates, values[None, ...], cube.currency,
                              cube.clock_id, cube.path_ids, cube.identity)


def render_ccs_mpor_reports(assembly, contract, inputs: CcsMporCubeInputs,
                            policy: SavedCcsReplayPolicy):
    params = contract.params
    cube, scenarios, flows = inputs.default, inputs.scenarios, inputs.flows
    book = contract.book
    assignments = NettingAssignments(cube.trade_ids, tuple(book.bindings[t][1] for t in cube.trade_ids))
    quantile = float(params.get("quantile", "0.95"))
    # Active CSA profiles come from collateralised closeout, not unsecured marks.
    inactive = tuple(label for label in dict.fromkeys(assignments.netting_sets)
                     if label not in contract.active_terms)
    net, inactive_future, ordinary_inactive = {}, {}, []
    for label in inactive:
        gap = _netting_gap_cashflows(flows, assignments, label, policy) if contract.active_terms else None
        if gap is None:
            ordinary_inactive.append(label)
            continue
        marks = _inactive_gap_marks(cube, assignments, label, gap)
        net[label] = aggregate_exposures(marks, NettingAssignments((label,), (label,)),
                                         quantile=quantile)[label]
        if params.get("netCubeOutputFile"):
            inactive_future[label] = marks.values.array[0, :, 1:].T
    if ordinary_inactive:
        net.update(aggregate_exposures(cube, assignments, quantile=quantile,
                                       netting_sets=tuple(ordinary_inactive)))
    trade = aggregate_exposures(cube, NettingAssignments(cube.trade_ids, cube.trade_ids), quantile=quantile)
    own = params.get("dvaName")
    names = set(contract.counterparty_by_netting_set.values())
    if own:
        names.add(own)
    dates = cube.dates
    s, rr, refs, provenance = build_selected_ccs_credit(
        assembly, tuple(sorted(names)), dates, market_role="simulation")
    credit = {
        name: CreditInputs(dates, s[refs[cp]], s[refs[own]] if own else (1.0,) * len(dates),
                           rr[refs[cp]], rr[refs[own]] if own else 0.0, cube.clock_id, provenance)
        for name, cp in contract.counterparty_by_netting_set.items()
    }
    discount = assembly.roles["pricing"]
    currency = cube.currency
    ref = discount.selector.objects["DiscountingCurves"].values.get(currency)
    sim_ref = assembly.roles["simulation"].selector.objects["DiscountingCurves"].values.get(currency)
    curve = discount.discount_curves.get(currency)
    if not ref or ref != sim_ref or curve is None:
        raise UnsupportedInputError("CCS XVA requires one shared reporting-currency discount role")
    dfs = tuple(float(curve.discount(ql.Date(d.day, d.month, d.year),
                                     bool(curve.allowsExtrapolation()))) for d in dates)
    maturities = book.maturities
    net_maturities = {}
    for trade_id, label in zip(assignments.trade_ids, assignments.netting_sets, strict=True):
        maturity = maturities[trade_id]
        net_maturities[label] = max(net_maturities.get(label, maturity), maturity)
    active, collateral, side_reports, native_credit = {}, {}, {}, {}
    for label, terms, ledger, numeraires in iter_ccs_mpor_collateral_inputs(
            assembly, cube, scenarios, contract.active_terms, inputs.scenario_sha256):
        assert policy.calculation_type is not None
        gap = _netting_gap_cashflows(flows, assignments, label, policy)
        result = build_active_csa_mpor_netting_result(
            cube, assignments, terms, ledger, credit[label], maturity=net_maturities[label],
            quantile=quantile, calculation_type=policy.calculation_type,
            closeout_cube=inputs.closeout, gap_cashflows=gap, native_credit=True,
            opening_vm=(contract.opening_balances[label].vm if label in contract.opening_balances else None),
            opening_im=(contract.opening_balances[label].initial_margin
                        if label in contract.opening_balances else 0.0),
        )
        exposure = active[label] = result.exposure
        assert result.native_credit is not None
        native_credit[label] = result.native_credit
        net[label] = exposure.profiles
        increments = active_collateral_increments(exposure, terms, ledger, numeraires)
        collateral[label], companion = render_active_csa_side_reports(
            label, dates, exposure.expected_collateral[1:], *increments, native_ties=inputs.closeout is not None)
        side_reports.update(companion)
    if active:
        zero = (0.0,) * (len(dates) - 1)
        for label in inactive:
            # An explicitly inactive agreement has no future VM or collateral
            # adjustments, even if other agreements in the run are active.
            collateral[label], companion = render_active_csa_side_reports(
                label, dates, zero, zero, zero, native_ties=inputs.closeout is not None)
            side_reports.update(companion)
    adjustments = ("CVA", *(("DVA",) if own else ()), *(("COLVA", "CollateralFloor") if active else ()))
    report_inputs = NativeInactiveCsaXvaReportInputs(
        discounted_cube=cube, assignments=assignments,
        credit_book=calculate_ore_static_credit_book(
            cube, assignments, net, trade, credit, netting_credit=native_credit),
        netting_maturities=net_maturities, trade_maturities=maturities,
        discount_factors=dfs, discount_reference=ref, active_adjustments=adjustments,
        expected_collateral_by_netting_set={key: exp.expected_collateral for key, exp in active.items()},
        computed_adjustments_by_netting_set=collateral,
    )
    net_profiles, trade_profiles = xva_exposure_profile_flags(params)
    reports = dict(render_native_inactive_csa_xva_reports(
        report_inputs, netting_profiles=net_profiles, trade_profiles=trade_profiles))
    if net_profiles:
        reports.update(side_reports)
    want_raw = bool(params.get("rawCubeOutputFile"))
    want_net = bool(params.get("netCubeOutputFile"))
    generic_raw = want_raw and inputs.raw_closeout is None
    generic_net = want_net and not active
    raw = netted = None
    if generic_raw or generic_net:
        raw, netted = stream_ore_cube_reports(
            cube, assignments, native_ties=True, canonical_display_zero=True,
            future_cashflow_depths=flows if generic_raw else None,
            raw_requested=generic_raw, net_requested=generic_net)
    if inputs.raw_closeout is not None and want_raw:
        raw = stream_ore_paired_raw_cube(
            cube, inputs.raw_closeout, assignments, native_ties=True, future_cashflow_depths=flows)
    if active and want_net:
        netted = stream_ore_net_cube_with_collateral(
            cube, assignments, active, native_ties=True, inactive_future=inactive_future)
    for param, report in (("rawCubeOutputFile", raw), ("netCubeOutputFile", netted)):
        if params.get(param):
            name = ccs_report_filename(params[param])
            if name.casefold() in {n.casefold() for n in reports}:
                raise UnsupportedInputError("CCS XVA report filenames collide")
            reports[name] = report
    return reports
