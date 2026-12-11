"""Scenario-identified adapters from raw exposure marks into collateral paths.

The boundary nets one named set only after checking trade order, dates, currency,
clock, path order and full identity. Numeraire-deflated marks are rejected.
"""
from __future__ import annotations

from dataclasses import replace

from ingot.exposure.kernels import DiscountedMarkCube, NettingAssignments, TradeMarkCube
from ingot.scenario_identity import ScenarioIdentity

from .closeout import collateral_history_and_closeout_paths, collateralized_closeout_paths
from .margin import collateral_paths
from .types import (CsaTerms, MarginEventSchedule, CloseoutSchedule, GapCashflowPaths,
                    CollateralStatePaths, CollateralizedCloseoutPaths)
from .remuneration import PathwiseFixingLedger


def _raw_netting_values(marks: TradeMarkCube, assignments: NettingAssignments,
                        netting_set: str, schedule: MarginEventSchedule,
                        terms: CsaTerms, expected_identity: ScenarioIdentity):
    if isinstance(marks, DiscountedMarkCube):
        raise TypeError("collateral requires raw TradeMarkCube marks; deflated marks are unsupported")
    if not isinstance(marks, TradeMarkCube):
        raise TypeError("collateral adapter requires a raw TradeMarkCube")
    if not isinstance(expected_identity, ScenarioIdentity) or marks.identity != expected_identity:
        raise ValueError("raw marks must match the expected scenario run, measure, clock and path identity")
    if marks.identity.path_ids != marks.path_ids:
        raise ValueError("raw mark path ordering must match scenario identity")
    if marks.currency.upper() != terms.currency.upper():
        raise ValueError("raw mark and CSA currencies must match")
    if marks.currency.upper() != expected_identity.measure_currency:
        raise ValueError("raw mark currency must match scenario measure currency for same-currency collateral")
    if marks.clock_id != expected_identity.day_counter:
        raise ValueError("raw mark clock must match scenario identity")
    if schedule.dates[0] != expected_identity.clock_reference_date:
        raise ValueError("margin grid start must match scenario clock reference date")
    if marks.dates != schedule.dates:
        raise ValueError("raw mark and margin date grids must match exactly")
    if assignments.trade_ids != marks.trade_ids:
        raise ValueError("netting assignments must match raw mark trade order exactly")
    if not netting_set:
        raise ValueError("netting_set is required")
    selected = tuple(i for i, name in enumerate(assignments.netting_sets) if name == netting_set)
    if not selected:
        raise ValueError(f"netting set {netting_set!r} has no assigned raw marks")
    npaths = len(marks.path_ids)
    values = tuple(marks.marks.row(i) for i in selected)
    return tuple(tuple(sum(float(row[p, d]) for row in values)
                       for p in range(npaths)) for d in range(len(marks.dates)))


def collateral_paths_from_raw_marks(
    marks: TradeMarkCube,
    assignments: NettingAssignments,
    netting_set: str,
    schedule: MarginEventSchedule,
    terms: CsaTerms,
    *,
    expected_identity: ScenarioIdentity,
    initial_vm: float = 0.0,
    remuneration_fixings: PathwiseFixingLedger | None = None,
) -> CollateralStatePaths:
    """Aggregate one netting set of identified raw trade marks, then run VM."""
    values = _raw_netting_values(marks, assignments, netting_set, schedule, terms, expected_identity)
    if remuneration_fixings is not None and (
            not isinstance(remuneration_fixings, PathwiseFixingLedger)
            or remuneration_fixings.identity != expected_identity
            or remuneration_fixings.path_ids != marks.path_ids
            or remuneration_fixings.currency != terms.currency):
        raise ValueError("pathwise fixing ledger must match the collateral scenario, paths and currency")
    result = collateral_paths(marks.dates, values, schedule, terms, initial_vm=initial_vm,
                              remuneration_fixings=remuneration_fixings)
    return replace(result, identity=expected_identity)


def collateralized_closeout_from_raw_marks(
    marks: TradeMarkCube,
    assignments: NettingAssignments,
    netting_set: str,
    margin_schedule: MarginEventSchedule,
    closeout_schedule: CloseoutSchedule,
    gap_cashflows: GapCashflowPaths,
    terms: CsaTerms,
    *,
    expected_identity: ScenarioIdentity,
    initial_vm: float = 0.0,
    remuneration_fixings: PathwiseFixingLedger | None = None,
) -> CollateralizedCloseoutPaths:
    """Net one set of raw marks, validate its gap inputs, then run closeout.

    The returned closeout remains raw. Pass it with exact ``NumerairePaths``
    and default-date probability increments to ``exposure.closeout`` for the
    separate closeout-date deflation type; neither output is accepted directly
    by ``compute_cva_dva`` or integrated there.
    """
    values = _raw_netting_values(marks, assignments, netting_set, margin_schedule,
                                 terms, expected_identity)
    result = collateralized_closeout_paths(marks.dates, values, margin_schedule,
                                            closeout_schedule, terms, gap_cashflows=gap_cashflows,
                                            identity=expected_identity, netting_set=netting_set,
                                            initial_vm=initial_vm,
                                            remuneration_fixings=remuneration_fixings)
    return replace(result, identity=expected_identity)


def collateral_history_and_closeout_from_raw_marks(
    marks: TradeMarkCube, assignments: NettingAssignments, netting_set: str,
    margin_schedule: MarginEventSchedule, closeout_schedule: CloseoutSchedule,
    gap_cashflows: GapCashflowPaths, terms: CsaTerms, *,
    expected_identity: ScenarioIdentity, initial_vm: float = 0.0,
    remuneration_fixings: PathwiseFixingLedger | None = None,
) -> tuple[CollateralStatePaths, CollateralizedCloseoutPaths]:
    """Net once and return the full VM history plus paired default snapshots."""
    values = _raw_netting_values(marks, assignments, netting_set,
                                 margin_schedule, terms, expected_identity)
    if remuneration_fixings is not None and (
            not isinstance(remuneration_fixings, PathwiseFixingLedger)
            or remuneration_fixings.identity != expected_identity
            or remuneration_fixings.path_ids != marks.path_ids
            or remuneration_fixings.currency != terms.currency):
        raise ValueError("pathwise fixing ledger must match the collateral scenario, paths and currency")
    return collateral_history_and_closeout_paths(
        marks.dates, values, margin_schedule, closeout_schedule, terms,
        gap_cashflows=gap_cashflows, identity=expected_identity,
        netting_set=netting_set, initial_vm=initial_vm,
        remuneration_fixings=remuneration_fixings)
