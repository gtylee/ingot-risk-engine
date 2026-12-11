"""Exact-date frozen-collateral closeout mechanics on raw mark paths."""
from __future__ import annotations

from ingot.scenario_identity import ScenarioIdentity
from .types import (CsaTerms, MarginEventSchedule, CloseoutSchedule, GapCashflowPaths,
                    CollateralizedCloseoutPaths, _matrix, _validate_identity_currency)
from .margin import _collateral_paths_with_snapshots, _remuneration_factors
from .remuneration import PathwiseFixingLedger


def collateralized_closeout_paths(dates, values, margin_schedule: MarginEventSchedule,
                                  closeout_schedule: CloseoutSchedule, terms: CsaTerms,
                                  *, gap_cashflows: GapCashflowPaths,
                                  identity: ScenarioIdentity,
                                  netting_set: str,
                                  initial_vm: float = 0.0,
                                  remuneration_fixings: PathwiseFixingLedger | None = None
                                  ) -> CollateralizedCloseoutPaths:
    """Compute raw closeout exposure for each alternative default event.

    Earlier calls remain in each scenario; the default-date call is suppressed,
    unsettled transfers are cancelled, and the settled balance accrues to the
    exact closeout date. Per path the raw result is ``V(closeout) +
    gap_cashflows - frozen_collateral``. This function does not deflate or
    integrate CVA/DVA; ``ingot.exposure.closeout`` separately divides by the
    caller-supplied numeraire at this exact closeout date.
    """
    dates = tuple(dates)
    if dates != margin_schedule.dates:
        raise ValueError("value and margin dates must match exactly")
    index = {d: i for i, d in enumerate(dates)}
    if any(d not in index or c not in index for d, c in zip(closeout_schedule.default_dates, closeout_schedule.closeout_dates)):
        raise ValueError("default and closeout dates must lie on the exact value grid")
    matrix = tuple(tuple(row) for row in values)
    vals = _matrix(matrix, len(dates), len(matrix[0]) if matrix else 0, "values")
    _validate_identity_currency(identity, terms.currency)
    if dates[0] != identity.clock_reference_date or len(vals[0]) != len(identity.path_ids):
        raise ValueError("value date/path axes must match scenario identity")
    if not isinstance(gap_cashflows, GapCashflowPaths):
        raise TypeError("typed GapCashflowPaths are required for closeout")
    if gap_cashflows.identity != identity:
        raise ValueError("gap cashflow scenario identity does not match raw value identity")
    if gap_cashflows.netting_set != netting_set:
        raise ValueError("gap cashflow netting set does not match raw value netting set")
    if gap_cashflows.currency.upper() != terms.currency.upper() or gap_cashflows.path_ids != identity.path_ids:
        raise ValueError("gap cashflow currency and path ordering must match collateral identity")
    if remuneration_fixings is not None and (
            not isinstance(remuneration_fixings, PathwiseFixingLedger)
            or remuneration_fixings.identity != identity
            or remuneration_fixings.path_ids != identity.path_ids
            or remuneration_fixings.currency != terms.currency):
        raise ValueError("pathwise fixing ledger must match the collateral scenario, paths and currency")
    if (gap_cashflows.default_dates != closeout_schedule.default_dates
            or gap_cashflows.closeout_dates != closeout_schedule.closeout_dates):
        raise ValueError("gap cashflow axes must exactly match the closeout schedule")
    # Standalone closeout stops the ledger at the last default, so later calls
    # cannot impose settlement-grid requirements irrelevant to any closeout.
    last_default = closeout_schedule.default_dates[-1]
    _, settled_at_default = _collateral_paths_with_snapshots(
        dates, vals, margin_schedule,
        terms, snapshot_dates=closeout_schedule.default_dates,
        frozen_dates=(last_default,), cancel_pending_dates=(last_default,),
        stop_after=last_default, initial_vm=initial_vm,
        remuneration_fixings=remuneration_fixings)
    return _closeout_from_snapshots(
        dates, vals, closeout_schedule, terms, gap_cashflows, identity,
        netting_set, remuneration_fixings, settled_at_default)


def collateral_history_and_closeout_paths(
    dates, values, margin_schedule: MarginEventSchedule,
    closeout_schedule: CloseoutSchedule, terms: CsaTerms, *,
    gap_cashflows: GapCashflowPaths, identity: ScenarioIdentity,
    netting_set: str, initial_vm: float = 0.0,
    remuneration_fixings: PathwiseFixingLedger | None = None,
):
    """Return full VM history and paired default closeout from one recurrence."""
    dates = tuple(dates)
    vals = _matrix(tuple(tuple(row) for row in values), len(dates),
                   len(values[0]) if values else 0, "values")
    if dates != margin_schedule.dates:
        raise ValueError("value and margin dates must match exactly")
    index = {day: i for i, day in enumerate(dates)}
    if any(d not in index or c not in index for d, c in zip(
            closeout_schedule.default_dates, closeout_schedule.closeout_dates)):
        raise ValueError("default and closeout dates must lie on the exact value grid")
    _validate_identity_currency(identity, terms.currency)
    if dates[0] != identity.clock_reference_date or len(vals[0]) != len(identity.path_ids):
        raise ValueError("value date/path axes must match scenario identity")
    if (not isinstance(gap_cashflows, GapCashflowPaths)
            or gap_cashflows.identity != identity
            or gap_cashflows.netting_set != netting_set
            or gap_cashflows.currency.upper() != terms.currency.upper()
            or gap_cashflows.path_ids != identity.path_ids
            or gap_cashflows.default_dates != closeout_schedule.default_dates
            or gap_cashflows.closeout_dates != closeout_schedule.closeout_dates):
        raise ValueError("gap cashflows must match the exact closeout identity, set and event axes")
    history, settled_at_default = _collateral_paths_with_snapshots(
        dates, vals, margin_schedule, terms,
        snapshot_dates=closeout_schedule.default_dates,
        initial_vm=initial_vm, remuneration_fixings=remuneration_fixings)
    from dataclasses import replace
    history = replace(history, identity=identity)
    closeout = _closeout_from_snapshots(
        dates, vals, closeout_schedule, terms, gap_cashflows, identity,
        netting_set, remuneration_fixings, settled_at_default)
    return history, closeout


def _closeout_from_snapshots(dates, vals, closeout_schedule, terms,
                             gap_cashflows, identity, netting_set,
                             remuneration_fixings, settled_at_default):
    index = {day: i for i, day in enumerate(dates)}
    exposures, frozen_rows = [], []
    for event, (default, closeout) in enumerate(zip(
            closeout_schedule.default_dates, closeout_schedule.closeout_dates)):
        ci = index[closeout]
        # Due transfers settle and the settled balance accrues on the default
        # date. The pre-call snapshot suppresses that date's call; pending
        # transfers never enter the frozen balance and are cancelled at default.
        settled = settled_at_default[default]
        factors = _remuneration_factors(default, closeout, terms,
                                        remuneration_fixings, list(settled))
        collateral_at_close = tuple(x * factor for x, factor in zip(settled, factors))
        frozen_rows.append(collateral_at_close)
        exposures.append(tuple(vals[ci][p] + gap_cashflows.amounts[event][p] - collateral_at_close[p]
                               for p in range(len(vals[ci]))))
    return CollateralizedCloseoutPaths(closeout_schedule.default_dates, closeout_schedule.closeout_dates,
                                       tuple(exposures), tuple(frozen_rows), terms.currency, identity, netting_set,
                                       gap_cashflows.source_ledger_id, gap_cashflows.source_payment_ids,
                                       gap_cashflows.accumulation_policy_id,
                                       gap_cashflows.included_payment_ids,
                                       gap_cashflows.cashflow_mode, gap_cashflows.mpor_mode)
