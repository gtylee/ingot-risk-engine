"""Exact-date frozen-collateral closeout mechanics on raw mark paths."""
from __future__ import annotations

from ingot.scenario_identity import ScenarioIdentity
from .types import (CsaTerms, MarginEventSchedule, CloseoutSchedule, GapCashflowPaths,
                    CollateralizedCloseoutPaths, _matrix, _validate_identity_currency)
from .margin import collateral_paths, remuneration_factor


def collateralized_closeout_paths(dates, values, margin_schedule: MarginEventSchedule,
                                  closeout_schedule: CloseoutSchedule, terms: CsaTerms,
                                  *, gap_cashflows: GapCashflowPaths,
                                  identity: ScenarioIdentity,
                                  netting_set: str,
                                  initial_vm: float = 0.0) -> CollateralizedCloseoutPaths:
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
    if (gap_cashflows.default_dates != closeout_schedule.default_dates
            or gap_cashflows.closeout_dates != closeout_schedule.closeout_dates):
        raise ValueError("gap cashflow axes must exactly match the closeout schedule")
    exposures, frozen_rows = [], []
    for event, (default, closeout) in enumerate(zip(closeout_schedule.default_dates, closeout_schedule.closeout_dates)):
        di, ci = index[default], index[closeout]
        # Defaults are alternative scenarios. Earlier scheduled calls survive in
        # every later scenario; only this scenario's own default-date call is frozen.
        states = collateral_paths(dates, vals, margin_schedule, terms,
                                  frozen_dates=(default,), cancel_pending_dates=(default,),
                                  stop_after=default, initial_vm=initial_vm)
        collateral_at_close = tuple(x * remuneration_factor(terms.remuneration_rate,
                                                            (closeout - default).days)
                                    for x in states.settled[di])
        # Only unsettled transfers due by default have entered settled[di]; all others are cancelled.
        frozen_rows.append(collateral_at_close)
        exposures.append(tuple(vals[ci][p] + gap_cashflows.amounts[event][p] - collateral_at_close[p]
                               for p in range(len(vals[ci]))))
    return CollateralizedCloseoutPaths(closeout_schedule.default_dates, closeout_schedule.closeout_dates,
                                       tuple(exposures), tuple(frozen_rows), terms.currency, identity, netting_set,
                                       gap_cashflows.source_ledger_id, gap_cashflows.source_payment_ids,
                                       gap_cashflows.accumulation_policy_id,
                                       gap_cashflows.included_payment_ids)
