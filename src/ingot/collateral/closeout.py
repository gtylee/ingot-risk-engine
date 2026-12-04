"""Exact-date frozen-collateral closeout mechanics."""
from __future__ import annotations

from .types import CsaTerms, MarginEventSchedule, CloseoutSchedule, CollateralizedCloseoutPaths, _matrix
from .margin import collateral_paths, remuneration_factor


def collateralized_closeout_paths(dates, values, margin_schedule: MarginEventSchedule,
                                  closeout_schedule: CloseoutSchedule, terms: CsaTerms,
                                  *, initial_vm: float = 0.0) -> CollateralizedCloseoutPaths:
    """Compute un-deflated closeout exposure, preserving default and closeout dates."""
    dates = tuple(dates)
    if dates != margin_schedule.dates:
        raise ValueError("value and margin dates must match exactly")
    index = {d: i for i, d in enumerate(dates)}
    if any(d not in index or c not in index for d, c in zip(closeout_schedule.default_dates, closeout_schedule.closeout_dates)):
        raise ValueError("default and closeout dates must lie on the exact value grid")
    matrix = tuple(tuple(row) for row in values)
    vals = _matrix(matrix, len(dates), len(matrix[0]) if matrix else 0, "values")
    if len(closeout_schedule.gap_cashflows[0]) != len(vals[0]):
        raise ValueError("gap cashflow path dimension does not match values")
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
        exposures.append(tuple(vals[ci][p] + closeout_schedule.gap_cashflows[event][p] - collateral_at_close[p]
                               for p in range(len(vals[ci]))))
    return CollateralizedCloseoutPaths(closeout_schedule.default_dates, closeout_schedule.closeout_dates,
                                       tuple(exposures), tuple(frozen_rows), terms.currency)
