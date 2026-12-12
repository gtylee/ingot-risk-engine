"""Numerical kernels for pathwise active collateral adjustments."""
from __future__ import annotations

import numpy as np
import QuantLib as ql

from ingot.conventions.daycounts import day_counter
from ingot.errors import UnsupportedInputError


def active_collateral_increments(exposure, terms, remuneration, numeraires):
    """Compute mean pathwise adjustments on each default date interval."""
    balances = np.asarray(exposure.settled_collateral, dtype=float).T
    rates = np.asarray(remuneration.rates, dtype=float)[1:].T
    nums = np.asarray(numeraires, dtype=float)
    dates = exposure.profiles.dates
    if (balances.shape != rates.shape or nums.shape != (len(exposure.identity.path_ids), len(dates))
            or balances.shape[1] != len(dates) - 1):
        raise UnsupportedInputError("active collateral adjustment axes differ from the source paths")
    dc = day_counter(remuneration.index_day_counter)
    colva, floor = [], []
    for j, (previous, current) in enumerate(zip(dates, dates[1:])):
        accrual = dc.yearFraction(ql.Date.from_date(previous), ql.Date.from_date(current))
        balance = balances[:, j]
        rate = rates[:, j]
        spread = np.where(balance >= 0.0, terms.remuneration_spread_receive,
                          terms.remuneration_spread_pay)
        numeraire = nums[:, j + 1]
        colva.append(float(np.mean(-balance * spread * accrual / numeraire)))
        floor.append(float(np.mean(-balance * np.maximum(-(rate - spread), 0.0)
                                  * accrual / numeraire)))
    return tuple(colva), tuple(floor)


def active_collateral_adjustments(exposure, terms, remuneration, numeraires):
    """Compute pathwise active-CSA COLVA and collateral-floor totals."""
    colva, floor = active_collateral_increments(exposure, terms, remuneration, numeraires)
    return {"COLVA": sum(colva), "CollateralFloor": sum(floor)}


__all__ = ["active_collateral_adjustments"]
