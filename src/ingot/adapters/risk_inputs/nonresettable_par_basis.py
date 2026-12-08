"""Constant-notional ORE cross-currency par helper, common local unit PVs."""
from __future__ import annotations

import QuantLib as ql

from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.sensitivity.par_conversion import ParConversionError
from ingot.sensitivity.par_instruments import _without_todays_fixing


def nonresettable_par_basis(
    *, asof: ql.Date, start: ql.Date, maturity: ql.Date,
    calendar: ql.Calendar, roll: int, spread: ql.IborIndex, flat: ql.IborIndex,
    spread_curve: ql.YieldTermStructure, flat_curve: ql.YieldTermStructure,
    at_par: bool, value: bool,
) -> tuple[float, ql.Date]:
    """Return fair pay spread and latest relevant fixing end, not a market quote.

    ORE's par instrument uses instantaneous FX to scale the two notionals.
    Converting each leg to base then dividing by its spread annuity cancels
    that common scale. The exact local unit notionals are thus sufficient.
    """
    if any(isinstance(index, ql.OvernightIndex) for index in (flat, spread)):
        raise ParConversionError("nonresettable par basis requires term indices")

    def leg(index: ql.IborIndex):
        schedule = ql.Schedule(start, maturity, index.tenor(), calendar, roll, roll,
                               ql.DateGeneration.Backward, False)
        flows = list(ql.IborLeg([1.0], schedule, index))
        if not flows:
            raise ParConversionError("empty nonresettable par basis leg")
        last = ql.as_floating_rate_coupon(flows[-1])
        _, fixing_end, _ = ql_ibor_coupon_projection_period(
            index, last.fixingDate(), last.accrualEndDate(),
            fixing_days=last.fixingDays(), at_par=at_par)
        flows.insert(0, ql.SimpleCashFlow(-1.0, schedule[0]))
        flows.append(ql.SimpleCashFlow(1.0, schedule[-1]))
        return flows, max(fixing_end, schedule[-1])

    spread_leg, spread_end = leg(spread)
    flat_leg, flat_end = leg(flat)
    pillar = max(spread_end, flat_end)
    if not value:
        return 0., pillar
    with _without_todays_fixing(spread, asof), _without_todays_fixing(flat, asof):
        spread_pv = ql.CashFlows.npv(spread_leg, spread_curve, False, asof, asof)
        flat_pv = ql.CashFlows.npv(flat_leg, flat_curve, False, asof, asof)
        spread_bps = ql.CashFlows.bps(spread_leg, spread_curve, False, asof, asof)
    if abs(spread_bps) <= 1e-18:
        raise ParConversionError("nonresettable par spread leg has zero annuity")
    return (flat_pv - spread_pv) / (spread_bps / 1e-4), pillar
