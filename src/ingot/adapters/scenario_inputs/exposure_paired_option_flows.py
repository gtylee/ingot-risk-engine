"""Signed known-fixing optionlet cashflows for verified paired native transport."""
import numpy as np
import QuantLib as ql

from ingot.adapters.product_inputs.exposure_capfloor_terms import ExposureOvernightCapFloorContract
from ingot.conventions.indices import make_index
from ingot.errors import UnsupportedInputError
from ingot.scenario_pricing.lgm_rate_fixings import LgmIndexFixings, pydate


def require_paired_option_flow_scope(book):
    # Pinned ORE's CapFloor instrument multiplier is not applied by
    # CashflowCalculator (it handles OptionWrapper separately). A short
    # floor can have negative NPV but positive recorded receipts. Never
    # generate or consume those economically wrong native signed flows.
    for contract in book.capfloor.path_contracts:
        if (isinstance(contract, ExposureOvernightCapFloorContract)
                or contract.position != 1 or contract.option_type == "collar"):
            raise UnsupportedInputError("signed paired cap/floor requires long single-strike term optionlets")


def option_flow_groups(assembly, market, caps, dates, payment_row):
    """Group actual known-fixing optionlet amounts at the native default state."""
    for contract in caps.path_contracts:
        index = make_index(contract.index_name, tenor=contract.tenor, override=contract.index_override)
        history = {day: value for (name, day), value in caps.observed_fixings.items()
                   if name == contract.index_name and day <= assembly.asof}
        fixings = LgmIndexFixings(market, contract.index_name, index, history,
                                  asof_update_policy="scenario_backfill")
        schedule = ql.Schedule(ql.Date.from_date(contract.start), ql.Date.from_date(contract.end),
            ql.Period(contract.tenor), contract.calendar, contract.schedule_convention,
            contract.term_convention, contract.schedule_rule, contract.end_of_month)
        for raw in ql.IborLeg([contract.notional], schedule, index, contract.day_count,
                contract.payment_convention, [contract.fixing_days], [contract.gearing],
                [contract.spread], withIndexedCoupons=False):
            coupon = ql.as_floating_rate_coupon(raw)
            row = payment_row(pydate(coupon.date()))
            if row is None:
                continue
            fixing = pydate(coupon.fixingDate())
            if fixing >= dates[row]:
                raise UnsupportedInputError("signed paired optionlet payment requires a known fixing at default")
            rate = fixings.backfill(fixing) * contract.gearing + contract.spread
            payoff = (np.maximum(rate-contract.cap_strike, 0)
                      if contract.cap_strike is not None
                      else np.maximum(contract.floor_strike-rate, 0))
            yield (contract.trade_id, row, 0, contract.currency, "optionlet"), (
                contract.notional * coupon.accrualPeriod() * payoff)
