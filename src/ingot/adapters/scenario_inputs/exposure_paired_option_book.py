"""Cap/floor and ordinary term IRS source book for the paired MPOR producer."""
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql

from ingot.adapters.product_inputs.exposure_trade_partition import (
    ExposureTradeKind, partition_exposure_portfolio,
)
from ingot.adapters.product_inputs.exposure_capfloor_terms import (
    ExposureCapFloorPartition, ExposureOvernightCapFloorContract, compile_exposure_capfloor_partition,
)
from ingot.adapters.product_inputs.exposure_term_swap_partition import compile_exposure_term_swap_partition
from ingot.adapters.product_inputs.ore_term_swaps import OreTermSwapPortfolio
from ingot.errors import UnsupportedInputError
from ingot.scenario_pricing.lgm_rate_fixings import pydate


@dataclass(frozen=True, slots=True)
class ExposurePairedOptionBook:
    capfloor: ExposureCapFloorPartition
    ordinary: OreTermSwapPortfolio
    trade_ids: tuple[str, ...]
    bindings: Mapping[str, tuple[str, str]]
    maturities: Mapping[str, date]

    def __post_init__(self):
        if (set(self.trade_ids) != set(self.bindings)
                or set(self.trade_ids) != set(self.maturities)
                or len(self.trade_ids) != len(self.bindings)):
            raise UnsupportedInputError("paired option book does not cover source trade identities")
        object.__setattr__(self, "bindings", MappingProxyType(dict(self.bindings)))
        object.__setattr__(self, "maturities", MappingProxyType(dict(self.maturities)))


def compile_paired_option_book(assembly):
    """Compile only represented term optionlets and ordinary fixed/Ibor swaps."""
    selection = partition_exposure_portfolio(assembly)
    if selection.kinds != {ExposureTradeKind.CAPFLOOR, ExposureTradeKind.TERM_SWAP}:
        raise UnsupportedInputError("paired option book requires term cap/floor and term IRS")
    caps = compile_exposure_capfloor_partition(assembly, selection.select(ExposureTradeKind.CAPFLOOR))
    swaps = compile_exposure_term_swap_partition(assembly, selection.select(ExposureTradeKind.TERM_SWAP))
    bindings, maturity = {}, {}
    for group, contract in zip(caps.caps, caps.path_contracts, strict=True):
        if isinstance(contract, ExposureOvernightCapFloorContract):
            raise UnsupportedInputError("paired overnight optionlet marks are not represented")
        trade = group[0]
        bindings[trade.trade_id] = (trade.counterparty, trade.netting_set)
        schedule = ql.Schedule(ql.Date.from_date(contract.start), ql.Date.from_date(contract.end),
            ql.Period(contract.tenor), contract.calendar, contract.schedule_convention,
            contract.term_convention, contract.schedule_rule, contract.end_of_month)
        maturity[trade.trade_id] = pydate(contract.calendar.adjust(schedule[-1], contract.payment_convention))
    for t in swaps.trades:
        bindings[t.trade_id] = (t.counterparty, t.netting_set)
        maturity[t.trade_id] = max(f.pay_date for f in swaps.cashflows if t.trade_id == f.trade_id)
    if any(day <= assembly.asof for day in maturity.values()):
        raise UnsupportedInputError("paired option book requires live source trades")
    assembly.assert_sources_unchanged()
    return ExposurePairedOptionBook(caps, swaps, tuple(sorted(selection.trade_ids)), bindings, maturity)
