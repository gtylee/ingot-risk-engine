"""Partition source swaps into independently typed CCS and ordinary IRS books."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.product_inputs.ore_ccs import compile_exposure_ccs
from ingot.adapters.ore_exercise_conventions import validate_standard_index_conventions
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.product_inputs.ore_term_swaps import (
    OreTermSwapPortfolio, compile_ore_term_swap_portfolio,
)
from ingot.errors import UnsupportedInputError
from ingot.products.ccs import CCSContractBook


@dataclass(frozen=True, slots=True)
class ExposureSwapPortfolio:
    """One source portfolio, partitioned by contractual leg currencies."""

    cross_currency: CCSContractBook
    ordinary: OreTermSwapPortfolio | None
    trade_ids: tuple[str, ...]
    bindings: Mapping[str, tuple[str, str]]
    maturities: Mapping[str, date]

    def __post_init__(self):
        ccs_ids = {c.trade_id for c in self.cross_currency.contracts}
        local_ids = {t.trade_id for t in self.ordinary.trades} if self.ordinary else set()
        if (ccs_ids & local_ids or set(self.trade_ids) != ccs_ids | local_ids
                or len(set(self.trade_ids)) != len(self.trade_ids)
                or set(self.bindings) != set(self.trade_ids)
                or set(self.maturities) != set(self.trade_ids)):
            raise ValueError("swap partitions must resolve every source trade exactly once")
        object.__setattr__(self, "bindings", MappingProxyType(dict(self.bindings)))
        object.__setattr__(self, "maturities", MappingProxyType(dict(self.maturities)))


def compile_exposure_swap_portfolio(assembly) -> ExposureSwapPortfolio:
    """Select existing instrument compilers without synthesizing principal flows."""
    assembly.assert_sources_unchanged()
    validate_standard_index_conventions(assembly, lane="mixed swap lane")
    observed = load_exposure_fixings(assembly)
    portfolio_file = assembly.source_files["portfolioFile"]
    portfolio_xml = portfolio_file.read_bytes()
    conventions = assembly.source_files["conventionsFile"].read_bytes()
    root = ET.fromstring(portfolio_xml)
    if root.tag != "Portfolio" or any(node.tag != "Trade" for node in root):
        raise UnsupportedInputError("source swap portfolio requires named Trade elements")
    ids, cross, local = [], [], []
    for trade in root:
        tid = trade.get("id", "")
        legs = trade.findall("./SwapData/LegData")
        currencies = {(leg.findtext("Currency") or "").strip().upper() for leg in legs}
        if (not tid or tid in ids or trade.findtext("TradeType") != "Swap"
                or len(legs) != 2 or "" in currencies):
            raise UnsupportedInputError("expected distinct named two-leg source swaps")
        ids.append(tid)
        (cross if len(currencies) == 2 else local).append(tid)
    if not cross:
        raise UnsupportedInputError("cross-currency route requires at least one cross-currency trade")
    ccs = compile_exposure_ccs(portfolio_xml, conventions, trade_ids=tuple(cross))
    ordinary = compile_ore_term_swap_portfolio(portfolio_file,
        assembly.source_files["fixingDataFile"], assembly.asof,
        conventions_file=assembly.source_files["conventionsFile"],
        trade_ids=tuple(local)) if local else None
    if (ccs.source_sha256 != assembly.source_sha256["portfolioFile"]
            or ccs.fx_convention_sha256 != assembly.source_sha256["conventionsFile"]
            or (ordinary and (ordinary.conventions_sha256 != assembly.source_sha256["conventionsFile"]
                or any(assembly.source_sha256.get(key) != digest for key, digest in ordinary.source_sha256)))):
        raise UnsupportedInputError("resolved source swap partitions have different provenance")
    if ordinary is not None:
        ordinary = replace(ordinary, observed_fixings={
            key: value for key, value in observed.items() if key[0] in ordinary.ibor_indices})
    bindings = {c.trade_id: (c.counterparty, c.netting_set) for c in ccs.contracts}
    maturity = {c.trade_id: max(f.payment_date for f in (*c.coupons, *c.principal_events)) for c in ccs.contracts}
    if ordinary:
        for t in ordinary.trades:
            bindings[t.trade_id] = (t.counterparty, t.netting_set)
            maturity[t.trade_id] = max(f.pay_date for f in ordinary.cashflows if f.trade_id == t.trade_id)
    assembly.assert_sources_unchanged()
    return ExposureSwapPortfolio(ccs, ordinary, tuple(ids), bindings, maturity)
