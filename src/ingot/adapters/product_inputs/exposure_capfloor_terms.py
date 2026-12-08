"""Source-bound cap/floor/collar and ordinary IRS partitions for mixed exposure."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_exercise_conventions import validate_standard_index_conventions
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.ore_trade_input import _parse_capfloor_components
from ingot.adapters.product_inputs.exposure_trade_partition import (
    ExposureTradeKind, partition_exposure_portfolio, source_trade_nodes, require_exposure_engine,
)
from ingot.adapters.product_inputs.ore_term_swaps import OreTermSwapPortfolio
from ingot.adapters.product_inputs.exposure_term_swap_partition import compile_exposure_term_swap_partition
from ingot.conventions.indices import make_index, resolve_index
from ingot.domain import CapFloorTrade
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _calendar, _bday
from ingot.conventions.daycounts import day_counter
from ingot.products.capfloor import CapFloorContract


@dataclass(frozen=True, slots=True)
class ExposureCapFloorPartition:
    """All scalar optionlet components and paths for selected source trades."""
    caps: tuple[tuple[CapFloorTrade, ...], ...]
    path_contracts: tuple[CapFloorContract, ...]
    observed_fixings: Mapping[tuple[str, date], float]
    source_sha256: str

    @property
    def trade_ids(self):
        return tuple(group[0].trade_id for group in self.caps)

    def __post_init__(self):
        if any(not group or len(group) > 2
               or len({t.trade_id for t in group}) != 1
               or len({t.option_type for t in group}) != len(group)
               for group in self.caps):
            raise UnsupportedInputError("invalid source optionlet-component partition")
        ids = self.trade_ids
        if (not ids or len(ids) != len(set(ids))
                or ids != tuple(t.trade_id for t in self.path_contracts)
                or not self.source_sha256):
            raise UnsupportedInputError("optionlet components do not cover selected source trades")
        object.__setattr__(self,"observed_fixings",MappingProxyType(dict(self.observed_fixings)))


@dataclass(frozen=True, slots=True)
class MixedCapFloorPortfolio:
    capfloor: ExposureCapFloorPartition
    swaps: OreTermSwapPortfolio
    trade_ids: tuple[str, ...]

    def __post_init__(self):
        cap_ids, swap_ids = self.capfloor.trade_ids, tuple(t.trade_id for t in self.swaps.trades)
        if (not swap_ids or set(cap_ids) & set(swap_ids) or len(set(self.trade_ids)) != len(self.trade_ids)
                or set(self.trade_ids) != set(cap_ids) | set(swap_ids)):
            raise UnsupportedInputError("mixed cap/floor and IRS partitions must cover each source trade once")


def compile_exposure_capfloor_partition(assembly, trade_ids: tuple[str, ...]) -> ExposureCapFloorPartition:
    """Resolve source-selected scalar cap, floor and collar terms."""
    assembly.assert_sources_unchanged()
    validate_standard_index_conventions(assembly, lane="cap/floor lane")
    require_exposure_engine(assembly, "CapFloor", "IborCapModel", "IborCapEngine")
    nodes = source_trade_nodes(assembly, trade_ids, "CapFloor")
    for node in nodes:
        if (set(node.attrib) != {"id"} or sorted(c.tag for c in node) != ["CapFloorData", "Envelope", "TradeType"]):
            raise UnsupportedInputError("unsupported mixed cap/floor lifecycle terms")
        data = node.find("CapFloorData")
        if (set(c.tag for c in data) != {"LongShort", "LegData", "Caps", "Floors"} or len(data) != 4
                or (data.findtext("./LegData/Payer") or "").strip().lower() != "true"):
            raise UnsupportedInputError("mixed cap/floor requires scalar-strike payer leg without premiums")
        for tag, child_tag in (("Caps", "Cap"), ("Floors", "Floor")):
            strikes = data.find(tag)
            if (strikes.attrib or (strikes.text or "").strip()
                    or any(child.tag != child_tag or child.attrib or len(child) for child in strikes)):
                raise UnsupportedInputError("mixed cap/floor requires undated scalar strikes")
        envelope = node.find("Envelope")
        if (any(c.tag not in {"CounterParty", "NettingSetId", "AdditionalFields"} for c in envelope)
                or any(len(envelope.findall(k)) != 1 for k in ("CounterParty", "NettingSetId"))
                or len(envelope.findall("AdditionalFields"))>1 or envelope.attrib
                or any(child.attrib or len(child) for child in envelope)
                or any(len(c) or (c.text or "").strip() for c in envelope.findall("AdditionalFields"))):
            raise UnsupportedInputError("unsupported mixed cap/floor envelope")
    caps = tuple(_parse_capfloor_components(node, node.get("id"),
                   node.findtext("./Envelope/CounterParty"),
                   node.findtext("./Envelope/NettingSetId")) for node in nodes)
    contracts, canonical_caps = [], []
    for components in caps:
        trade = components[0]
        strikes = {component.option_type: component.strike for component in components}
        convention = resolve_index(trade.index, tenor=trade.index_period)
        index = make_index(convention.name)
        days = trade.fixing_days if trade.fixing_days_explicit else index.fixingDays()
        if (convention.currency != trade.currency or convention.overnight or days != index.fixingDays()
                or trade.gearing != 1.0 or trade.spread != 0.0):
            raise UnsupportedInputError("mixed cap/floor requires matching term index, standard fixing lag and unit gearing")
        canonical_caps.append(tuple(replace(component, index=convention.name,
            index_day_count=index.dayCounter().name()) for component in components))
        contracts.append(CapFloorContract(
            trade.trade_id, "collar" if len(components) == 2 else trade.option_type,
            int(trade.position), trade.start, trade.end, trade.notional,
            strikes.get("cap"), strikes.get("floor"), trade.currency, convention.name,
            trade.index_period, _calendar(trade.calendar), index.fixingCalendar(), _bday(trade.convention),
            _bday(trade.term_convention), _bday(trade.convention), ql.DateGeneration.Forward, False,
            day_counter(trade.coupon_day_count), days, trade.gearing, trade.spread))
    observed = load_exposure_fixings(assembly)
    assembly.assert_sources_unchanged()
    return ExposureCapFloorPartition(tuple(canonical_caps), tuple(contracts), observed,
                                    assembly.source_sha256["portfolioFile"])


def compile_mixed_capfloor_portfolio(assembly) -> MixedCapFloorPortfolio:
    """Compose cap/floor and term IRS receipts from the original source IDs."""
    validate_standard_index_conventions(assembly, lane="mixed cap/floor and term IRS lane")
    selection = partition_exposure_portfolio(assembly)
    if selection.kinds != {ExposureTradeKind.CAPFLOOR, ExposureTradeKind.TERM_SWAP}:
        raise UnsupportedInputError("mixed exposure needs both cap/floor and ordinary IRS trades")
    caps = compile_exposure_capfloor_partition(assembly, selection.select(ExposureTradeKind.CAPFLOOR))
    swaps = compile_exposure_term_swap_partition(assembly, selection.select(ExposureTradeKind.TERM_SWAP))
    assembly.assert_sources_unchanged()
    return MixedCapFloorPortfolio(caps, swaps, selection.trade_ids)
