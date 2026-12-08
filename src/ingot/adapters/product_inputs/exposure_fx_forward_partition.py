"""Source-selected physical FX forward contracts and settlement dates."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.ore_fx_conventions import resolve_fx_spot_convention, resolve_fx_value_date
from ingot.adapters.ore_trade_input import _parse_portfolio
from ingot.adapters.product_inputs.exposure_trade_partition import (
    source_trade_nodes, require_exposure_engine,
)
from ingot.domain import FXForward
from ingot.errors import UnsupportedInputError


@dataclass(frozen=True, slots=True)
class ExposureFxForwardPartition:
    trades: tuple[FXForward, ...]
    settlement_dates: Mapping[str, date]
    source_sha256: str

    def __post_init__(self):
        ids = tuple(trade.trade_id for trade in self.trades)
        dates = dict(self.settlement_dates)
        if (not ids or len(ids) != len(set(ids)) or set(ids) != set(dates)
                or any(not isinstance(day, date) for day in dates.values())
                or not self.source_sha256):
            raise UnsupportedInputError("source FX forward partition identities differ")
        object.__setattr__(self, "settlement_dates", MappingProxyType(dates))


def compile_exposure_fx_forward_partition(assembly, trade_ids: tuple[str, ...]) -> ExposureFxForwardPartition:
    assembly.assert_sources_unchanged()
    require_exposure_engine(assembly, "FxForward", "DiscountedCashflows", "DiscountingFxForwardEngine")
    required = {"ValueDate", "BoughtCurrency", "BoughtAmount", "SoldCurrency", "SoldAmount"}
    for node in source_trade_nodes(assembly, trade_ids, "FxForward"):
        tags = [child.tag for child in node]
        if (set(node.attrib) != {"id"} or sorted(tags) != ["Envelope", "FxForwardData", "TradeType"]
                or any(child.attrib for child in node)):
            raise UnsupportedInputError("unsupported source FX forward lifecycle or trade fields")
        envelope = node.find("Envelope")
        if (sorted(child.tag for child in envelope) not in
                (["CounterParty","NettingSetId"], ["AdditionalFields","CounterParty","NettingSetId"])
                or any(child.attrib or len(child) for child in envelope)
                or any((child.text or "").strip() for child in envelope.findall("AdditionalFields"))):
            raise UnsupportedInputError("unsupported source FX forward envelope")
        data = node.find("FxForwardData")
        fields = [child.tag for child in data]
        if (len(fields) != len(set(fields)) or not required <= set(fields)
                or set(fields) - required - {"Settlement"}
                or any(child.attrib or len(child) or not (child.text or "").strip() for child in data)):
            raise UnsupportedInputError("unsupported source physical FX forward settlement fields")
    trades = _parse_portfolio(assembly.source_files["portfolioFile"],trade_ids=trade_ids)
    if any(not isinstance(trade, FXForward) for trade in trades):
        raise UnsupportedInputError("FX forward partition contains other product types")
    conventions_file=assembly.source_files["conventionsFile"]
    root=ET.fromstring(conventions_file.read_bytes())
    dates={}
    for trade in trades:
        selected=resolve_fx_spot_convention(conventions_file,(trade.bought_currency,trade.sold_currency))
        nodes=[node for node in root.findall("FX") if node.findtext("Id")==selected.identifier]
        if len(nodes)!=1:
            raise UnsupportedInputError("selected source FX settlement convention is ambiguous")
        fields=[child.tag for child in nodes[0]]
        if (len(fields)!=len(set(fields)) or set(fields)-{
                "Id","SourceCurrency","TargetCurrency","SpotDays","PointsFactor",
                "AdvanceCalendar","SpotRelative","EOM","Convention"}
                or any(child.attrib or len(child) for child in nodes[0])
                or (nodes[0].findtext("Convention") or "").strip().casefold() not in {"","f","following"}):
            raise UnsupportedInputError("selected FX forward convention requires represented Following settlement")
        dates[trade.trade_id]=resolve_fx_value_date(trade.maturity,selected)
    # Expired forwards require native portfolio expiration/report policy,
    # which is not part of this new shared active-portfolio route.
    if any(day <= assembly.asof for day in dates.values()):
        raise UnsupportedInputError("heterogeneous FX forward settlement must follow as-of")
    assembly.assert_sources_unchanged()
    return ExposureFxForwardPartition(trades, dates, assembly.source_sha256["portfolioFile"])
