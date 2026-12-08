"""Source-bound vanilla cap/floor and ordinary IRS partitions for mixed exposure."""
from __future__ import annotations

from dataclasses import dataclass, replace
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_index_inputs import index_override
from ingot.adapters.ore_trade_input import _parse_portfolio, _use_at_par_coupons_trades
from ingot.adapters.product_inputs.ore_term_swaps import OreTermSwapPortfolio, compile_ore_term_swap_portfolio
from ingot.conventions.indices import make_index, resolve_index
from ingot.domain import CapFloorTrade
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _calendar, _bday
from ingot.conventions.daycounts import day_counter
from ingot.products.capfloor import CapFloorContract


@dataclass(frozen=True, slots=True)
class MixedCapFloorPortfolio:
    caps: tuple[CapFloorTrade, ...]
    path_contracts: tuple[CapFloorContract, ...]
    swaps: OreTermSwapPortfolio
    trade_ids: tuple[str, ...]

    def __post_init__(self):
        cap_ids = tuple(t.trade_id for t in self.caps)
        swap_ids = tuple(t.trade_id for t in self.swaps.trades)
        if (not cap_ids or not swap_ids or cap_ids != tuple(t.trade_id for t in self.path_contracts)
                or set(cap_ids) & set(swap_ids) or len(set(self.trade_ids)) != len(self.trade_ids)
                or set(self.trade_ids) != set(cap_ids) | set(swap_ids)):
            raise UnsupportedInputError("mixed cap/floor and IRS partitions must cover each source trade once")


def compile_mixed_capfloor_portfolio(assembly) -> MixedCapFloorPortfolio:
    """Use one raw portfolio, validated vanilla cap/floor and term IRS compilers."""
    assembly.assert_sources_unchanged()
    setup = ET.fromstring(assembly.entrypoint.read_bytes()).find("Setup")
    if not _use_at_par_coupons_trades(setup):
        raise UnsupportedInputError("mixed cap/floor exposure requires source at-par trade coupons")
    # Both today's and simulated pricing use the explicit ordinary engines.
    engine = ET.fromstring(assembly.source_files["pricingEnginesFile"].read_bytes())
    kinds = {"CapFloor": ("IborCapModel", "IborCapEngine"),
             "Swap": ("DiscountedCashflows", "DiscountingSwapEngine")}
    for kind, expected in kinds.items():
        nodes = engine.findall(f"./Product[@type='{kind}']")
        if (len(nodes) != 1 or (nodes[0].findtext("Model"), nodes[0].findtext("Engine")) != expected
                or any(len(n) or (n.text or "").strip() for field in ("ModelParameters", "EngineParameters")
                       for n in nodes[0].findall(field))):
            raise UnsupportedInputError(f"unsupported selected {kind} market engine")
    portfolio = assembly.source_files["portfolioFile"]
    root = ET.fromstring(portfolio.read_bytes())
    ids, cap_ids, swap_ids = [], [], []
    for node in root:
        tid = node.get("id", "")
        kind = node.findtext("TradeType")
        if (node.tag != "Trade" or not tid or tid in ids or kind not in kinds):
            raise UnsupportedInputError("mixed cap/floor exposure requires unique named cap/floor and IRS trades")
        ids.append(tid)
        if kind == "Swap":
            swap_ids.append(tid)
            continue
        if (set(node.attrib) != {"id"} or sorted(c.tag for c in node) != ["CapFloorData", "Envelope", "TradeType"]):
            raise UnsupportedInputError("unsupported mixed cap/floor lifecycle terms")
        data = node.find("CapFloorData")
        if (set(c.tag for c in data) != {"LongShort", "LegData", "Caps", "Floors"} or len(data) != 4
                or (data.findtext("./LegData/Payer") or "").strip().lower() != "true"):
            raise UnsupportedInputError("mixed cap/floor requires vanilla payer leg without premiums")
        for tag, child_tag in (("Caps", "Cap"), ("Floors", "Floor")):
            strikes = data.find(tag)
            if (strikes.attrib or (strikes.text or "").strip()
                    or any(child.tag != child_tag or child.attrib or len(child) for child in strikes)):
                raise UnsupportedInputError("mixed cap/floor requires one undated scalar strike")
        envelope = node.find("Envelope")
        if (any(c.tag not in {"CounterParty", "NettingSetId", "AdditionalFields"} for c in envelope)
                or any(len(envelope.findall(k)) != 1 for k in ("CounterParty", "NettingSetId"))
                or any(len(c) or (c.text or "").strip() for c in envelope.findall("AdditionalFields"))):
            raise UnsupportedInputError("unsupported mixed cap/floor envelope")
        cap_ids.append(tid)
    if not cap_ids or not swap_ids:
        raise UnsupportedInputError("mixed exposure needs both cap/floor and ordinary IRS trades")
    caps = _parse_portfolio(portfolio, trade_ids=tuple(cap_ids))
    conventions = ET.fromstring(assembly.source_files["conventionsFile"].read_bytes())
    contracts, canonical_caps = [], []
    for trade in caps:
        if not isinstance(trade, CapFloorTrade):
            raise UnsupportedInputError("invalid source cap/floor partition")
        convention = resolve_index(trade.index, tenor=trade.index_period)
        override = index_override(conventions, convention.name)
        index = make_index(convention.name, override=override)
        days = trade.fixing_days if trade.fixing_days_explicit else index.fixingDays()
        if (convention.currency != trade.currency or convention.overnight or days != index.fixingDays()
                or trade.gearing != 1.0 or trade.spread != 0.0):
            raise UnsupportedInputError("mixed cap/floor requires matching term index, standard fixing lag and unit gearing")
        canonical_caps.append(replace(trade,index=convention.name,index_day_count=index.dayCounter().name()))
        contracts.append(CapFloorContract(
            trade.trade_id, trade.option_type, int(trade.position), trade.start, trade.end, trade.notional,
            trade.strike if trade.option_type == "cap" else None,
            trade.strike if trade.option_type == "floor" else None, trade.currency, convention.name,
            trade.index_period, _calendar(trade.calendar), index.fixingCalendar(), _bday(trade.convention),
            _bday(trade.term_convention), _bday(trade.convention), ql.DateGeneration.Forward, False,
            day_counter(trade.coupon_day_count), days, trade.gearing, trade.spread, override))
    swaps = compile_ore_term_swap_portfolio(portfolio, assembly.source_files["fixingDataFile"], assembly.asof,
                                            trade_ids=tuple(swap_ids))
    if any(assembly.source_sha256.get(key) != value for key, value in swaps.source_sha256):
        raise UnsupportedInputError("mixed source swap identity changed")
    assembly.assert_sources_unchanged()
    return MixedCapFloorPortfolio(tuple(canonical_caps), tuple(contracts), swaps, tuple(ids))
