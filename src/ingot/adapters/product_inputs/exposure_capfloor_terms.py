"""Source-bound cap/floor/collar and ordinary IRS partitions for mixed exposure."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_exercise_conventions import validate_standard_index_conventions
from ingot.adapters.ore_swap_portfolio import parse_global_fixings
from ingot.adapters.ore_trade_input import _parse_capfloor_components
from ingot.adapters.product_inputs.ore_term_swaps import OreTermSwapPortfolio, compile_ore_term_swap_portfolio
from ingot.conventions.indices import make_index, resolve_index
from ingot.domain import CapFloorTrade
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _calendar, _bday
from ingot.conventions.daycounts import day_counter
from ingot.products.capfloor import CapFloorContract


@dataclass(frozen=True, slots=True)
class MixedCapFloorPortfolio:
    caps: tuple[tuple[CapFloorTrade, ...], ...]
    path_contracts: tuple[CapFloorContract, ...]
    swaps: OreTermSwapPortfolio
    trade_ids: tuple[str, ...]
    observed_fixings: Mapping[tuple[str, date], float]

    def __post_init__(self):
        if any(not group or len(group) > 2
               or len({t.trade_id for t in group}) != 1
               or len({t.option_type for t in group}) != len(group)
               for group in self.caps):
            raise UnsupportedInputError("invalid mixed optionlet-component partition")
        cap_ids = tuple(group[0].trade_id for group in self.caps)
        swap_ids = tuple(t.trade_id for t in self.swaps.trades)
        if (not cap_ids or not swap_ids or cap_ids != tuple(t.trade_id for t in self.path_contracts)
                or set(cap_ids) & set(swap_ids) or len(set(self.trade_ids)) != len(self.trade_ids)
                or set(self.trade_ids) != set(cap_ids) | set(swap_ids)):
            raise UnsupportedInputError("mixed cap/floor and IRS partitions must cover each source trade once")
        object.__setattr__(self,"observed_fixings",MappingProxyType(dict(self.observed_fixings)))


def load_mixed_exposure_fixings(assembly) -> dict[tuple[str,date],float]:
    """Apply the pinned native CSVLoader's source observation cutoff.

    With implyTodaysFixings=Y, the loader ignores a raw as-of date observation
    rather than loading it into today's index history. A loaded as-of fixing
    under N can affect yield and volatility bootstrap helpers, not just the
    payoff or scenario backfill. The mixed market's selected helper graph is
    not yet fixing-aware, so reject that configuration before calibration.
    Likewise an explicit cutoff can pre-load additional observations. Earlier
    observations are always retained.
    """
    assembly.assert_sources_unchanged()
    setup = ET.fromstring(assembly.entrypoint.read_bytes()).find("Setup")
    flags = setup.findall("./Parameter[@name='implyTodaysFixings']")
    cutoff = setup.findall("./Parameter[@name='fixingCutOffDate']")
    if len(flags)>1 or len(cutoff)>1 or any((row.text or "").strip() for row in cutoff):
        raise UnsupportedInputError("mixed exposure has unsupported fixing cutoff or ambiguous loader flags")
    flag = (flags[0].text or "").strip() if flags else "N"
    true_values = {"Y", "YES", "TRUE", "True", "true", "1"}
    false_values = {"N", "NO", "FALSE", "False", "false", "0"}
    if flag not in true_values | false_values:
        raise UnsupportedInputError("unsupported implyTodaysFixings setting")
    observed = parse_global_fixings(assembly.source_files["fixingDataFile"].read_text())
    loaded_today = tuple(sorted(name for name, day in observed if day == assembly.asof))
    if flag in false_values and loaded_today:
        raise UnsupportedInputError(
            "mixed exposure with loaded as-of fixings requires fixing-aware calibration; "
            "implyTodaysFixings=N is unsupported when today's raw observations are present")
    result = {key:value for key,value in observed.items() if key[1] < assembly.asof}
    assembly.assert_sources_unchanged()
    return result


def compile_mixed_capfloor_portfolio(assembly) -> MixedCapFloorPortfolio:
    """Use one raw portfolio, validated scalar optionlet components and term IRS compilers."""
    assembly.assert_sources_unchanged()
    validate_standard_index_conventions(assembly, lane="mixed cap/floor and term IRS lane")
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
            raise UnsupportedInputError("mixed cap/floor requires scalar-strike payer leg without premiums")
        for tag, child_tag in (("Caps", "Cap"), ("Floors", "Floor")):
            strikes = data.find(tag)
            if (strikes.attrib or (strikes.text or "").strip()
                    or any(child.tag != child_tag or child.attrib or len(child) for child in strikes)):
                raise UnsupportedInputError("mixed cap/floor requires undated scalar strikes")
        envelope = node.find("Envelope")
        if (any(c.tag not in {"CounterParty", "NettingSetId", "AdditionalFields"} for c in envelope)
                or any(len(envelope.findall(k)) != 1 for k in ("CounterParty", "NettingSetId"))
                or any(len(c) or (c.text or "").strip() for c in envelope.findall("AdditionalFields"))):
            raise UnsupportedInputError("unsupported mixed cap/floor envelope")
        cap_ids.append(tid)
    if not cap_ids or not swap_ids:
        raise UnsupportedInputError("mixed exposure needs both cap/floor and ordinary IRS trades")
    caps = tuple(_parse_capfloor_components(node, node.get("id"),
                   node.findtext("./Envelope/CounterParty"),
                   node.findtext("./Envelope/NettingSetId"))
                 for node in root.findall("Trade")
                 if node.get("id") in cap_ids)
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
    swaps = compile_ore_term_swap_portfolio(portfolio, assembly.source_files["fixingDataFile"], assembly.asof,
                                            conventions_file=assembly.source_files["conventionsFile"],
                                            trade_ids=tuple(swap_ids))
    if (swaps.conventions_sha256 != assembly.source_sha256["conventionsFile"]
            or any(assembly.source_sha256.get(key) != value for key, value in swaps.source_sha256)):
        raise UnsupportedInputError("mixed source swap identity changed")
    observed = load_mixed_exposure_fixings(assembly)
    swaps = replace(swaps, observed_fixings={key: value for key,value in swaps.observed_fixings.items()
                                             if key in observed})
    assembly.assert_sources_unchanged()
    return MixedCapFloorPortfolio(tuple(canonical_caps), tuple(contracts), swaps, tuple(ids), observed)
