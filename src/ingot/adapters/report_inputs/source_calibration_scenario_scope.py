"""Prove a closed subset of pinned ORE ScenarioSimMarketParameters input.

This is a report-support guard, not a partial pricing XML parser. Unknown or
unproved controls leave the canonical pair unavailable; the existing financial
and scoped report routes retain their own behavior.
"""
from __future__ import annotations

from math import isfinite
import re
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_equity_source_xml import source_boolean
from ingot.conventions.daycounts import day_counter

_LITERAL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]*\Z")
_CURRENCY = re.compile(r"[A-Z]{3}\Z")
_FX_PAIR = re.compile(r"[A-Z]{6}\Z")
_DECAY = {"ForwardVariance", "ConstantVariance"}
_MARKET = frozenset({
    "BaseCurrency", "Currencies", "YieldCurves", "Indices", "SwapIndices", "DefaultCurves",
    "Equities", "Commodities", "SwaptionVolatilities", "CapFloorVolatilities", "FxVolatilities",
    "EquityVolatilities", "CommodityVolatilities", "AggregationScenarioDataCurrencies",
    "AggregationScenarioDataIndices",
})
_VOL_KEYS = {
    "SwaptionVolatilities": ("Currencies", "Currency"),
    "CapFloorVolatilities": ("Currencies", "Currency"),
    "FxVolatilities": ("CurrencyPairs", "CurrencyPair"),
    "EquityVolatilities": ("Names", "Name"),
}
_VOL_FIELDS = {
    "SwaptionVolatilities": {"Terms", "StrikeSpreads", "SimulateATMOnly"},
    "CapFloorVolatilities": {"Strikes", "AdjustOptionletPillars", "UseCapAtm"},
    "FxVolatilities": {"Surface", "SimulateATMOnly"},
    "EquityVolatilities": {"Surface", "SimulateATMOnly"},
}


def _nodes(node: ET.Element, allowed, *, repeat=frozenset(), attrs=frozenset()) -> dict[str, ET.Element]:
    if set(node.attrib) != attrs or (node.text or "").strip():
        raise ValueError(f"{node.tag}: invalid native calibration container")
    result = {}
    for child in node:
        if child.tag not in allowed:
            raise ValueError(f"{node.tag}/{child.tag}: unsupported nested native calibration control")
        if child.tag in result and child.tag not in repeat:
            raise ValueError(f"{node.tag}/{child.tag}: duplicate native calibration control")
        if (child.tail or "").strip():
            raise ValueError(f"{node.tag}/{child.tag}: ambiguous native calibration text")
        result[child.tag] = child
    return result


def _text(node: ET.Element, *, attributes=frozenset(), empty=False) -> str:
    value = (node.text or "").strip()
    if set(node.attrib) - attributes or len(node) or (not empty and not value):
        raise ValueError(f"{node.tag}: malformed native calibration leaf")
    return value


def _required(fields, tag, context) -> ET.Element:
    node = fields.get(tag)
    if node is None:
        raise ValueError(f"{context}/{tag}: required native {tag} setting is missing")
    return node


def _literal(value: str, path: str, *, pattern=_LITERAL) -> str:
    if not pattern.fullmatch(value):
        raise ValueError(f"{path}: calibration selectors must be explicit literal names, not wildcards/patterns")
    return value


def _names(node: ET.Element, tag: str, *, empty=False, pattern=_LITERAL) -> tuple[str, ...]:
    _nodes(node, {tag}, repeat={tag})
    names = tuple(_literal(_text(child), f"{node.tag}/{tag}", pattern=pattern) for child in node)
    if len(set(names)) != len(names) or (not empty and not names):
        raise ValueError(f"{node.tag}: missing or duplicate native calibration keys")
    return names


def _scalar(fields, tag, default=None):
    return _text(fields[tag]) if tag in fields else default


def _flag(fields, tag, default=False):
    return source_boolean(_text(fields[tag]), tag) if tag in fields else default


def _periods(node: ET.Element, *, empty=False) -> None:
    raw = _text(node, empty=empty)
    values = tuple(piece.strip() for piece in raw.split(",")) if raw else ()
    if len(set(values)) != len(values) or any(
            not re.fullmatch(r"[1-9][0-9]*[DWMY]", value) or ql.Period(value).length() <= 0 for value in values):
        raise ValueError(f"{node.tag}: invalid or duplicate native period axis")


def _numbers(node, *, attributes=frozenset(), empty=False, atm=False, positive=False) -> None:
    raw = _text(node, attributes=attributes, empty=empty)
    if raw == "ATM" and atm:
        return
    # Limit to the explicit list subset; do not evaluate native compact ranges.
    values = tuple(piece.strip() for piece in raw.split(",")) if raw else ()
    if any(not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", v)
           for v in values):
        raise ValueError(f"{node.tag}: requires explicit native numeric axis, not a compact range")
    converted = tuple(float(value) for value in values)
    if (any(not isfinite(v) or positive and v <= 0 for v in converted)
            or any(a >= b for a, b in zip(converted, converted[1:]))):
        raise ValueError(f"{node.tag}: invalid or duplicate native numeric axis")


def _surface(node: ET.Element, *, attr: str, selectors: tuple[str, ...]) -> None:
    axes = {"Moneyness", "StandardDeviations"}
    _nodes(node, axes, repeat=axes)
    labels = {}
    for axis in node:
        key = axis.get(attr, "")
        if key:
            _literal(key, f"{node.tag}/{axis.tag}/@{attr}")
            if key not in selectors:
                raise ValueError(f"{node.tag}: surface axis bound to unselected native key {key!r}")
        if key in labels:
            previous = labels[key]
            raise ValueError(f"{node.tag}: duplicate or conflicting {previous}/{axis.tag} axes for native key {key!r}")
        labels[key] = axis.tag
        _numbers(axis, attributes={attr}, positive=axis.tag == "Moneyness")
    # Having checked native per-key mutual exclusion, never present a
    # successfully built ATM source surface as proof of these wrappers.
    raise ValueError("Surface: per-key moneyness/standard-deviation scenario wrappers are outside canonical scope")


def _volatility(node: ET.Element) -> None:
    group = node.tag
    selector, leaf = _VOL_KEYS[group]
    fields = _nodes(node, {selector, "Simulate", "ReactionToTimeDecay", "Expiries"} | _VOL_FIELDS[group])
    selector_patterns = {"Currency": _CURRENCY, "CurrencyPair": _FX_PAIR, "Name": _LITERAL}
    names = _names(_required(fields, selector, group), leaf, pattern=selector_patterns[leaf])
    if group == "EquityVolatilities":
        _required(fields, "Simulate", group)
    if _flag(fields, "Simulate"):
        raise ValueError(f"{group}: simulated volatility consumers are outside canonical scope")
    if _scalar(fields, "ReactionToTimeDecay") not in _DECAY:
        raise ValueError(f"{group}: unknown or missing native ReactionToTimeDecay")
    _periods(_required(fields, "Expiries", group), empty=group == "CapFloorVolatilities")
    if "SimulateATMOnly" in fields and not _flag(fields, "SimulateATMOnly"):
        raise ValueError(f"{group}: non-ATM simulation wrapper is outside canonical scope")
    if group == "SwaptionVolatilities":
        _periods(_required(fields, "Terms", group))
        if "StrikeSpreads" in fields:
            _numbers(fields["StrikeSpreads"], atm=True)
    elif group == "CapFloorVolatilities":
        _numbers(_required(fields, "Strikes", group), empty=True, atm=True)
        for name in ("AdjustOptionletPillars", "UseCapAtm"):
            if _flag(fields, name):
                raise ValueError(f"{group}/{name}: nondefault native optionlet wrapper is outside canonical scope")
    elif "Surface" in fields:
        _surface(fields["Surface"], attr="name" if group == "EquityVolatilities" else "ccyPair", selectors=names)


def _daycount(node: ET.Element, *, named=False) -> None:
    if named and node.get("name", ""):
        raise ValueError("nondefault commodity day-count keys are outside canonical scope")
    day_counter(_text(node, attributes={"name"} if named else frozenset()))


def _commodity(node: ET.Element) -> None:
    if node.tag == "Commodities":
        fields = _nodes(node, {"Names", "Simulate", "Tenors", "DayCounters"})
        _names(_required(fields, "Names", node.tag), "Name")
        _flag(fields, "Simulate")
        _periods(_required(fields, "Tenors", node.tag), empty=True)
        if "DayCounters" in fields:
            _daycount(_required(_nodes(fields["DayCounters"], {"DayCounter"}),
                                "DayCounter", node.tag), named=True)
    else:
        fields = _nodes(node, {"Names", "Simulate", "ReactionToTimeDecay", "DayCounter", "SimulateATMOnly"})
        _required(fields, "Simulate", node.tag)
        if _flag(fields, "Simulate") or "SimulateATMOnly" in fields and not _flag(fields, "SimulateATMOnly"):
            raise ValueError("active commodity volatility scenario wrappers are outside canonical scope")
        if _scalar(fields, "ReactionToTimeDecay") not in _DECAY:
            raise ValueError("CommodityVolatilities: unknown or missing native ReactionToTimeDecay")
        if "DayCounter" in fields:
            _daycount(fields["DayCounter"])
        names = _required(fields, "Names", node.tag)
        _nodes(names, {"Name"}, repeat={"Name"})
        ids = set()
        for obj in names:
            fields = _nodes(obj, {"Expiries", "Moneyness"}, attrs={"id"})
            key = _literal(obj.get("id", ""), f"{node.tag}/Names/@id")
            if key in ids:
                raise ValueError(f"duplicate native commodity volatility key {key!r}")
            ids.add(key)
            _periods(_required(fields, "Expiries", node.tag))
            if "Moneyness" in fields:
                _numbers(fields["Moneyness"], empty=True, positive=True)
        if not ids:
            raise ValueError("CommodityVolatilities: names must be explicit and nonempty")


def _credit(node, simulation_role, default_role) -> None:
    fields = _nodes(node, {"Names", "Tenors", "SimulateSurvivalProbabilities", "SimulateRecoveryRates",
                           "Extrapolation"})
    names = _names(_required(fields, "Names", node.tag), "Name", empty=True)
    _periods(_required(fields, "Tenors", node.tag))
    for flag in ("SimulateSurvivalProbabilities", "SimulateRecoveryRates"):
        _flag(fields, flag)
    if _scalar(fields, "Extrapolation", "FlatFwd") not in {"FlatFwd", "FlatZero"}:
        raise ValueError("DefaultCurves: unknown native extrapolation")
    if not names:
        return
    scope = simulation_role.objects["DefaultCurves"]
    default = default_role.objects["DefaultCurves"]
    for name in names:
        reference = scope.values.get(name)
        if not reference:
            raise ValueError(f"DefaultCurves: missing native survival/recovery source {name!r} "
                             f"in selected role {scope.selected_id!r} or default")
        if reference != default.values.get(name):
            raise ValueError(f"DefaultCurves: scenario survival/recovery {name!r} binds a non-default source")
    # Both wrappers are looked up when names are present, regardless of
    # Simulate flags. Static input hazards/LGD cannot witness those outputs.
    raise ValueError(f"DefaultCurves: named scenario survival/recovery wrappers are not covered by static XVA: {names}")


def _live_yield_keys(keys, *, assembly, simulation, section) -> bool:
    selected = simulation.selector.objects[section].values
    ccs = assembly.ccs_calibration_market
    return all(
        (reference := selected.get(key)) is not None
        and (reference in assembly.available_curves
             or ccs is not None and ccs.curve_for(section, reference) is not None)
        for key in keys
    )


def _rates(fields, *, assembly, simulation) -> None:
    base = _literal(_text(_required(fields, "BaseCurrency", "Market")), "BaseCurrency", pattern=_CURRENCY)
    currencies = _names(_required(fields, "Currencies", "Market"), "Currency", pattern=_CURRENCY)
    factor_ccys = tuple(factor.split(":", 1)[1] for factor in assembly.simulation_source.factor_order
                        if factor.startswith("IR:"))
    if (currencies != factor_ccys or base != currencies[0]
            or not _live_yield_keys(currencies, assembly=assembly, simulation=simulation,
                                    section="DiscountingCurves")):
        raise ValueError("scenario discount currencies cannot be bound to the exact active model/rate sources")
    curves = _required(fields, "YieldCurves", "Market")
    config = _required(_nodes(curves, {"Configuration"}), "Configuration", curves.tag)
    yield_fields = _nodes(config, {"Tenors", "Interpolation", "Extrapolation"})
    tenors = _required(yield_fields, "Tenors", config.tag)
    _periods(tenors)
    source = assembly.simulation_source
    if tuple(x.strip() for x in _text(tenors).split(",")) != source.curve_tenors:
        raise ValueError("default scenario yield tenor settings differ from the bound source")
    if _scalar(yield_fields, "Interpolation", "LogLinear") not in {"LogLinear", "LinearZero"}:
        raise ValueError("YieldCurves: unknown native interpolation")
    extrapolation = _scalar(yield_fields, "Extrapolation", "FlatFwd")
    if extrapolation not in {"FlatFwd", "FlatZero"}:
        source_boolean(extrapolation, "yield Extrapolation compatibility alias")

    indices = _names(fields["Indices"], "Index", empty=True) if "Indices" in fields else ()
    if not _live_yield_keys(indices, assembly=assembly, simulation=simulation, section="IndexForwardingCurves"):
        raise ValueError("scenario index keys lack exact built simulation projection curves")
    if "AggregationScenarioDataIndices" in fields and (
            set(_names(fields["AggregationScenarioDataIndices"], "Index", empty=True)) - set(indices)):
        raise ValueError("aggregation index keys are not covered by the native scenario index list")
    if "AggregationScenarioDataCurrencies" in fields and (
            set(_names(fields["AggregationScenarioDataCurrencies"], "Currency", empty=True,
                       pattern=_CURRENCY)) - set(currencies)):
        raise ValueError("aggregation currency keys are not covered by native scenario currencies")
    swaps = fields.get("SwapIndices")
    if swaps is not None:
        _nodes(swaps, {"SwapIndex"}, repeat={"SwapIndex"})
        seen = set()
        mappings = simulation.selector.objects["SwapIndexCurves"].values
        for entry in swaps:
            item = _nodes(entry, {"Name", "DiscountingIndex"})
            name = _literal(_text(_required(item, "Name", entry.tag)), "SwapIndex/Name")
            discount = _literal(_text(_required(item, "DiscountingIndex", entry.tag)), "SwapIndex/DiscountingIndex")
            if name in seen or mappings.get(name) != discount or discount not in indices:
                raise ValueError(f"unbound or duplicate native scenario swap index {name!r}")
            seen.add(name)


def validate_native_scenario_market(market: ET.Element, *, assembly, default_role) -> None:
    """Cover every admitted field, never treat ignored nested XML as evidence."""
    fields = _nodes(market, _MARKET)
    simulation = assembly.roles["simulation"]
    _rates(fields, assembly=assembly, simulation=simulation)
    if "DefaultCurves" in fields:
        _credit(fields["DefaultCurves"], simulation.selector, default_role)
    for group in _VOL_KEYS:
        if group in fields:
            _volatility(fields[group])
    if "Equities" in fields:
        equity = _nodes(fields["Equities"], {"Names", "SimulateDividendYield", "DividendTenors"})
        _names(_required(equity, "Names", "Equities"), "Name")
        if _flag(equity, "SimulateDividendYield"):
            raise ValueError("simulated equity dividend yield is outside canonical scope")
        _periods(_required(equity, "DividendTenors", "Equities"))
    for group in ("Commodities", "CommodityVolatilities"):
        if group in fields:
            _commodity(fields[group])
