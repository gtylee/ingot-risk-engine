"""Source definition union for the stand-alone CSV loader, not trade demand."""
from __future__ import annotations

from dataclasses import dataclass
from xml.etree import ElementTree as ET

from ingot.adapters.ore_market_selection import OBJECTS
from ingot.adapters.market_inputs.ore_loader_quote_recipes import quote_selectors


_OBJECTS = {
    **OBJECTS,
    "ZeroInflationIndexCurves": ("ZeroInflationIndexCurve", "name"),
    "YYInflationIndexCurves": ("YYInflationIndexCurve", "name"),
    "YieldVolatilities": ("YieldVolatility", "name"),
    "CDSVolatilities": ("CDSVolatility", "name"),
    "YYInflationCapFloorVolatilities": ("YYInflationCapFloorVolatility", "name"),
    "ZeroInflationCapFloorVolatilities": ("ZeroInflationCapFloorVolatility", "name"),
    "Securities": ("Security", "name"),
    "BaseCorrelations": ("BaseCorrelation", "name"),
    "CommodityCurves": ("CommodityCurve", "name"),
    "CommodityVolatilities": ("CommodityVolatility", "name"),
    "Correlations": ("Correlation", "name"),
}
_SPEC = {
    "DiscountingCurves": "Yield", "YieldCurves": "Yield", "IndexForwardingCurves": "Yield",
    "ZeroInflationIndexCurves": "Inflation", "YYInflationIndexCurves": "Inflation",
    "FxSpots": "FX", "FxVolatilities": "FXVolatility", "SwaptionVolatilities": "SwaptionVolatility",
    "YieldVolatilities": "YieldVolatility", "CapFloorVolatilities": "CapFloorVolatility",
    "CDSVolatilities": "CDSVolatility", "DefaultCurves": "Default",
    "YYInflationCapFloorVolatilities": "InflationCapFloorVolatility",
    "ZeroInflationCapFloorVolatilities": "InflationCapFloorVolatility",
    "EquityCurves": "Equity", "EquityVolatilities": "EquityVolatility", "Securities": "Security",
    "BaseCorrelations": "BaseCorrelation", "CommodityCurves": "Commodity",
    "CommodityVolatilities": "CommodityVolatility", "Correlations": "Correlation",
}
_CONFIG_SECTION = {
    "Yield": ("YieldCurves", "YieldCurve"),
    "Inflation": ("InflationCurves", "InflationCurve"),
    "FXVolatility": ("FXVolatilities", "FXVolatility"),
    "SwaptionVolatility": ("SwaptionVolatilities", "SwaptionVolatility"),
    "YieldVolatility": ("YieldVolatilities", "YieldVolatility"),
    "CapFloorVolatility": ("CapFloorVolatilities", "CapFloorVolatility"),
    "CDSVolatility": ("CDSVolatilities", "CDSVolatility"),
    "Default": ("DefaultCurves", "DefaultCurve"),
    "InflationCapFloorVolatility": ("InflationCapFloorVolatilities", "InflationCapFloorVolatility"),
    "Equity": ("EquityCurves", "EquityCurve"),
    "EquityVolatility": ("EquityVolatilities", "EquityVolatility"),
    "Security": ("Securities", "Security"),
    "BaseCorrelation": ("BaseCorrelations", "BaseCorrelation"),
    "Commodity": ("CommodityCurves", "CommodityCurve"),
    "CommodityVolatility": ("CommodityVolatilities", "CommodityVolatility"),
    "Correlation": ("Correlations", "Correlation"),
}
# CurveSpec's names are case sensitive. A logical object type does not replace
# the referenced physical CurveSpec (e.g. the two CPI sections share Inflation).
_TWO_PART = frozenset({"Security", "BaseCorrelation", "CDSVolatility", "Correlation"})


@dataclass(frozen=True, slots=True)
class LoaderMarketMappings:
    specs: frozenset[tuple[str, ...]]
    default_equity_names: frozenset[str]


def _text(node: ET.Element) -> str:
    return (node.text or "").strip()


def _role_map(node: ET.Element) -> dict[str, str]:
    choices: dict[str, str] = {}
    for child in node:
        section = child.tag.removesuffix("Id")
        if (child.tag != section + "Id" or section not in _OBJECTS or section in choices
                or child.attrib or len(child) or not _text(child)):
            raise ValueError(f"unrepresented loader TodayMarket selector {child.tag!r}")
        choices[section] = _text(child)
    return choices


def _object_map(node: ET.Element) -> dict[str, str]:
    child_tag, key = _OBJECTS[node.tag]
    names: dict[str, str] = {}
    for child in node:
        keys = {key, "currency"} if node.tag in {"SwaptionVolatilities", "CapFloorVolatilities"} else {key}
        logical = child.get(key, child.get("currency", "")).strip()
        if node.tag == "SwapIndexCurves":
            valid_fields = (len(child) == 1 and child[0].tag == "Discounting"
                            and not child[0].attrib and not len(child[0]) and bool(_text(child[0])))
        else:
            valid_fields = not len(child) and bool(_text(child))
        if (child.tag != child_tag or len(child.attrib) != 1
                or not set(child.attrib) <= keys or not logical or not valid_fields or logical in names):
            raise ValueError(f"ambiguous loader {node.tag} entry")
        names[logical] = _text(child)
    return names


def _physical_spec(section: str, raw: str) -> tuple[str, ...]:
    parts = tuple(raw.split("/"))
    family = _SPEC[section]
    count = 2 if family in _TWO_PART else 4 if family == "FXVolatility" else 3
    if len(parts) != count or parts[0] != family or not all(parts):
        raise ValueError(f"unrepresented loader {section} curve spec {raw!r}")
    return parts


def read_loader_market_mappings(root: ET.Element) -> LoaderMarketMappings:
    """Resolve all declared configurations as native TodayMarket::curveSpecs."""
    if root.tag != "TodaysMarket" or root.attrib:
        raise ValueError("loader requires ordinary TodaysMarket XML")
    configurations: dict[str, dict[str, str]] = {}
    sections: dict[tuple[str, str], dict[str, str]] = {}
    for node in root:
        identifier = node.get("id", "default").strip()
        if set(node.attrib) - {"id"} or not identifier:
            raise ValueError(f"invalid loader TodayMarket {node.tag} section identifier")
        if node.tag == "Configuration":
            if "id" not in node.attrib or identifier in configurations:
                raise ValueError(f"ambiguous loader market configuration {identifier!r}")
            configurations[identifier] = _role_map(node)
        elif node.tag in _OBJECTS:
            key = node.tag, identifier
            if key in sections:
                raise ValueError(f"ambiguous loader market object mapping {key}")
            sections[key] = _object_map(node)
        else:
            raise ValueError(f"unrepresented loader market section {node.tag!r}")
    if not sections:
        raise ValueError("native loader has no TodayMarket objects")
    default = configurations.setdefault("default", {})
    specs = frozenset(
        _physical_spec(section, raw)
        for choices in configurations.values()
        for section in _SPEC
        for raw in sections.get((section, choices.get(section, default.get(section, "default"))), {}).values()
    )
    equity_names = sections.get(("EquityCurves", default.get("EquityCurves", "default")), {})
    return LoaderMarketMappings(specs, frozenset(equity_names))


def require_loader_curve_document(curve_config: ET.Element) -> None:
    """Validate the common document, before lazily interpreting quote recipes."""
    if curve_config.tag != "CurveConfiguration":
        raise ValueError("loader requires ordinary CurveConfiguration XML")
    # CurveConfigurations::getNode reads the required CurveId eagerly;
    # recipe-specific interpretation is deferred until native demand.
    for section, child in (*_CONFIG_SECTION.values(), ("FXSpots", "FXSpot")):
        group = curve_config.find(section)
        if group is not None:
            for node in group.findall(child):
                identifier = node.find("CurveId")
                if identifier is None:
                    raise ValueError(f"loader curve definition in {section} lacks CurveId")


def build_loader_quote_selectors(
    mappings: LoaderMarketMappings, curve_config: ET.Element,
) -> frozenset[str]:
    """Native minimalCurveConfig quote closure, including dormant market roles."""
    if curve_config.attrib:
        raise ValueError("unrepresented ORE loader CurveConfiguration attributes")
    inventory: dict[tuple[str, str], ET.Element] = {}
    families = {section: (family, tag) for family, (section, tag) in _CONFIG_SECTION.items()}
    for node in curve_config:
        if node.tag in families:
            family, tag = families[node.tag]
            for child in node:
                ids = child.findall("CurveId")
                if child.tag != tag or len(ids) != 1 or len(ids[0]) or ids[0].attrib or not _text(ids[0]):
                    raise ValueError(f"ambiguous loader curve definition in {node.tag}")
                key = family, _text(ids[0])
                if key in inventory:
                    raise ValueError(f"ambiguous loader curve definition {key}")
                inventory[key] = child
    result: set[str] = set()
    for spec in sorted(mappings.specs):
        family, *coords = spec
        if family == "FX":
            unit, counter = coords
            result.update((f"FX/RATE/{unit}/{counter}", f"FX/RATE/{counter}/{unit}"))
        elif (node := inventory.get((family, coords[-1]))) is not None:
            result.update(quote_selectors(family, coords[-1], node))
        # Native minimalCurveConfig omits absent curve configurations. It
        # still loads quotes for the other mapped objects and doesn't invent
        # a default source for this one.
    return frozenset(result)
