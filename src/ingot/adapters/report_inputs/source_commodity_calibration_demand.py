"""Resolve bounded, actual ORE commodity market demand for calibration evidence."""
from __future__ import annotations

from dataclasses import dataclass
from xml.etree import ElementTree as ET


@dataclass(frozen=True, slots=True, order=True)
class CommodityDemand:
    section: str
    configuration: str
    name: str


def _names(root: ET.Element, path: str, *, attr: str | None = None) -> set[str]:
    values = tuple((node.get(attr) if attr else node.text) or "" for node in root.findall(path))
    names = {value.strip() for value in values}
    if "" in names or len(values) != len(names):
        raise ValueError(f"empty or duplicate commodity names in {path}")
    return names


def commodity_demands(
    simulation: ET.Element, *, market_configuration: str,
) -> tuple[CommodityDemand, ...]:
    """CommoditySchwartz asks for both objects; simulation names ask by kind."""
    model = _names(simulation, "./CrossAssetModel/Commodities/Commodity")
    if model:
        models = _names(simulation, "./CrossAssetModel/CommodityModels/CommoditySchwartz", attr="name")
        if model - models and "default" not in models:
            raise ValueError("selected commodity factor does not have a CommoditySchwartz model")
    prices = _names(simulation, "./Market/Commodities/Names/Name")
    vols = _names(simulation, "./Market/CommodityVolatilities/Names/Name", attr="id")
    # The initial market loads explicitly requested vol objects even when
    # CommodityVolatilities/Simulate is false. Models use the default role.
    return tuple(sorted({
        *(CommodityDemand(section, "default", name) for section in
          ("CommodityCurves", "CommodityVolatilities") for name in model),
        *(CommodityDemand("CommodityCurves", market_configuration, name) for name in prices),
        *(CommodityDemand("CommodityVolatilities", market_configuration, name) for name in vols),
    }))


def commodity_reference(market: ET.Element, demand: CommodityDemand) -> str:
    """Resolve the default physical mapping; do not guess non-default overrides."""
    selector = [node for node in market.findall("Configuration")
                if node.get("id") == demand.configuration]
    if len(selector) > 1:
        raise ValueError("duplicate selected commodity TodayMarket configuration")
    for node in selector:
        overrides = node.findall(f"./{demand.section}Id")
        if len(overrides) > 1 or any((item.text or "").strip() not in {"", "default"} for item in overrides):
            raise ValueError("non-default source commodity market mappings are outside scope")
    maps = market.findall(f"./{demand.section}[@id='default']")
    items = [node for table in maps for node in table
             if node.get("name") == demand.name]
    expected = "CommodityCurve" if demand.section == "CommodityCurves" else "CommodityVolatility"
    if len(maps) != 1 or len(items) != 1 or items[0].tag != expected:
        raise ValueError("missing or ambiguous selected commodity TodayMarket mapping")
    reference = (items[0].text or "").strip()
    prefix = "Commodity" if demand.section == "CommodityCurves" else "CommodityVolatility"
    parts = reference.split("/")
    if len(parts) != 3 or parts[0] != prefix or not all(parts):
        raise ValueError("unsupported selected commodity physical curve reference")
    return reference
