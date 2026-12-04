"""Internal simulation XML reader helpers."""
from __future__ import annotations

from math import isfinite
import xml.etree.ElementTree as ET
from ingot.ore_definitions.types import MarketDefinition, MarketNodeTenors, XmlElementRecord, YieldCurveConfiguration, PeriodSpec
from ingot.ore_definitions._xml_common import SimulationXmlError, _children, _one, _text, _check_children, _check_attributes, _parse_list_text, _parse_float_list, parse_period
from ingot.ore_definitions._model import _currency


_MARKET_FIELDS = {
    "BaseCurrency", "Currencies", "BenchmarkCurves", "YieldCurves", "Indices",
    "SwapIndices", "FxRates", "SwaptionVolatilities", "YieldVolatilities",
    "Correlations", "CapFloorVolatilities", "YYCapFloorVolatilities",
    "CPICapFloorVolatilities", "DefaultCurves", "Equities", "CDSVolatilities",
    "FxVolatilities", "EquityVolatilities", "ZeroInflationIndexCurves",
    "YYInflationIndexCurves", "AggregationScenarioDataIndices",
    "AggregationScenarioDataCurrencies", "Securities", "CPRs",
    "BaseCorrelations", "Commodities", "CommodityVolatilities", "CreditStates",
    "AggregationScenarioDataCreditStates", "AggregationScenarioDataSurvivalWeights",
    "CurveAlgebra",
}
_VOLATILITY_SECTIONS = {
    "SwaptionVolatilities", "YieldVolatilities", "CapFloorVolatilities",
    "YYCapFloorVolatilities", "CPICapFloorVolatilities", "CDSVolatilities",
    "FxVolatilities", "EquityVolatilities", "CommodityVolatilities",
}

def _record_element(node: ET.Element) -> XmlElementRecord:
    return XmlElementRecord(
        name=node.tag,
        text=(node.text or "").strip(),
        attributes=tuple(sorted((str(key), str(value)) for key, value in node.attrib.items())),
        children=tuple(_record_element(child) for child in _children(node)),
    )


def _periods_from_text(text: str, label: str) -> tuple[PeriodSpec, ...]:
    periods: list[PeriodSpec] = []
    for raw in text.split(","):
        value = raw.strip()
        if value:
            try:
                periods.append(parse_period(value))
            except SimulationXmlError as exc:
                raise SimulationXmlError(f"{label}: {exc}") from exc
    return tuple(periods)


def _market_vol_tenors(node: ET.Element, section: str) -> tuple[MarketNodeTenors, ...]:
    found: list[MarketNodeTenors] = []
    period_fields = {"Tenors", "Expiries", "Terms"}

    def visit(parent: ET.Element) -> None:
        for child in _children(parent):
            if child.tag in period_fields:
                coordinate = (
                    child.attrib.get("key") or child.attrib.get("ccy")
                    or child.attrib.get("currency") or ""
                )
                periods = _periods_from_text(
                    child.text or "", f"Market/{section}/{child.tag}",
                )
                if periods:
                    found.append(MarketNodeTenors(section, coordinate, child.tag, periods))
            visit(child)

    visit(node)
    return tuple(found)


def _parse_market(node: ET.Element) -> MarketDefinition:
    _check_children(node, _MARKET_FIELDS)
    base_currency_text = _text(node, "BaseCurrency")
    base_currency = (
        _currency(base_currency_text, "Market/BaseCurrency")
        if base_currency_text else None
    )

    currencies_node = _one(node, "Currencies")
    currencies: tuple[str, ...] = ()
    if currencies_node is not None:
        _check_children(currencies_node, {"Currency"}, repeatable=frozenset({"Currency"}))
        currencies = tuple(
            _currency((item.text or "").strip(), "Market/Currencies/Currency")
            for item in _children(currencies_node, "Currency")
        )
        if len(set(currencies)) != len(currencies):
            raise SimulationXmlError("Market/Currencies entries must be unique")

    curve_configurations: list[YieldCurveConfiguration] = []
    default_interpolation = None
    default_extrapolation = None
    yield_curves = _one(node, "YieldCurves")
    if yield_curves is not None:
        _check_children(yield_curves, {"Configuration"}, repeatable=frozenset({"Configuration"}))
        labels: set[str] = set()
        for config in _children(yield_curves, "Configuration"):
            _check_attributes(config, {"curve"})
            _check_children(
                config, {"Tenors", "Interpolation", "Extrapolation"},
                repeatable=frozenset({"Tenors"}),
            )
            label = (config.attrib.get("curve") or "").strip() or "default"
            if label in labels:
                raise SimulationXmlError(f"duplicate YieldCurves configuration for {label!r}")
            labels.add(label)
            tenors = tuple(
                parse_period(value) for value in _parse_list_text(config, "Tenors")
            )
            interpolation = _text(config, "Interpolation")
            extrapolation = _text(config, "Extrapolation")
            if label == "default":
                default_interpolation = interpolation
                default_extrapolation = extrapolation
            curve_configurations.append(YieldCurveConfiguration(
                label, tenors, interpolation, extrapolation,
            ))

    indices: tuple[str, ...] = ()
    indices_node = _one(node, "Indices")
    if indices_node is not None:
        _check_children(indices_node, {"Index"}, repeatable=frozenset({"Index"}))
        indices = tuple((item.text or "").strip() for item in _children(indices_node, "Index"))
        if any(not index for index in indices) or len(set(indices)) != len(indices):
            raise SimulationXmlError("Market/Indices must contain unique, non-empty names")

    swap_indices: dict[str, str] = {}
    swap_indices_node = _one(node, "SwapIndices")
    if swap_indices_node is not None:
        _check_children(
            swap_indices_node, {"SwapIndex"}, repeatable=frozenset({"SwapIndex"}),
        )
        for item in _children(swap_indices_node, "SwapIndex"):
            _check_children(item, {"Name", "DiscountingIndex"})
            name = _text(item, "Name", required=True)
            discounting = _text(item, "DiscountingIndex", required=True)
            if name in swap_indices:
                raise SimulationXmlError(f"duplicate SwapIndex {name!r}")
            swap_indices[name] = discounting

    volatility_tenors: list[MarketNodeTenors] = []
    for section in sorted(_VOLATILITY_SECTIONS):
        section_node = _one(node, section)
        if section_node is not None:
            volatility_tenors.extend(_market_vol_tenors(section_node, section))

    return MarketDefinition(
        base_currency=base_currency,
        currencies=currencies,
        yield_curve_configurations=tuple(curve_configurations),
        default_interpolation=default_interpolation,
        default_extrapolation=default_extrapolation,
        indices=indices,
        swap_indices=swap_indices,
        volatility_node_tenors=tuple(volatility_tenors),
        recorded_data=tuple(_record_element(child) for child in _children(node)),
    )
