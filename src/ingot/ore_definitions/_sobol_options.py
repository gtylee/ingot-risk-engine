"""Pinned ORE ScenarioGeneratorData reader values; not a stream capability claim."""
import xml.etree.ElementTree as ET
from ._xml_common import SimulationXmlError, _text

_ORDERINGS = {"Factors", "Steps", "Diagonal"}
_DIRECTIONS = {"Unit", "Jaeckel", "SobolLevitan", "SobolLevitanLemieux",
               "JoeKuoD5", "JoeKuoD6", "JoeKuoD7", "Kuo", "Kuo2", "Kuo3"}


def sobol_options(node: ET.Element) -> tuple[str, str]:
    def option(name: str, default: str, choices: set[str]) -> str:
        value = _text(node, name, default=default)
        if value not in choices:
            raise SimulationXmlError(f"unknown {name} {value!r}")
        return value

    return option("Ordering", "Steps", _ORDERINGS), option("DirectionIntegers", "JoeKuoD7", _DIRECTIONS)
