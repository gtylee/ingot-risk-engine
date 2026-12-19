"""Resolve configured cross-gamma projection dependencies."""
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.sensitivity.types import UnsupportedSensitivityError


def cross_gamma_index_dependencies(sensitivity_file: Path, currencies: set[str],
                                    indices: set[str]) -> set[str]:
    """Include configured projection axes used by selected cross-gamma filters."""
    source = ET.parse(sensitivity_file).getroot()
    pairs = tuple(tuple(part.strip() for part in (item.text or "").split(","))
                  for item in source.findall("./CrossGammaFilter/Pair"))
    candidates = {node.get("index", "") for node in source.findall("./IndexCurves/IndexCurve")}
    candidates = {name for name in candidates if name.split("-", 1)[0] in currencies}
    result = set(indices)
    while True:
        selected = {f"DiscountCurve/{ccy}" for ccy in currencies} | {
            f"IndexCurve/{index}" for index in result}
        additional = set()
        for pair in pairs:
            if len(pair) != 2:
                raise UnsupportedSensitivityError("invalid configured cross-gamma pair")
            for left, right in (pair, pair[::-1]):
                if any(item.startswith(left) for item in selected):
                    additional.update(name for name in candidates if f"IndexCurve/{name}".startswith(right))
        if additional <= result:
            return result
        result.update(additional)
