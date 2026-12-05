"""Fail-closed raw ORE MM futures segment selector."""
from __future__ import annotations

from datetime import date
from math import isfinite
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_input import UnsupportedInputError
from ingot.market_builders.futures import FutureQuote, build_imm_future_snapshot


_QUOTE = re.compile(r"MM_FUTURE/PRICE/(EUR|GBP|USD)/(\d{4})-(\d{2})/([^/]+)/3M")


def _fields(node: ET.Element, allowed: set[str], required: set[str], scope: str) -> None:
    tags = [child.tag for child in node]
    if (len(tags) != len(set(tags)) or set(tags) - allowed or required - set(tags)
            or node.attrib):
        raise UnsupportedInputError(f"unsupported or duplicate {scope} field")


def _xml(path: Path) -> ET.Element:
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise UnsupportedInputError("ORE segment input must be a regular XML file")
    return ET.parse(source).getroot()


def build_raw_ore_imm_futures_segment(curve_config_file: Path,
                                      conventions_file: Path,
                                      market_file: Path, *,
                                      curve_id: str, asof: date) -> dict:
    """Select one pure ORE Future curve, retaining source IDs and price units.

    ORE configurations combining deposit, swap or basis segments require a
    common multi-helper bootstrap and are deliberately outside this selector.
    """
    if type(asof) is not date or not curve_id:
        raise ValueError("explicit asof and curve_id are required")
    config = _xml(curve_config_file)
    nodes = [node for node in config.findall("./YieldCurves/YieldCurve")
             if (node.findtext("CurveId") or "").strip() == curve_id]
    if len(nodes) != 1:
        raise UnsupportedInputError("ORE curve ID must select exactly one yield curve")
    node = nodes[0]
    _fields(node, {"CurveId", "CurveDescription", "Currency", "DiscountCurve", "Segments",
                   "InterpolationVariable", "InterpolationMethod", "YieldCurveDayCounter", "Tolerance"},
            {"CurveId", "Currency", "DiscountCurve", "Segments", "InterpolationVariable",
             "InterpolationMethod", "YieldCurveDayCounter"}, "future curve")
    tolerance = node.findtext("Tolerance")
    if tolerance is not None:
        try:
            parsed_tolerance = float(tolerance)
        except ValueError as exc:
            raise UnsupportedInputError("invalid futures bootstrap tolerance") from exc
        if not isfinite(parsed_tolerance) or not 0 < parsed_tolerance <= 1e-10:
            raise UnsupportedInputError("unsupported futures bootstrap tolerance")
    if (node.findtext("Currency") or "").strip() != "USD":
        raise UnsupportedInputError("only the pinned USD ED futures segment is supported")
    segments = list(node.findall("./Segments/*"))
    if len(segments) != 1 or segments[0].tag != "Simple" or segments[0].findtext("Type") != "Future":
        raise UnsupportedInputError("only a pure MM Future segment is supported")
    segment = segments[0]
    _fields(segment, {"Type", "Quotes", "Conventions", "ProjectionCurve", "PillarChoice"},
            {"Type", "Quotes", "Conventions", "ProjectionCurve"}, "future segment")
    if segment.find("PillarChoice") is not None:
        raise UnsupportedInputError("explicit futures PillarChoice is unsupported")
    quotes_node = segment.find("Quotes")
    if quotes_node is None or quotes_node.attrib or any(child.tag != "Quote" for child in quotes_node):
        raise UnsupportedInputError("unsupported futures Quotes field")
    if ((node.findtext("DiscountCurve") or "").strip() != curve_id
            or (segment.findtext("ProjectionCurve") or "").strip() != curve_id
            or (node.findtext("InterpolationVariable") or "").strip() != "Discount"
            or (node.findtext("InterpolationMethod") or "").strip() != "LogLinear"):
        raise UnsupportedInputError("future curve direction, discounting or interpolation differs")
    clock = (node.findtext("YieldCurveDayCounter") or "").strip()
    clock = {"A365": "A365F", "A365F": "A365F", "A360": "A360"}.get(clock)
    if clock is None:
        raise UnsupportedInputError("unsupported ORE futures curve day count")
    convention_id = (segment.findtext("Conventions") or "").strip()
    convention = [c for c in _xml(conventions_file).findall("./Future")
                  if (c.findtext("Id") or "").strip() == convention_id]
    if len(convention) != 1:
        raise UnsupportedInputError("future convention must resolve one named index and IMM rule")
    _fields(convention[0], {"Id", "Index"}, {"Id", "Index"}, "Future convention")
    index_name = (convention[0].findtext("Index") or "").strip()
    if index_name != curve_id:
        raise UnsupportedInputError("future convention index differs from selected projection curve")
    market = Path(market_file)
    if market.is_symlink() or not market.is_file():
        raise UnsupportedInputError("ORE market input must be a regular file")
    values = {}
    for line in market.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 3:
            raise UnsupportedInputError("invalid ORE market quote row")
        try:
            quote_date = date.fromisoformat(fields[0])
            value = float(fields[2])
        except ValueError as exc:
            raise UnsupportedInputError("invalid ORE market date or quote") from exc
        if quote_date != asof or not isfinite(value) or fields[1] in values:
            raise UnsupportedInputError("market quote date, value or ID is invalid")
        values[fields[1]] = value
    quotes = []
    for qnode in segment.findall("./Quotes/Quote"):
        quote_id = (qnode.text or "").strip()
        match = _QUOTE.fullmatch(quote_id)
        if (match is None or match.group(1) != node.findtext("Currency")
                or (match.group(1), match.group(4)) != ("USD", "ED")
                or qnode.attrib or quote_id not in values):
            raise UnsupportedInputError("unsupported future quote ID, unit, exchange or missing value")
        year, month = int(match.group(2)), int(match.group(3))
        if not 1 <= month <= 12:
            raise UnsupportedInputError("invalid future expiry month")
        # Select the third Wednesday explicitly, then verify IMM status.
        first = date(year, month, 1)
        first_wednesday = 1 + (2 - first.weekday()) % 7
        imm = date(year, month, first_wednesday + 14)
        if not ql.IMM.isIMMdate(ql.Date(imm.day, imm.month, imm.year), False):
            raise UnsupportedInputError("resolved future expiry is not IMM")
        quotes.append(FutureQuote(quote_id, index_name, imm, values[quote_id]))
    if not quotes:
        raise UnsupportedInputError("future segment has no quotes")
    if set(values) != {quote.quote_id for quote in quotes}:
        raise UnsupportedInputError("market quote IDs differ from selected futures segment")
    return build_imm_future_snapshot(asof, tuple(quotes), index_name=index_name,
                                     curve_day_count=clock)


def reject_unsupported_ore_basis_segment(curve_config_file: Path, *, curve_id: str) -> None:
    """Identify ORE tenor-basis segments that need a different helper contract."""
    config = _xml(curve_config_file)
    nodes = [node for node in config.findall("./YieldCurves/YieldCurve")
             if (node.findtext("CurveId") or "").strip() == curve_id]
    if len(nodes) != 1:
        raise UnsupportedInputError("ORE curve ID must select exactly one yield curve")
    basis = nodes[0].findall("./Segments/TenorBasis")
    if not basis:
        raise UnsupportedInputError("selected curve has no ORE tenor basis segment")
    kind = (basis[0].findtext("Type") or "").strip()
    raise UnsupportedInputError(
        f"ORE {kind} uses TenorBasisSwapHelper with contractual frequency, "
        "spread and projection options; this IborIborBasisSwapRateHelper adapter "
        "does not claim an equivalent raw ORE bootstrap")


__all__ = ["build_raw_ore_imm_futures_segment", "reject_unsupported_ore_basis_segment"]
