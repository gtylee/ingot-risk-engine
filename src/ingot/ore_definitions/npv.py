"""Parser for the bounded ORE NPV analytic report parameters.

The recognized names and defaults follow pinned Engine
``bf423b2bf`` (``OREAnalytics/orea/app/oreapp.cpp`` and
``inputparameters.hpp``). This parses report configuration only; it does not
price trades or route reports through the CLI.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import xml.etree.ElementTree as ET


class NpvXmlError(ValueError):
    """Malformed or unsupported NPV report configuration."""


@dataclass(frozen=True, slots=True)
class NpvReportConfig:
    """The NPV parameters that control the NPV and extra-results reports."""

    active: bool = False
    base_currency: str | None = None
    output_file_name: str | None = None
    additional_results: bool = False
    additional_results_report_precision: int = 6

    @property
    def resolved_output_file_name(self) -> str:
        """Native OutputFileNameMap fallback for the regular NPV CSV."""
        return self.output_file_name or "npv.csv"


_PARAMETERS = {
    "active", "baseCurrency", "outputFileName", "additionalResults",
    "additionalResultsReportPrecision",
}
_BOOL_VALUES = {
    "Y": True, "YES": True, "TRUE": True, "True": True, "true": True, "1": True,
    "N": False, "NO": False, "FALSE": False, "False": False, "false": False, "0": False,
}
_CURRENCY = re.compile(r"[A-Z]{3}\Z")
_INTEGER = re.compile(r"[+]?[0-9]+\Z")


def _xml_root(source: str | Path | ET.Element) -> ET.Element:
    try:
        if isinstance(source, ET.Element):
            return source
        if isinstance(source, Path):
            return ET.parse(source).getroot()
        if isinstance(source, str) and source.lstrip().startswith("<"):
            return ET.fromstring(source)
        if isinstance(source, str):
            return ET.parse(Path(source)).getroot()
        raise TypeError("expected XML text, a path, or an Element")
    except (ET.ParseError, OSError, TypeError, ValueError) as exc:
        raise NpvXmlError(f"could not read NPV XML: {exc}") from exc


def _select_npv_analytic(root: ET.Element) -> ET.Element:
    if root.tag == "Analytic":
        candidates = [root] if (root.get("type") or "").casefold() == "npv" else []
    else:
        candidates = [node for node in root.iter("Analytic")
                      if (node.get("type") or "").casefold() == "npv"]
    if len(candidates) != 1:
        raise NpvXmlError(f"XML must contain exactly one NPV Analytic; found {len(candidates)}")
    return candidates[0]


def _parse_bool(value: str, name: str) -> bool:
    # Match the pinned ORE parser's accepted spellings, after trimming XML
    # whitespace. In particular, variants such as "y" and "Yes" are not
    # accepted by ORE's parseBool().
    try:
        return _BOOL_VALUES[value]
    except KeyError as exc:
        raise NpvXmlError(f"npv/{name} has unsupported ORE boolean {value!r}") from exc


def parse_npv_report_config(source: str | Path | ET.Element) -> NpvReportConfig:
    """Read the NPV report settings from an Analytic node or full ORE XML.

    ORE treats a missing or empty ``active`` value as false and missing or
    empty optional parameters as unset. The native extra-results precision
    default is six decimal places.
    """
    analytic = _select_npv_analytic(_xml_root(source))
    unknown_attrs = set(analytic.attrib) - {"type"}
    if unknown_attrs:
        raise NpvXmlError(f"unknown NPV Analytic attribute(s): {', '.join(sorted(unknown_attrs))}")
    params: dict[str, str] = {}
    for child in analytic:
        if child.tag != "Parameter":
            raise NpvXmlError(f"unsupported NPV Analytic child {child.tag!r}")
        unknown_attrs = set(child.attrib) - {"name"}
        if unknown_attrs:
            raise NpvXmlError(f"unknown NPV Parameter attribute(s): {', '.join(sorted(unknown_attrs))}")
        name = child.get("name")
        if not name:
            raise NpvXmlError("NPV Parameter is missing its name")
        if len(child):
            raise NpvXmlError(f"NPV Parameter {name!r} must contain text only")
        if name not in _PARAMETERS:
            raise NpvXmlError(f"unsupported NPV parameter {name!r}")
        if name in params:
            raise NpvXmlError(f"duplicate NPV parameter {name!r}")
        params[name] = (child.text or "").strip()

    active_text = params.get("active", "")
    additional_text = params.get("additionalResults", "")
    active = _parse_bool(active_text, "active") if active_text else False
    additional = _parse_bool(additional_text, "additionalResults") if additional_text else False

    base_currency = params.get("baseCurrency") or None
    if base_currency is not None and not _CURRENCY.fullmatch(base_currency):
        raise NpvXmlError("npv/baseCurrency must be a three-letter uppercase currency code")
    output_file_name = params.get("outputFileName") or None

    precision_text = params.get("additionalResultsReportPrecision", "")
    if precision_text:
        if not _INTEGER.fullmatch(precision_text):
            raise NpvXmlError("npv/additionalResultsReportPrecision must be a nonnegative integer")
        precision = int(precision_text)
        if precision > 2**31 - 1:
            raise NpvXmlError("npv/additionalResultsReportPrecision exceeds the native Integer range")
    else:
        precision = 6

    return NpvReportConfig(
        active=active,
        base_currency=base_currency,
        output_file_name=output_file_name,
        additional_results=additional,
        additional_results_report_precision=precision,
    )
