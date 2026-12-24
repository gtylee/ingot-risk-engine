"""Shared preflight for narrow source-owned conversion analytics."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from xml.etree import ElementTree as ET


@dataclass(frozen=True, slots=True)
class ConversionReportRoute:
    """Prepared conversion route or a request-owned refusal."""

    invalid_capability: str
    prepared_result: object | None = None
    report_request: object | None = None
    error: str | None = None


def prepare_conversion_report_analytic(
    source: Path,
    root: ET.Element,
    *,
    analytic_type: str,
    invalid_capability: str,
    builder: Callable[..., object],
) -> ConversionReportRoute | None:
    """Prepare a single explicitly selected analytic before ordinary dispatch."""
    nodes = [node for node in root.findall("./Analytics/Analytic")
             if node.get("type") == analytic_type]
    if not any((node.findtext("./Parameter[@name='active']") or "N").strip().upper() == "Y"
               for node in nodes):
        return None
    try:
        from ingot.adapters.report_inputs.ore_request import read_ore_report_request

        report_request = read_ore_report_request(root)
        if tuple(report_request.active_by_name) != (analytic_type,):
            raise ValueError(f"{analytic_type} must be the only active analytic in this public scope")
        prepared = builder(Path(source), root=root)
    except Exception as exc:
        return ConversionReportRoute(invalid_capability, error=str(exc))
    return ConversionReportRoute(invalid_capability, prepared, report_request)


__all__ = ["ConversionReportRoute", "prepare_conversion_report_analytic"]
