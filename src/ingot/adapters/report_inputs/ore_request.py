"""Read the report-related fields from an ORE input document."""
from __future__ import annotations

from xml.etree import ElementTree as ET

from ingot.reports.ore_request import OreAnalyticRequest, OreReportRequest, OreReportRequestError


def read_ore_report_request(root: ET.Element) -> OreReportRequest:
    """Project existing ORE Analytics XML into its typed report contract."""
    analytics: list[OreAnalyticRequest] = []
    names: set[str] = set()
    for node in root.findall("./Analytics/Analytic"):
        name = (node.get("type") or "").strip()
        if not name or name in names:
            raise OreReportRequestError("ORE analytics contain an empty or duplicate type")
        names.add(name)
        parameters: dict[str, str] = {}
        for parameter in node.findall("./Parameter"):
            key = (parameter.get("name") or "").strip()
            if not key or key in parameters:
                raise OreReportRequestError(f"{name} analytic has duplicate or empty parameters")
            parameters[key] = (parameter.text or "").strip()
        # Native ORE and CurvesRequest accept case-insensitive Y/N flags.
        # Normalize the typed selector once so lowercase active curves cannot
        # disappear before their required companion report is considered.
        if parameters.get("active"):
            parameters["active"] = parameters["active"].upper()
        active_flag = parameters.get("active") or None
        analytics.append(OreAnalyticRequest(name, active_flag, parameters))
    try:
        return OreReportRequest(tuple(analytics))
    except OreReportRequestError:
        raise
