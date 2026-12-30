"""Read the report-related fields from an ORE input document."""
from __future__ import annotations

from dataclasses import replace
from xml.etree import ElementTree as ET

from ingot.adapters.ore_xml import bind_sensitivity_switches
from ingot.ore_definitions.npv import parse_npv_report_config
from ingot.reports.ore_request import OreAnalyticRequest, OreReportRequest, OreReportRequestError, parse_ore_boolean


def read_ore_report_request(root: ET.Element) -> OreReportRequest:
    """Project existing ORE Analytics XML into its typed report contract."""
    setup_blocks = root.findall("./Setup")
    if len(setup_blocks) > 1:
        raise OreReportRequestError("ORE request contains duplicate Setup blocks")
    setup_parameters: dict[str, str] = {}
    if setup_blocks:
        for parameter in setup_blocks[0].findall("./Parameter"):
            key = (parameter.get("name") or "").strip()
            if not key or key in setup_parameters:
                raise OreReportRequestError("ORE Setup contains duplicate or empty parameters")
            setup_parameters[key] = (parameter.text or "").strip()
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
        if name == "sensitivity":
            bind_sensitivity_switches(node, parameters)
        elif parameters.get("active"):
            # Preserve the existing typed selectors for unrelated analytics.
            parameters["active"] = parameters["active"].upper()
        active_flag = parameters.get("active") or None
        analytics.append(OreAnalyticRequest(name, active_flag, parameters))
    try:
        return OreReportRequest(tuple(analytics), setup_parameters)
    except OreReportRequestError:
        raise


def read_npv_config(root: ET.Element):
    """Apply the effective ORE reporting currency to the NPV output config."""
    config = parse_npv_report_config(root)
    currency = read_ore_report_request(root).base_currency
    return replace(config, base_currency=currency) if currency else config


def validate_original_deterministic_report_controls(
    request: OreReportRequest, capability: str,
) -> None:
    """Reject malformed optional controls before a failed generation can publish.

    These selected routes may publish a truthful partial manifest for valid
    requests, but invalid native booleans cannot replace a prior generation.
    The fixed/float CCS report route also explicitly refuses a valid request
    for additional results because it never populates that report.
    """
    if capability not in {"exposure_fra_deterministic", "exposure_fx_deterministic",
                          "curvebuilding_fixed_float_ccs", "zero_coupon_cpi_deterministic"}:
        return
    active = request.active_by_name
    controls = (("npv", "additionalResults", "N"),
                ("curves", "outputTodaysMarketCalibration", "Y"),
                ("cashflow", "includePastCashflows", "N"),
                ("xva", "exposureProfiles", "Y"),
                ("xva", "exposureProfilesByTrade", "Y"),
                ("xva", "cva", "Y"))
    for analytic, parameter, default in controls:
        if analytic not in active:
            continue
        enabled = parse_ore_boolean(active[analytic].parameter(parameter) or default,
                                    f"{analytic}/{parameter}")
        if capability in {"curvebuilding_fixed_float_ccs", "zero_coupon_cpi_deterministic"} and analytic == "npv" and enabled:
            raise OreReportRequestError("NPV additionalResults are outside this deterministic route")
