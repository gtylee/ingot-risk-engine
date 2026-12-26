"""Fail-closed guards for ORE Setup overrides without a source-owned consumer."""
from __future__ import annotations

from xml.etree import ElementTree as ET


def reject_unsupported_setup_overrides(
        root: ET.Element, *, allow_curve_config_override: bool = False) -> None:
    """Reject active overrides that no selected Ingot route applies."""
    setup = root.find("Setup")
    if setup is None:
        return
    for name in ("curveConfigOverride", "conventionsOverride", "referenceDataOverride"):
        if name == "curveConfigOverride" and allow_curve_config_override:
            values = setup.findall(f"Parameter[@name='{name}']")
            if len(values) > 1:
                raise ValueError(f"duplicate ORE Setup parameter: {name}")
            continue
        values = [node.text or "" for node in setup.findall(f"Parameter[@name='{name}']")]
        if len(values) > 1:
            raise ValueError(f"duplicate ORE Setup parameter: {name}")
        if values and values[0].strip():
            label = name.removesuffix("Override").lower()
            raise ValueError(
                f"unsupported ORE Setup parameter {name}: "
                f"the selected {label} override is not applied by Ingot")
    from ingot.adapters.report_inputs.ore_request import read_ore_report_request
    from ingot.reports.ore_request import OreOptionStatus, parse_ore_boolean

    if root.findall("./Analytics/Analytic"):
        request = read_ore_report_request(root)
        dry_run = request.setup_parameters.get("dryRun")
        sensitivity = request.by_name.get("sensitivity")
        if dry_run and parse_ore_boolean(dry_run, "Setup/dryRun"):
            if sensitivity is not None and sensitivity.active:
                raise ValueError(
                    "Setup/dryRun is not supported for active sensitivity; "
                    "Ingot does not produce ORE's diagnostic sensitivity cube")
        for option in request.setup_options.values():
            if option.status is OreOptionStatus.UNSUPPORTED:
                raise ValueError(
                    f"unsupported ORE Setup parameter {option.name}: {option.reason}")


def reject_unowned_output_format(root: ET.Element, route: str) -> None:
    """Refuse custom CSV conventions when a prepared publisher has no format owner."""
    setup = root.find("./Setup")
    nodes = setup.findall("./Parameter[@name='csvSeparator']") if setup is not None else []
    if len(nodes) > 1:
        raise ValueError("duplicate ORE Setup parameter: csvSeparator")
    separator = (nodes[0].text or "").strip() if nodes else ","
    if len(separator) != 1 or separator in {'"', "\\", "\r", "\n"}:
        raise ValueError("Setup/csvSeparator must be one CSV-safe character")
    if separator != ",":
        raise ValueError(
            f"Setup/csvSeparator={separator!r} is not applied by the selected {route} report route")
    na_nodes = setup.findall("./Parameter[@name='reportNaString']") if setup is not None else []
    if len(na_nodes) > 1:
        raise ValueError("duplicate ORE Setup parameter: reportNaString")
    na_string = (na_nodes[0].text or "").strip() if na_nodes else "#N/A"
    if not na_string:
        raise ValueError("Setup/reportNaString cannot be empty")
    if na_string != "#N/A":
        raise ValueError(
            f"Setup/reportNaString={na_string!r} is not applied by the selected {route} report route")


def write_setup_formatted_reports(result, output_dir, reports, *, root: ET.Element,
                                   report_only_cashflows=()) -> None:
    """Publish ordinary CSVs using the formatting contract parsed from Setup."""
    from ingot.adapters.report_inputs.ore_request import read_ore_report_request
    from ingot.reports.ore_csv import write_reports

    request = read_ore_report_request(root)
    write_reports(result, output_dir, reports,
                  report_only_cashflows=report_only_cashflows,
                  csv_separator=request.csv_separator,
                  report_na_string=request.report_na_string)
