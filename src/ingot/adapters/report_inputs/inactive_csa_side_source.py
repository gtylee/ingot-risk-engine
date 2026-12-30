"""Resolve the explicit inactive ORE side-report contract from raw inputs."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.errors import UnsupportedInputError
from ingot.reports.ore_request import parse_ore_boolean, xva_exposure_profile_flags
from ingot.adapters.ore_exposure_source import resolve_exposure_input_directory
from ingot.reports.inactive_csa_side import (
    InactiveCsaSideReportInputs, render_inactive_csa_side_reports,
)


def build_source_inactive_csa_side_reports(
    assembly: ExposureMarketAssembly, *, netting_sets: tuple[str, ...],
    dates, expected_netting_sha256: str,
):
    """Verify selected source flags and CSA bytes before emitting inactive reports.

    Pinned ORE InputParameters defaults cvaSensi, colva and collateralFloor to
    false and writeIndividualExposureReports to true. XvaAnalytic::writeReports
    writes both side files when individual exposure profiles and XVA run.
    """
    if not isinstance(assembly, ExposureMarketAssembly):
        raise TypeError("source-bound Exposure market assembly is required")
    assembly.assert_sources_unchanged()
    raw_root = ET.fromstring(assembly.entrypoint.read_bytes())
    request = read_ore_report_request(raw_root)
    if request != assembly.report_request:
        raise UnsupportedInputError("side-report analytic flags differ from raw source")
    xva = request.active_by_name.get("xva")
    if xva is None or not xva_exposure_profile_flags(xva.parameters)[0]:
        raise UnsupportedInputError("source does not select individual XVA exposure profiles")
    flags = {}
    for flag in ("cvaSensi", "colva", "collateralFloor"):
        raw = xva.parameter(flag, "N")
        if raw not in {"Y", "N"}:
            raise UnsupportedInputError(f"source {flag} has an unresolved flag")
        flags[flag] = raw == "Y"
    if any(flags.values()):
        raise UnsupportedInputError("active CVA sensitivity or collateral analytics need actual calculations")
    if xva.parameter("writeIndividualExposureReports", "Y") != "Y":
        raise UnsupportedInputError("inactive side report adapter only supports individual reports")
    csa_file = xva.parameter("csaFile")
    if not csa_file or Path(csa_file).name != csa_file or csa_file in {".",".."}:
        raise UnsupportedInputError("selected CSA source must be a local input filename")
    path = resolve_exposure_input_directory(
        assembly.entrypoint, raw_root, paths=getattr(assembly, "run_paths", None)) / csa_file
    if path.is_symlink() or not path.is_file():
        raise UnsupportedInputError("selected CSA source must be a regular file")
    text = path.read_bytes()
    if sha256(text).hexdigest() != expected_netting_sha256:
        raise UnsupportedInputError("side-report CSA source differs from the calculated exposure run")
    root = ET.fromstring(text)
    if root.tag != "NettingSetDefinitions":
        raise UnsupportedInputError("selected CSA root is invalid")
    selected = {}
    for netting in netting_sets:
        nodes = [node for node in root.findall("./NettingSet")
                 if (node.findtext("NettingSetId") or "").strip() == netting]
        if len(nodes) != 1:
            raise UnsupportedInputError("calculated netting set lacks a unique selected CSA")
        flag = nodes[0].findall("./ActiveCSAFlag")
        if len(flag) != 1 or parse_ore_boolean((flag[0].text or "").strip(), "ActiveCSAFlag"):
            raise UnsupportedInputError("active/unresolved CSA cannot use inactive side reports")
        selected[netting] = False
    return render_inactive_csa_side_reports(InactiveCsaSideReportInputs(
        tuple(dates), selected, flags["cvaSensi"], flags["colva"], flags["collateralFloor"]))
