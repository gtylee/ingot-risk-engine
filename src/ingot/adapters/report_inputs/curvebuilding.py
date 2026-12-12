"""Raw-source coverage for the two pinned CurveBuilding curves.csv requests."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.report_inputs.curvebuilding_contracts import (
    CURVEBUILDING_CASES,
    ORE_SOURCE_COMMIT,
    CurveBuildingColumn,
    CurveBuildingCurvesCoverage,
)
from ingot.adapters.report_inputs.curvebuilding_source_contracts import (
    _PINNED_CASES,
    _SHARED_INPUT_HASHES,
    _check_hash,
    _curve_nodes,
    _normal_form,
    _parameter,
    _raw_file,
    _selected_columns,
)
from ingot.adapters.report_inputs.curvebuilding_candidates import _sample_curve, _verified_candidates
from ingot.adapters.report_inputs.curvebuilding_credit import build_credit_series
from ingot.adapters.report_inputs.curvebuilding_inflation import build_inflation_series
from ingot.ore_definitions.curves import CurvesRequest, UnsupportedCurvesReport, _grid


def inspect_curvebuilding_curves_report(
    ore_xml_path: str | Path,
) -> CurveBuildingCurvesCoverage:
    """Build source-bound coverage for one unchanged pinned CurveBuilding input.

    Curve columns are computed from raw market inputs using existing verified
    Python builders. Unsupported objects remain explicit blockers; the renderer
    refuses to produce a partial CSV. The optional market-calibration companion
    is reported separately from curves.csv.
    """
    entrypoint = Path(ore_xml_path)
    if entrypoint.is_symlink() or not entrypoint.is_file():
        raise UnsupportedCurvesReport("original CurveBuilding entrypoint must be a regular raw XML file")
    ore_bytes = entrypoint.read_bytes()
    try:
        root = ET.fromstring(ore_bytes)
    except ET.ParseError as exc:
        raise UnsupportedCurvesReport("invalid original ORE XML") from exc
    if root.tag != "ORE":
        raise UnsupportedCurvesReport("ORE root is required")
    case_id = f"{entrypoint.parent.parent.name}/{entrypoint.name}"
    if case_id not in CURVEBUILDING_CASES:
        raise UnsupportedCurvesReport("entrypoint is outside the two pinned CurveBuilding cases")
    expected = _PINNED_CASES[case_id]
    source_hashes: dict[str, str] = {
        "ore.xml": _check_hash("ore.xml", ore_bytes, expected["ore.xml"])
    }
    request = CurvesRequest.from_ore_xml(ore_bytes)
    try:
        asof = date.fromisoformat(_parameter(root, "asofDate"))
    except ValueError as exc:
        raise UnsupportedCurvesReport("original asofDate must be ISO calendar date") from exc
    input_dir = entrypoint.parent
    curve_config_path, curve_config_bytes = _raw_file(input_dir, root, "curveConfigFile")
    conventions_path, conventions_bytes = _raw_file(input_dir, root, "conventionsFile")
    market_data_path, market_data_bytes = _raw_file(input_dir, root, "marketDataFile")
    market_config_path, market_config_bytes = _raw_file(input_dir, root, "marketConfigFile")
    source_hashes["curveConfigFile"] = _check_hash(
        "curveConfigFile", curve_config_bytes, expected["curveConfigFile"]
    )
    source_hashes["marketConfigFile"] = _check_hash(
        "marketConfigFile", market_config_bytes, expected["marketConfigFile"]
    )
    source_hashes["conventionsFile"] = _check_hash(
        "conventionsFile", conventions_bytes, _SHARED_INPUT_HASHES["conventionsFile"]
    )
    source_hashes["marketDataFile"] = _check_hash(
        "marketDataFile", market_data_bytes, _SHARED_INPUT_HASHES["marketDataFile"]
    )
    builder_curve_config_path = market_data_path.parent / "curveconfig.xml"
    if builder_curve_config_path.is_symlink() or not builder_curve_config_path.is_file():
        raise UnsupportedCurvesReport("verified shared curveconfig.xml must be a regular raw input")
    builder_curve_config_path = builder_curve_config_path.resolve()
    builder_curve_config_bytes = builder_curve_config_path.read_bytes()
    source_hashes["verifiedBuilderCurveConfigFile"] = _check_hash(
        "verifiedBuilderCurveConfigFile",
        builder_curve_config_bytes,
        _SHARED_INPUT_HASHES["verifiedBuilderCurveConfigFile"],
    )
    if conventions_path.parent != market_data_path.parent:
        raise UnsupportedCurvesReport("conventions and market quotes must share the pinned input directory")
    selected_market, selected = _selected_columns(
        market_config_path, market_config_bytes, request.configuration
    )
    actual_curve_config = _curve_nodes(curve_config_bytes)
    builder_curve_config = _curve_nodes(builder_curve_config_bytes)
    grid = _grid(asof, request)
    fixings_path, fixings_bytes = _raw_file(input_dir, root, "fixingDataFile")
    candidates, candidate_blockers, extra_source_hashes, helper_quote_residuals = _verified_candidates(
        selected,
        actual_curve_config,
        builder_curve_config,
        builder_curve_config_path,
        conventions_path,
        market_data_path,
        market_config_path,
        selected_market,
        asof,
        curve_config_path,
        fixings_path,
    )
    credit_values, credit_blockers, credit_residuals = build_credit_series(
        selected,
        curve_config=curve_config_bytes,
        conventions=conventions_bytes,
        market_data=market_data_bytes,
        pricing_role=selected_market,
        yields=candidates,
        asof=asof,
        grid=grid,
    )
    for label, digest in extra_source_hashes:
        previous = source_hashes.get(label)
        if previous is not None and previous != digest:
            raise UnsupportedCurvesReport(f"selected curve builders disagree on raw source {label}")
        source_hashes[label] = digest
    if any(role == "inflation" for role, _, _ in selected):
        fixing_digest = sha256(fixings_bytes).hexdigest()
        if source_hashes.get("fixingsFile", fixing_digest) != fixing_digest:
            raise UnsupportedCurvesReport("selected inflation builders disagree on raw fixing source")
        source_hashes["fixingsFile"] = fixing_digest
    hashes = tuple(sorted(source_hashes.items()))
    inflation = build_inflation_series(
        selected, curve_config=curve_config_bytes, conventions=conventions_bytes,
        market_data_path=market_data_path, fixing_data=fixings_bytes, yields=candidates,
        asof=asof, grid=grid, provenance=sha256(repr(hashes).encode()).hexdigest(),
    )
    inflation_values, inflation_blockers = inflation.values, inflation.blockers
    if inflation_values and (
        sha256(market_data_path.read_bytes()).hexdigest() != source_hashes["marketDataFile"]
        or sha256(fixings_path.read_bytes()).hexdigest() != source_hashes["fixingsFile"]
    ):
        raise UnsupportedCurvesReport("inflation raw market or fixing inputs changed during report construction")
    helper_quote_residuals = tuple(sorted((*helper_quote_residuals, *credit_residuals,
                                           *inflation.residuals)))
    columns: list[CurveBuildingColumn] = []
    for role, name, reference in selected:
        if role == "credit":
            values = credit_values.get(reference)
            if values is None:
                columns.append(CurveBuildingColumn(
                    role, name, reference, None, (),
                    credit_blockers.get(reference, "no verified source credit builder produced the selected object"),
                ))
            else:
                columns.append(CurveBuildingColumn(role, name, reference, values, hashes))
            continue
        if role == "inflation":
            values = inflation_values.get(reference)
            if values is None:
                columns.append(CurveBuildingColumn(
                    role, name, reference, None, (),
                    inflation_blockers.get(reference, "no verified source inflation builder produced the selected object"),
                ))
            else:
                columns.append(CurveBuildingColumn(role, name, reference, values, hashes))
            continue
        curve = candidates.get(reference)
        if role not in {"discount", "yield", "index"}:
            blocker = f"no verified {role} report-series builder is available"
            columns.append(CurveBuildingColumn(role, name, reference, None, (), blocker))
            continue
        if curve is None:
            blocker = candidate_blockers.get(
                reference, "no verified Python builder produced the selected source"
            )
            columns.append(CurveBuildingColumn(role, name, reference, None, (), blocker))
            continue
        values = _sample_curve(curve, asof, grid)
        columns.append(CurveBuildingColumn(role, name, reference, values, hashes))
    calibration_blocker = (
        "requested today's-market calibration companion is unavailable for these raw "
        "CurveBuilding inputs"
        if request.output_todays_market_calibration
        else ""
    )
    return CurveBuildingCurvesCoverage(
        case_id,
        asof,
        request,
        selected_market.selected_configuration,
        grid,
        tuple(columns),
        hashes,
        calibration_blocker,
        helper_quote_residuals,
    )

__all__ = [
    "ORE_SOURCE_COMMIT",
    "CURVEBUILDING_CASES",
    "CurveBuildingColumn",
    "CurveBuildingCurvesCoverage",
    "inspect_curvebuilding_curves_report",
]
