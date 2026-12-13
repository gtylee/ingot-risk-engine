"""Build the selected source report market, independent of the trade subset."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Mapping
from types import MappingProxyType

import QuantLib as ql

from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.market_inputs.exposure_ccs_curve_closure import _build_curve_closure
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.adapters.market_inputs.curvebuilding_raw_secondary import (
    CurveBuildingSecondarySources, build_curvebuilding_secondary_curves,
)
from ingot.adapters.report_inputs.curvebuilding_credit import build_credit_series
from ingot.adapters.report_inputs.curvebuilding_inflation import build_inflation_series
from ingot.adapters.report_inputs.source_cpi_calibration import SourceCpiCalibration
from ingot.adapters.report_inputs.curvebuilding_source_candidates import (
    _source_spots, build_direct_zero_candidate,
)
from ingot.adapters.report_inputs.curvebuilding_source_contracts import _curve_nodes, _reference


@dataclass(frozen=True, slots=True)
class OriginalCurveSourceValues:
    yields: Mapping[str, ql.YieldTermStructure]
    credit_series: Mapping[str, tuple[float, ...]]
    inflation_series: Mapping[str, tuple[float, ...]]
    blockers: Mapping[str, str]
    inflation_calibrations: tuple[SourceCpiCalibration, ...]


def build_original_curve_source_values(
    assembly: ExposureMarketAssembly, selected, grid, *, capture_cpi_evidence: bool = False,
) -> OriginalCurveSourceValues:
    """Resolve the source-configured yield, zero-inflation and default series.

    Reuse the same verified source closure used by path calibration. Direct
    zero and zero-spread curves use the shared CurveBuilding recipes. Credit
    series use their selected reporting configuration, rather than the narrower
    trade pricing role. For CPI, the configured physical nominal reference
    must be in this report closure; no substitution by currency is permitted.
    No saved output files participate in this assembly.
    """
    paths = assembly.source_files
    role = resolve_pricing_configuration(
        paths["marketConfigFile"], assembly.curves_request.configuration)
    curve_config = paths["curveConfigFile"].read_bytes()
    conventions = paths["conventionsFile"].read_bytes()
    market_data = paths["marketDataFile"].read_bytes()
    nodes = _curve_nodes(curve_config)
    yield_entries = tuple(row for row in selected if row[0] in {"discount", "yield", "index"})
    refs = tuple(sorted({reference for _, _, reference in yield_entries}))
    existing = dict(assembly.available_curves)
    if assembly.ccs_calibration_market is not None:
        existing.update(assembly.ccs_calibration_market.curve_objects)
    selected_spots = _source_spots(nodes, refs, role, paths["marketDataFile"], assembly.asof)
    candidates, blockers, _, _ = _build_curve_closure(
        refs, paths, assembly.asof, existing, selected_spots)

    # The helper bootstrap explicitly rejects unsupported segment shapes.
    # Route secondary and direct-zero dependencies to their established
    # raw config recipes, without inferring a currency from a curve name.
    secondary_references = {}
    secondary_dependencies = {}
    for reference in tuple(blockers):
        identity = _reference(reference)
        if identity is None:
            continue
        currency, curve_id = identity
        node = nodes.get(curve_id)
        if node is None or (node.findtext("Currency") or "").strip() != currency:
            continue
        if node.find("./Segments/Direct") is not None:
            try:
                candidates[reference], _, _ = build_direct_zero_candidate(
                    curve_id, node, conventions_path=paths["conventionsFile"],
                    market_data_path=paths["marketDataFile"], asof=assembly.asof)
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                blockers[reference] = f"direct zero source recipe: {exc}"
            else:
                blockers.pop(reference)
        elif node.find("./Segments/ZeroSpread") is not None:
            dependency = (node.findtext("./Segments/ZeroSpread/ReferenceCurve") or "").strip()
            matching = tuple(ref for ref in candidates if ref.rsplit("/", 1)[-1] == dependency)
            if len(matching) != 1:
                blockers[reference] = "configured secondary curve dependency is not uniquely built"
                continue
            secondary_references[curve_id] = reference
            secondary_dependencies[dependency] = candidates[matching[0]]
    if secondary_references:
        try:
            closure = build_curvebuilding_secondary_curves(
                CurveBuildingSecondarySources(
                    paths["curveConfigFile"], paths["conventionsFile"], paths["marketDataFile"],
                    asof=assembly.asof),
                tuple(secondary_references), secondary_dependencies)
            secondary_curves = closure.curves
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            for reference in secondary_references.values():
                blockers[reference] = f"secondary source recipe: {exc}"
        else:
            for curve_id, reference in secondary_references.items():
                candidates[reference] = secondary_curves[curve_id]
                blockers.pop(reference)

    with source_curve_ql_state(assembly.asof, at_par_coupons=True):
        credit, credit_blockers, _ = build_credit_series(
            selected, curve_config=curve_config, conventions=conventions,
            market_data=market_data, pricing_role=role, yields=candidates,
            asof=assembly.asof, grid=grid)
    blockers.update(credit_blockers)
    inflation, calibrations = {}, ()
    if any(role == "inflation" for role, _, _ in selected):
        provenance = sha256(repr(tuple(sorted(assembly.source_sha256.items()))).encode()).hexdigest()
        cpi = build_inflation_series(
            selected, curve_config=curve_config, conventions=conventions,
            market_data_path=paths["marketDataFile"],
            fixing_data=paths["fixingDataFile"].read_bytes(), yields=candidates,
            asof=assembly.asof, grid=grid, provenance=provenance,
            capture_evidence=capture_cpi_evidence,
        )
        inflation, calibrations = dict(cpi.values), cpi.calibrations
        blockers.update(cpi.blockers)
    return OriginalCurveSourceValues(
        yields=MappingProxyType(candidates),
        credit_series=MappingProxyType(credit),
        inflation_series=MappingProxyType(inflation),
        blockers=MappingProxyType(blockers),
        inflation_calibrations=calibrations,
    )


__all__ = ["OriginalCurveSourceValues", "build_original_curve_source_values"]
