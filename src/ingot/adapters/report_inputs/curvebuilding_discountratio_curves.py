"""Source-bound curve assembly for the bounded DiscountRatio report path."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isclose
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ingot.adapters.market_inputs.curvebuilding_raw import (
    CurveBuildingRawCashflowGroup,
    CurveBuildingRawSources,
    build_curvebuilding_raw_curves,
)
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup
from ingot.adapters.market_inputs.exposure_eur import (
    ExposureEurSources,
    build_exposure_eur_closure,
)
from ingot.adapters.market_inputs.exposure_usd import (
    ExposureUsdSources,
    build_exposure_usd_closure,
)
from ingot.adapters.report_inputs.curvebuilding_candidates import _sample_curve
from ingot.adapters.report_inputs.curvebuilding_contracts import (
    CurveBuildingColumn,
    CurveBuildingCurvesCoverage,
)
from ingot.adapters.report_inputs.curvebuilding_discountratio_calibration import (
    _calibrations,
    _ql_date,
    _ratio_dependencies,
)
from ingot.adapters.report_inputs.curvebuilding_discountratio_contracts import (
    DiscountRatioBinding, RatioSourceCoordinate, UnsupportedDiscountRatioExample,
)
from ingot.adapters.report_inputs.curvebuilding_source_contracts import _curve_nodes
from ingot.market_builders.curve_nodes import build_discount_ratio_curve
from ingot.ore_definitions.curves import CurvesRequest, _grid
from ingot.reports.market_calibration import YieldCalibration, render_yield_calibration_report


def _yield_reference(value: str, *, label: str) -> tuple[str, str]:
    parts = value.split("/")
    if len(parts) != 3 or parts[0] != "Yield" or not parts[1] or not parts[2]:
        raise UnsupportedDiscountRatioExample(f"{label} must resolve to Yield/<currency>/<curveId>")
    return parts[1].upper(), parts[2]


@dataclass(frozen=True, slots=True)
class DiscountRatioCurveInputs:
    coverage: CurveBuildingCurvesCoverage
    curves: Mapping[str, object]
    selected: tuple[tuple[str, str, str], ...]
    calibrations: tuple[YieldCalibration, ...]
    calibration_report: str
    helper_count_by_curve: tuple[tuple[str, int], ...]
    max_abs_helper_residual: float
    helper_cashflows: tuple[CurveBuildingRawCashflowGroup, ...] = ()
    rate_helper_cashflows: tuple[RateHelperCashflowGroup, ...] = ()
    ratio_bindings: tuple[DiscountRatioBinding, ...] = ()

    def __post_init__(self) -> None:
        curves = dict(self.curves)
        selected = tuple(self.selected)
        calibrations = tuple(self.calibrations)
        helpers = tuple(self.helper_count_by_curve)
        cashflows = tuple(self.helper_cashflows)
        rate_cashflows = tuple(self.rate_helper_cashflows)
        bindings = tuple(self.ratio_bindings)
        selected_ids = {curve_id for _, _, curve_id in selected}
        if (not bindings or len({v.curve_id for v in bindings}) != len(bindings)
                or any(v.curve_id not in selected_ids for v in bindings)
                or not selected_ids or len(selected_ids) != len(selected)
                or not selected_ids <= curves.keys()
                or {item.curve_id for item in calibrations} != selected_ids
                or {curve_id for curve_id, _ in helpers} != selected_ids
                or not self.calibration_report.startswith(
                    "#MarketObjectType,MarketObjectId,ResultId,ResultKey1,")):
            raise ValueError("DiscountRatio curve and calibration inputs are incomplete")
        object.__setattr__(self, "curves", MappingProxyType(curves))
        object.__setattr__(self, "selected", selected)
        object.__setattr__(self, "calibrations", calibrations)
        object.__setattr__(self, "helper_count_by_curve", helpers)
        object.__setattr__(self, "helper_cashflows", cashflows)
        object.__setattr__(self, "rate_helper_cashflows", rate_cashflows)
        object.__setattr__(self, "ratio_bindings", bindings)


def build_discount_ratio_curve_inputs(
    *,
    entrypoint_name: str,
    ore_bytes: bytes,
    asof: date,
    request: CurvesRequest,
    paths: Mapping[str, Path],
    raw_files: Mapping[str, bytes],
    selected_market_configuration: str,
    selected_columns: tuple[tuple[str, str, str], ...],
) -> DiscountRatioCurveInputs:
    """Resolve selected curve IDs to existing raw builders and report data."""
    try:
        curve_nodes = _curve_nodes(raw_files["curveConfigFile"])
        shared_curve_path = paths["marketDataFile"].parent / "curveconfig.xml"
        if shared_curve_path.is_symlink() or not shared_curve_path.is_file():
            raise UnsupportedDiscountRatioExample("shared curveconfig.xml is not a regular raw file")
        shared_curve_path = shared_curve_path.resolve()
        shared_curve_bytes = shared_curve_path.read_bytes()
        shared_nodes = _curve_nodes(shared_curve_bytes)
        raw = build_curvebuilding_raw_curves(CurveBuildingRawSources(
            paths["curveConfigFile"], shared_curve_path, paths["conventionsFile"],
            paths["marketDataFile"], asof, paths["fixingDataFile"],
        ))
        eur = build_exposure_eur_closure(ExposureEurSources(
            shared_curve_path, paths["conventionsFile"], paths["marketDataFile"], asof,
        ))
        usd = build_exposure_usd_closure(ExposureUsdSources(
            shared_curve_path, paths["conventionsFile"], paths["marketDataFile"], asof,
        ))
    except (ValueError, OSError, RuntimeError) as exc:
        if isinstance(exc, UnsupportedDiscountRatioExample):
            raise
        raise UnsupportedDiscountRatioExample(f"selected raw curve recipe is unsupported: {exc}") from exc

    config_nodes = dict(shared_nodes)
    config_nodes.update(curve_nodes)
    curves: dict[str, object] = dict(raw.curves)
    curves.update({"EUR1D": eur.eur1d, "EUR3M": eur.eur3m,
                   "USD1D": usd.usd1d, "USD3M": usd.usd3m})
    ratio_ids = {
        curve_id for curve_id, node in config_nodes.items()
        if node.find("./Segments/DiscountRatio") is not None
    }
    for curve_id in ratio_ids:
        curves.pop(curve_id, None)

    selected: list[tuple[str, str, str]] = []
    for role, name, reference in selected_columns:
        currency, curve_id = _yield_reference(reference, label=f"selected {role} object {name}")
        config = config_nodes.get(curve_id)
        if config is None or (config.findtext("Currency") or "").strip().upper() != currency:
            raise UnsupportedDiscountRatioExample(
                f"selected market object {name} has no matching typed raw curve definition"
            )
        selected.append((role, name, curve_id))
    selected_ids = {curve_id for _, _, curve_id in selected}
    if len(selected_ids) != len(selected):
        raise UnsupportedDiscountRatioExample("selected report roles must resolve to unique curve identities")

    pending_ratios = selected_ids & ratio_ids
    bindings: list[DiscountRatioBinding] = []
    while pending_ratios:
        progress = False
        for curve_id in tuple(sorted(pending_ratios)):
            dependencies = _ratio_dependencies(config_nodes[curve_id])
            for currency, dependency_id in dependencies:
                dependency = config_nodes.get(dependency_id)
                if (dependency is None
                        or (dependency.findtext("Currency") or "").strip().upper() != currency):
                    raise UnsupportedDiscountRatioExample(
                        f"DiscountRatio {curve_id} has unresolved typed dependency {currency}/{dependency_id}"
                    )
            if any(dependency_id not in curves for _, dependency_id in dependencies):
                continue
            base_id = dependencies[0][1]
            try:
                curves[curve_id] = build_discount_ratio_curve(
                    curves[base_id], curves[dependencies[1][1]],
                    curves[dependencies[2][1]],
                )
                coordinates = []
                for role, (currency, dependency_id) in zip(
                        ("base", "numerator", "denominator"), dependencies):
                    source = curves[dependency_id]
                    ref = source.referenceDate()
                    coordinates.append(RatioSourceCoordinate(
                        role, f"Yield/{currency}/{dependency_id}",
                        date(ref.year(), ref.month(), ref.dayOfMonth()),
                        source.dayCounter().name(),
                        tuple(source.times()) if hasattr(source, "times") else None,
                    ))
                bindings.append(DiscountRatioBinding(curve_id, tuple(coordinates)))
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                raise UnsupportedDiscountRatioExample(
                    f"configured DiscountRatio {curve_id} could not be built: {exc}"
                ) from exc
            pending_ratios.remove(curve_id)
            progress = True
        if not progress:
            raise UnsupportedDiscountRatioExample(
                f"configured DiscountRatio dependencies are unsupported or cyclic: {sorted(pending_ratios)}"
            )

    grid = _grid(asof, request)
    source_hashes = {"ore.xml": sha256(ore_bytes).hexdigest()}
    source_hashes.update({key: sha256(value).hexdigest() for key, value in raw_files.items()})
    source_hashes["sharedBuilderCurveConfigFile"] = sha256(shared_curve_bytes).hexdigest()
    hashes = tuple(sorted(source_hashes.items()))
    columns: list[CurveBuildingColumn] = []
    for role, name, reference in selected_columns:
        _, curve_id = _yield_reference(reference, label=f"selected {role} object {name}")
        curve = curves.get(curve_id)
        if curve is None:
            raise UnsupportedDiscountRatioExample(
                f"no existing source builder supports selected curve recipe {curve_id}"
            )
        columns.append(CurveBuildingColumn(
            role, name, reference, _sample_curve(curve, asof, grid), hashes
        ))
    computed_cashflow_ids: dict[str, set[str]] = {curve_id: set() for curve_id in selected_ids}
    cashflow_groups = (raw.helper_cashflows + raw.rate_helper_cashflows
                       + eur.rate_helper_cashflows + usd.rate_helper_cashflows)
    for group in cashflow_groups:
        if group.curve_id not in selected_ids:
            continue
        quote_id = getattr(group, "quote_key", None)
        if quote_id is None:
            quote_id = group.helper.quote_key
        if not quote_id or quote_id in computed_cashflow_ids[group.curve_id]:
            raise UnsupportedDiscountRatioExample(
                "raw helper cashflow identities are empty or duplicated"
            )
        computed_cashflow_ids[group.curve_id].add(quote_id)
    expected_cashflow_ids = {
        curve_id: {
            node.text.strip() for node in config_nodes[curve_id].findall("./Segments/*/Quotes/Quote")
            if node.text and node.text.strip()
        }
        for curve_id in selected_ids
    }
    cashflow_blocker = ""
    if request.output_todays_market_calibration:
        incomplete = tuple(sorted(
            curve_id for curve_id in selected_ids
            if computed_cashflow_ids[curve_id] != expected_cashflow_ids[curve_id]
        ))
        if incomplete:
            cashflow_blocker = (
                "requested calibration helper cashflows are incomplete for "
                + ", ".join(incomplete)
            )
    coverage = CurveBuildingCurvesCoverage(
        entrypoint_name, asof, request, selected_market_configuration, grid,
        tuple(columns), hashes, cashflow_blocker,
    )
    for _, _, curve_id in selected:
        curve = curves[curve_id]
        column = next(item for item in coverage.columns
                      if item.reference.rsplit("/", 1)[-1] == curve_id)
        for (_, sampled), actual in zip(coverage.grid, column.values or ()):
            if not isclose(curve.discount(_ql_date(sampled)), actual, rel_tol=1e-12, abs_tol=1e-14):
                raise UnsupportedDiscountRatioExample(
                    f"curve report sample differs from source builder for {curve_id}/{sampled}"
                )

    all_helper_rows = tuple(raw.pillars) + tuple(eur.pillars) + tuple(usd.pillars)
    helper_rows = tuple(
        row for row in all_helper_rows
        if (getattr(row, "curve_id", None) or getattr(row, "curve", None)) in selected_ids
    )
    helper_ids: dict[str, set[str]] = {curve_id: set() for curve_id in selected_ids}
    for row in helper_rows:
        curve_id = getattr(row, "curve_id", None) or getattr(row, "curve", None)
        quote_id = getattr(row, "quote_key", None) or getattr(row, "key", None)
        if not curve_id or not quote_id or quote_id in helper_ids[curve_id]:
            raise UnsupportedDiscountRatioExample("raw helper quote identities are empty or duplicated")
        helper_ids[curve_id].add(quote_id)
    for curve_id in selected_ids:
        config = config_nodes[curve_id]
        expected = {
            node.text.strip() for node in config.findall("./Segments/*/Quotes/Quote")
            if node.text and node.text.strip()
        }
        if helper_ids[curve_id] != expected:
            raise UnsupportedDiscountRatioExample(f"raw helper quote closure is incomplete for {curve_id}")

    selected_tuple = tuple(selected)
    try:
        calibrations, helper_counts, max_error = _calibrations(
            selected_tuple, curves, curve_nodes, shared_nodes, helper_rows, asof
        )
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        if isinstance(exc, UnsupportedDiscountRatioExample):
            raise
        raise UnsupportedDiscountRatioExample(f"selected calibration objects are unsupported: {exc}") from exc
    report = render_yield_calibration_report(
        calibrations,
        required_curve_ids=tuple(curve_id for _, _, curve_id in selected_tuple),
        precision=request.todays_market_calibration_precision,
    )
    return DiscountRatioCurveInputs(
        coverage, curves, selected_tuple, calibrations, report, helper_counts, max_error,
        raw.helper_cashflows,
        raw.rate_helper_cashflows + eur.rate_helper_cashflows + usd.rate_helper_cashflows,
        tuple(sorted(bindings, key=lambda binding: binding.curve_id)),
    )


__all__ = [
    "DiscountRatioCurveInputs",
    "build_discount_ratio_curve_inputs",
]
