"""Obtain calibrated source yield evidence without reading any reference outputs."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.curvebuilding_raw_secondary import (
    CurveBuildingSecondarySources, build_curvebuilding_secondary_curves,
)
from ingot.adapters.market_inputs.direct_zero import build_selected_direct_zero_curve
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import build_ccs_source_yield_curve
from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.adapters.ore_exposure_requirements import ExposurePortfolioRequirements
from ingot.adapters.ore_exposure_selected_market import build_selected_exposure_market
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup
from ingot.adapters.report_inputs.source_calibration_resettable import resettable_calibration_evidence
from ingot.adapters.report_inputs.source_calibration_compounded import compounded_basis_calibration_evidence
from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import _convention, _one
from ingot.adapters.market_inputs.exposure_ccs_yield_cross_currency_fx import _bool
from ingot.adapters.report_inputs.source_calibration_yield import (
    YieldReportSelection, match_built_curve,
)


@dataclass(frozen=True, slots=True)
class CurveCalibrationEvidence:
    curve: ql.YieldTermStructure
    pillars: tuple[HelperPillar, ...]
    cashflows: tuple[RateHelperCashflowGroup, ...] = ()
    helper_free: bool = False
    cashflow_blocker: str = ""


def _segment_evidence_builder(node, conventions):
    """Choose bounded special ledger capture by represented segment economics."""
    segments = node.findall("./Segments/*")
    types = tuple(segment.findtext("Type") for segment in segments)
    if len(types) == 3 and set(types) == {"Deposit", "FRA", "Tenor Basis Swap"}:
        return compounded_basis_calibration_evidence
    if types == ("FX Forward", "Cross Currency Basis Swap"):
        convention = _convention(conventions, "CrossCurrencyBasis", _one(segments[1], "Conventions"))
        if _bool(convention, "IsResettable", default=False):
            return resettable_calibration_evidence
    return None


def _ordinary_evidence(selection, paths, asof, selected, definition, conventions):
    reference, curve_id = selection.reference, selection.curve_id
    actual = selected.curves.get(reference)
    reasons = []
    if actual is None:
        raise ValueError(selected.blockers.get(reference, "selected rate curve was not built"))
    builder = _segment_evidence_builder(definition, conventions)
    if builder is not None:
        kwargs = dict(reference=reference, curve=actual, asof=asof, paths=paths,
                      available_curves=selected.curves)
        if builder is resettable_calibration_evidence:
            kwargs["selected_spots"] = selected.spots
        for capture in (True, False):
            try:
                pillars, flows = builder(capture_cashflows=capture, **kwargs)
                return CurveCalibrationEvidence(actual, pillars, flows,
                    cashflow_blocker="" if flows else "; ".join(dict.fromkeys(reasons)))
            except (ValueError, RuntimeError, ArithmeticError, KeyError, StopIteration) as exc:
                reasons.append(str(exc))
    source_kwargs = dict(asof=asof, curve_config_file=paths["curveConfigFile"],
                         conventions_file=paths["conventionsFile"],
                         market_file=paths["marketDataFile"])
    try:
        spec = resolve_curve_specs(SimpleNamespace(
            curve_config_file=paths["curveConfigFile"],
            conventions_file=paths["conventionsFile"]), {curve_id})[curve_id]
        dependencies = {}
        if spec.discount_curve_id and spec.discount_curve_id != curve_id:
            dependency = next(curve for ref, curve in selected.curves.items()
                              if ref.rsplit("/", 1)[-1] == spec.discount_curve_id)
            dependencies[spec.discount_curve_id] = dependency
        for capture in (True, False):
            try:
                built = build_ore_helper_curve(
                    curve_id=curve_id, dependency_curves=dependencies,
                    capture_cashflows=capture, fixings_file=paths.get("fixingDataFile"), **source_kwargs)
                match_built_curve(actual, built.curve, built.pillars)
                return CurveCalibrationEvidence(
                    actual, built.pillars, built.cashflows,
                    cashflow_blocker="" if built.cashflows else "; ".join(dict.fromkeys(reasons)))
            except (ValueError, RuntimeError, ArithmeticError, KeyError) as exc:
                reasons.append(str(exc))
    except (ValueError, RuntimeError, ArithmeticError, KeyError, StopIteration) as exc:
        reasons.append(str(exc))
    for capture in (True, False):
        try:
            built = build_ccs_source_yield_curve(
                reference=reference, fixings_file=paths.get("fixingDataFile"),
                available_curves=selected.curves, selected_spots=selected.spots,
                capture_cashflows=capture, **source_kwargs)
            match_built_curve(actual, built.curve, built.pillars)
            return CurveCalibrationEvidence(
                    actual, built.pillars, built.cashflows,
                    cashflow_blocker="" if built.cashflows else "; ".join(dict.fromkeys(reasons)))
        except (ValueError, RuntimeError, ArithmeticError, KeyError) as exc:
            reasons.append(str(exc))
    raise ValueError("; ".join(dict.fromkeys(reasons)))


def build_source_calibration_evidence(
    paths: Mapping[str, Path], asof: date, role, selections: tuple[YieldReportSelection, ...],
) -> tuple[dict[str, CurveCalibrationEvidence], dict[str, str]]:
    """Use the same raw selected rates-market and existing helper construction.

    Quote and helper ledgers are independently reconstructed and reconciled to
    the built market. Missing source recipes or ledger types are nonfatal
    explicit coverage gaps, not interpolated or copied rows.
    """
    config = ET.parse(paths["curveConfigFile"]).getroot()
    definitions = {node.findtext("CurveId"): node
                   for node in config.findall("./YieldCurves/YieldCurve")}
    empty = frozenset()
    selected = build_selected_exposure_market(
        paths, asof, {"pricing": role},
        ExposurePortfolioRequirements(empty, empty, empty, empty, empty, False), ())
    conventions = ET.parse(paths["conventionsFile"]).getroot()
    results, blockers = {}, {}
    for selection in selections:
        node = definitions.get(selection.curve_id)
        if node is None or node.findtext("Currency") != selection.currency:
            blockers[selection.reference] = "selected curve definition missing or mismatched"
            continue
        segments = node.findall("./Segments/*")
        try:
            with source_curve_ql_state(asof, at_par_coupons=True):
                if len(segments) == 1 and segments[0].tag == "Direct":
                    built = build_selected_direct_zero_curve(
                        asof=asof, market_role=role,
                        object_section=selection.section, market_key=selection.market_key,
                        curve_config_file=paths["curveConfigFile"],
                        conventions_file=paths["conventionsFile"],
                        market_file=paths["marketDataFile"])
                    evidence = CurveCalibrationEvidence(built.result.curve, (), helper_free=True)
                elif len(segments) == 1 and segments[0].tag == "ZeroSpread":
                    reference_id = (segments[0].findtext("ReferenceCurve") or "").strip()
                    if not reference_id:
                        raise ValueError("zero-spread curve does not bind a reference")
                    dependencies = {
                        ref.rsplit("/", 1)[-1]: curve
                        for ref, curve in selected.curves.items()
                        if ref.rsplit("/", 1)[-1] == reference_id
                    }
                    built = build_curvebuilding_secondary_curves(
                        CurveBuildingSecondarySources(paths["curveConfigFile"],
                            paths["conventionsFile"], paths["marketDataFile"],
                            asof=asof),
                        (selection.curve_id,), dependencies)
                    evidence = CurveCalibrationEvidence(
                        built.curves[selection.curve_id], (), helper_free=True)
                else:
                    evidence = _ordinary_evidence(selection, paths, asof, selected, node, conventions)
                results[selection.reference] = evidence
        except (ValueError, RuntimeError, ArithmeticError, KeyError) as exc:
            blockers[selection.reference] = str(exc)
    return results, blockers
