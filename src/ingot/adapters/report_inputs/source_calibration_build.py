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
from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import source_curve_ql_state
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import build_ccs_source_yield_curve
from ingot.adapters.market_inputs.exposure_usd import ExposureUsdSources, build_exposure_usd_closure
from ingot.adapters.market_inputs.exposure_usd6m import build_exposure_usd6m_closure
from ingot.adapters.market_inputs.exposure_usd_in_eur import (
    ExposureUsdInEurSources, build_exposure_usd_in_eur_closure,
)
from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.adapters.ore_exposure_requirements import ExposurePortfolioRequirements
from ingot.adapters.ore_exposure_selected_market import build_selected_exposure_market
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup
from ingot.adapters.report_inputs.source_calibration_resettable import resettable_calibration_cashflows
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


def _normalize_pillars(pillars, *, fx_points_factor: float | None = None):
    def residual(p):
        if getattr(p, "kind", "") == "FX Forward" and fx_points_factor is not None:
            return p.residual * fx_points_factor
        return p.residual
    return tuple(HelperPillar(
        getattr(p, "quote_key", None) or p.key, p.quote, p.maturity,
        (p.implied_quote if hasattr(p, "implied_quote") else p.quote + residual(p)),
        residual(p),
    ) for p in pillars)


def _special_evidence(paths, asof, curves, spots) -> dict[str, CurveCalibrationEvidence]:
    """Reuse the already verified specialized market recipes as selected by raw role."""
    result = {}
    # These existing recipes have narrowly validated source contracts and are
    # not selected merely from a currency name. Ordinary curve builds remain
    # generic. If the recipes reject mutated source, retain an explicit blocker.
    source = ExposureUsdSources(paths["curveConfigFile"], paths["conventionsFile"],
                                paths["marketDataFile"], asof)
    if "Yield/USD/USD6M" in curves:
        try:
            base = build_exposure_usd_closure(source)
            reason = ""
            for capture in (True, False):
                try:
                    built = build_exposure_usd6m_closure(
                        source, base=base, usd3m=curves["Yield/USD/USD3M"],
                        capture_cashflows=capture)
                    result["Yield/USD/USD6M"] = CurveCalibrationEvidence(
                        built.usd6m, _normalize_pillars(built.pillars), built.cashflows,
                        cashflow_blocker=reason)
                    break
                except (ValueError, RuntimeError, ArithmeticError, KeyError) as exc:
                    reason = str(exc)
                    if not capture:
                        raise
        except (ValueError, RuntimeError, ArithmeticError, KeyError):
            pass
    if "Yield/USD/USD-IN-EUR" in curves:
        try:
            built = build_exposure_usd_in_eur_closure(ExposureUsdInEurSources(
                source.curveconfig, source.conventions, source.market, asof))
            reference = "Yield/USD/USD-IN-EUR"
            config = ET.parse(paths["curveConfigFile"]).getroot()
            curve_id = reference.rsplit("/", 1)[-1]
            node = next(n for n in config.findall("./YieldCurves/YieldCurve")
                        if n.findtext("CurveId") == curve_id)
            fx_id = next(n.findtext("Conventions") for n in node.findall("./Segments/CrossCurrency")
                         if n.findtext("Type") == "FX Forward")
            conventions = ET.parse(paths["conventionsFile"]).getroot()
            fx_node = next(n for n in conventions.findall("./FX")
                           if n.findtext("Id") == fx_id)
            pillars = _normalize_pillars(built.pillars, fx_points_factor=float(
                fx_node.findtext("PointsFactor")))
            reason = ""
            try:
                flows = resettable_calibration_cashflows(
                    reference=reference, curve=built.usd_in_eur, pillars=pillars,
                    asof=asof, paths=paths, available_curves=curves, selected_spots=spots)
            except (ValueError, RuntimeError, ArithmeticError, KeyError) as exc:
                flows, reason = (), str(exc)
            result[reference] = CurveCalibrationEvidence(
                built.usd_in_eur, pillars, flows, cashflow_blocker=reason)
        except (ValueError, RuntimeError, ArithmeticError, KeyError, StopIteration):
            pass
    return result


def _ordinary_evidence(selection, paths, asof, selected, special):
    reference, curve_id = selection.reference, selection.curve_id
    actual = selected.curves.get(reference)
    reasons = []
    if actual is None:
        raise ValueError(selected.blockers.get(reference, "selected rate curve was not built"))
    if reference in special:
        evidence = special[reference]
        match_built_curve(actual, evidence.curve, evidence.pillars)
        return evidence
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
                    capture_cashflows=capture, **source_kwargs)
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
    special = _special_evidence(paths, asof, selected.curves, selected.spots)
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
                    evidence = _ordinary_evidence(selection, paths, asof, selected, special)
                results[selection.reference] = evidence
        except (ValueError, RuntimeError, ArithmeticError, KeyError) as exc:
            blockers[selection.reference] = str(exc)
    return results, blockers
