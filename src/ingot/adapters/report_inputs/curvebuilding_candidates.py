"""Verified curve recipe selection and raw discount-factor sampling."""
from __future__ import annotations

from datetime import date
from math import isfinite
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_eur_swap_curves import EurSwapMarketSources, build_eur_swap_curve_closure
from ingot.adapters.market_inputs.exposure_eur import ExposureEurSources, build_exposure_eur_closure
from ingot.adapters.market_inputs.exposure_usd import ExposureUsdSources, build_exposure_usd_closure
from ingot.adapters.market_inputs.exposure_usd6m import build_exposure_usd6m_closure
from ingot.adapters.market_inputs.exposure_usd_in_eur import (
    ExposureUsdInEurSources,
    build_exposure_usd_in_eur_closure,
)
from ingot.adapters.market_inputs.curvebuilding_raw import CurveBuildingRawSources, build_curvebuilding_raw_curves
from ingot.adapters.report_inputs.curvebuilding_source_contracts import (
    _curve_nodes,
    _normal_form,
    _reference,
)
from ingot.ore_definitions.curves import UnsupportedCurvesReport
from ingot.market_types import ResolvedMarketRole

def _curve_from_snapshot(snapshot) -> ql.YieldTermStructure:
    if not snapshot.curve_id or snapshot.day_counter != "A365F" or not snapshot.knots:
        raise UnsupportedCurvesReport("selected EUR projection snapshot has an unexpected identity")
    curve = ql.DiscountCurve(
        [ql.Date(day.day, day.month, day.year) for day, _ in snapshot.knots],
        [float(value) for _, value in snapshot.knots],
        ql.Actual365Fixed(),
    )
    curve.enableExtrapolation()
    return curve

def _verified_candidates(
    selected: tuple[tuple[str, str, str], ...],
    curve_config: Mapping[str, ET.Element],
    builder_config: Mapping[str, ET.Element],
    builder_curve_config_path: Path,
    conventions_path: Path,
    market_data_path: Path,
    market_config_path: Path,
    pricing_role: ResolvedMarketRole,
    asof: date,
    case_id: str,
    actual_curve_config_path: Path,
) -> tuple[dict[str, ql.YieldTermStructure], dict[str, str]]:
    supported_ids = {
        "EUR1D", "EUR3M", "USD1D", "USD3M", "USD6M", "USD-IN-EUR",
        "GBP1D", "GBP3M", "GBP6M", "CHF1D", "CHF3M", "CHF6M", "JPY1D", "JPY6M",
    }
    cross_ids = {"EUR-IN-USD", "GBP-IN-USD", "GBP-IN-EUR"}
    wanted: dict[str, str] = {}
    blockers: dict[str, str] = {}
    euribor_reference = pricing_role.objects["IndexForwardingCurves"].values.get(
        "EUR-EURIBOR-6M")
    euribor_curve_id = None
    if euribor_reference:
        parsed_euribor = _reference(euribor_reference)
        if parsed_euribor is not None and parsed_euribor[0] == "EUR":
            euribor_curve_id = parsed_euribor[1]
            supported_ids.add(euribor_curve_id)
    for _, name, reference in selected:
        parsed = _reference(reference)
        if parsed is None:
            blockers[reference] = "only direct Yield/<currency>/<curveId> sources are supported"
            continue
        currency, curve_id = parsed
        actual = curve_config.get(curve_id)
        baseline = builder_config.get(curve_id)
        if curve_id in cross_ids:
            if case_id != "CurveBuilding/ore_discountratio_eur.xml":
                blockers[reference] = "cross-currency discount-ratio recipe is not selected by this raw case"
            elif actual is None or (actual.findtext("Currency") or "").strip() != currency:
                blockers[reference] = "selected cross-currency source differs from its raw curve identity"
            else:
                # These three custom definitions are checked against their exact
                # pinned raw config and conventions by the dedicated builder.
                wanted[reference] = curve_id
            continue
        if actual is None or baseline is None:
            blockers[reference] = "raw and verified builder curve definitions must both exist"
            continue
        if (actual.findtext("Currency") or "").strip() != currency:
            blockers[reference] = "selected currency differs from raw YieldCurve currency"
            continue
        if _normal_form(actual) != _normal_form(baseline):
            blockers[reference] = "raw curve definition differs from verified builder recipe"
            continue
        if curve_id not in supported_ids:
            blockers[reference] = "no verified Python builder exists for this curve recipe"
            continue
        wanted[reference] = curve_id

    candidates: dict[str, ql.YieldTermStructure] = {}
    sources = ExposureUsdSources(
        builder_curve_config_path, conventions_path, market_data_path, asof
    )
    wanted_ids = set(wanted.values())
    raw_curve_ids = wanted_ids & {
        "GBP1D", "GBP3M", "GBP6M", "CHF1D", "CHF3M", "CHF6M", "JPY1D", "JPY6M",
        "EUR-IN-USD", "GBP-IN-USD", "GBP-IN-EUR",
    }
    if raw_curve_ids:
        raw_config = (
            actual_curve_config_path
            if case_id == "CurveBuilding/ore_discountratio_eur.xml"
            else builder_curve_config_path
        )
        closure = build_curvebuilding_raw_curves(
            CurveBuildingRawSources(
                raw_config, builder_curve_config_path, conventions_path, market_data_path, asof
            )
        )
        if closure.asof != asof:
            raise UnsupportedCurvesReport("raw CurveBuilding builder asof differs from original request")
        raw_curves = closure.curves
        for reference, curve_id in wanted.items():
            if curve_id in raw_curve_ids and curve_id in raw_curves:
                candidates[reference] = raw_curves[curve_id]
    if wanted_ids & {"EUR1D", "EUR3M"} and "USD-IN-EUR" not in wanted_ids:
        eur = build_exposure_eur_closure(
            ExposureEurSources(builder_curve_config_path, conventions_path, market_data_path, asof)
        )
        if eur.asof != asof:
            raise UnsupportedCurvesReport("verified EUR builder asof differs from original request")
        candidates.update({"Yield/EUR/EUR1D": eur.eur1d, "Yield/EUR/EUR3M": eur.eur3m})
    if wanted_ids & {"USD1D", "USD3M"} and not wanted_ids & {"USD6M", "USD-IN-EUR"}:
        usd = build_exposure_usd_closure(sources)
        if usd.asof != asof:
            raise UnsupportedCurvesReport("verified USD builder asof differs from original request")
        candidates.update({"Yield/USD/USD1D": usd.usd1d, "Yield/USD/USD3M": usd.usd3m})
    if "USD6M" in wanted_ids:
        usd6m = build_exposure_usd6m_closure(sources)
        if usd6m.asof != asof:
            raise UnsupportedCurvesReport("verified USD6M builder asof differs from original request")
        candidates.update({
            "Yield/USD/USD1D": usd6m.usd1d,
            "Yield/USD/USD3M": usd6m.usd3m,
            "Yield/USD/USD6M": usd6m.usd6m,
        })
    if "USD-IN-EUR" in wanted_ids:
        cross = build_exposure_usd_in_eur_closure(
            ExposureUsdInEurSources(
                builder_curve_config_path, conventions_path, market_data_path, asof
            )
        )
        if cross.asof != asof:
            raise UnsupportedCurvesReport("verified cross-currency builder asof differs from request")
        candidates.update({
            "Yield/EUR/EUR1D": cross.eur1d,
            "Yield/EUR/EUR3M": cross.eur3m,
            "Yield/USD/USD3M": cross.usd3m,
            "Yield/USD/USD-IN-EUR": cross.usd_in_eur,
        })
    if euribor_curve_id is not None and euribor_curve_id in wanted_ids:
        closure = build_eur_swap_curve_closure(
            EurSwapMarketSources(builder_curve_config_path, conventions_path,
                                 market_data_path, market_config_path),
            asof, pricing_role, required_indices=("EUR-EURIBOR-6M",))
        if closure.asof != asof or closure.euribor_6m.curve_id != euribor_curve_id:
            raise UnsupportedCurvesReport("selected EUR projection builder identity differs from request")
        candidates[euribor_reference] = _curve_from_snapshot(closure.euribor_6m)

    for reference in wanted:
        if reference not in candidates:
            blockers[reference] = "verified curve builder did not produce the selected source"
    return candidates, blockers

def _sample_curve(
    curve: ql.YieldTermStructure, asof: date, grid: tuple[tuple[str, date], ...]
) -> tuple[float, ...]:
    expected = ql.Date(asof.day, asof.month, asof.year)
    if curve.referenceDate() != expected:
        raise UnsupportedCurvesReport("verified builder curve reference date differs from raw asof")
    values = tuple(
        float(curve.discount(ql.Date(day.day, day.month, day.year), True))
        for _, day in grid
    )
    if any(not isfinite(value) or value <= 0 for value in values):
        raise UnsupportedCurvesReport("verified source curve produced invalid discount factors")
    return values
