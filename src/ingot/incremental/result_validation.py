"""Bind candidate public result structure and source receipts before publication."""
from __future__ import annotations

from ingot.domain.analytics_request import AnalyticsRequest
from ingot.domain.analytics_results import AnalyticsResult
from ingot.domain.native_analytics import NativeExposureResult, NativeXvaResult
from ingot.market.native_inputs import DatedCurve
from ingot.market.native_recipe_types import NativeCurveRecipe
from ingot.simulation.paths import ScenarioPaths

from .audit import StageExecution


def validate_stage_result(snapshot, candidate):
    if type(candidate) is not StageExecution:
        raise TypeError("stage adapter must return a typed StageExecution")
    if candidate.source_digest != snapshot.source_digest:
        raise ValueError("stage result is not bound to proposed source")
    request, result = snapshot.request, candidate.result
    if isinstance(request, AnalyticsRequest):
        if type(result) is not AnalyticsResult:
            raise TypeError("expected native AnalyticsResult")
        selected = request.analytics
        if ((result.pricing is not None) != selected.pricing
                or (result.sensitivity is not None) != selected.sensitivity
                or (result.xva is not None) != selected.xva
                or (result.simulation is not None) != (
                    selected.simulation or selected.exposure or selected.xva)
                or (result.exposure is not None) != (selected.exposure or selected.xva)):
            raise ValueError("stage result differs from selected analytics")
        if result.pricing is not None and (
                result.pricing.context != request.context
                or tuple(row.trade_id for row in result.pricing.trades) !=
                   tuple(row.trade_id for row in request.portfolio.trades)):
            raise ValueError("stage result trade/context axes differ from source")
        if (result.market.configuration_id != request.market_configuration.configuration_id
                or result.market.discount_roles != tuple(sorted(
                    request.market_configuration.discount_curves.items()))
                or result.market.projection_roles != tuple(sorted(
                    request.market_configuration.projection_curves.items()))
                or result.market.provenance != request.market.provenance
                or result.market.index_conventions != request.market.index_conventions):
            raise ValueError("stage result market routing differs from source")
        sources = {curve.curve_id: curve for curve in request.market.curves}
        built = {curve.curve_id: curve for curve in result.market.built_curves}
        identities = dict(result.market.curve_identities)
        if set(sources) != set(built) or set(sources) != set(identities):
            raise ValueError("stage built curve inventory differs from source")
        if any(curve.resolve(request.context.asof).source_identity != identities[key]
               for key, curve in built.items()):
            raise ValueError("stage curve identity differs from built nodes")
        if any(isinstance(curve, DatedCurve) and curve != built[key]
               for key, curve in sources.items()):
            raise ValueError("stage explicit dated nodes differ from source")
        calibrations = {row.curve_id: row for row in result.market.curve_calibrations}
        recipes = {key: source for key, source in sources.items()
                   if isinstance(source, NativeCurveRecipe)}
        if set(calibrations) != set(recipes):
            raise ValueError("stage recipe calibration inventory differs from source")
        for key, recipe in recipes.items():
            evidence = calibrations[key]
            if (evidence.dependency_identity != identities.get(recipe.discount_curve_id)
                    or {row.quote_key: row.quote for row in evidence.pillars} !=
                       {row.quote_id: row.rate for row in recipe.quotes}):
                raise ValueError("stage calibration quote/dependency receipt differs from source")
        paths, exposure, xva = result.simulation, result.exposure, result.xva
    else:
        if not (type(result) is tuple and len(result) == 3
                and type(result[0]) is ScenarioPaths and type(result[1]) is NativeExposureResult
                and type(result[2]) is NativeXvaResult):
            raise TypeError("expected native cross-currency paths/exposure/XVA tuple")
        paths, exposure, xva = result
    if paths is not None and (
            paths.base_currency != request.context.base_currency
            or paths.grid.calendar_dates[0] != request.context.asof
            or len(paths.path_ids) != request.scenario.path_count
            or paths.index_convention_identity != request.market.index_conventions.identity):
        raise ValueError("stage scenario axes differ from source")
    if exposure is not None and (
            exposure.raw_cube.identity != paths.identity
            or exposure.raw_cube.dates != paths.grid.calendar_dates
            or exposure.raw_cube.trade_ids != tuple(row.trade_id for row in request.portfolio.trades)
            or exposure.observations != request.scenario.observation_dates
            or exposure.assignments.netting_sets != tuple(row.netting_set for row in request.portfolio.trades)):
        raise ValueError("stage exposure axes differ from source")
    if xva is not None and set(xva.by_netting_set) != {
            row.netting_set for row in request.credit.netting_sets}:
        raise ValueError("stage credit netting axes differ from source")
