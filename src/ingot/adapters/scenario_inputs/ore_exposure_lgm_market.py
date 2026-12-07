"""Bind source-selected ORE curves to an exact generated LGM path identity."""
from __future__ import annotations

from ingot.adapters.scenario_inputs.ore_exposure_model import OreExposureModelSource
from ingot.adapters.scenario_inputs.ore_exposure_paths import (
    OreExposureGeneratedPaths, OreExposureScenarioMarket, _GridCurveView, _curve_map,
)
from ingot.errors import UnsupportedInputError
from ingot.scenario_pricing.lgm_market import LgmCurveBinding, LgmScenarioMarket
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec


def build_ore_lgm_scenario_market(
    source: OreExposureModelSource,
    selected_market: OreExposureScenarioMarket,
    generated: OreExposureGeneratedPaths,
) -> LgmScenarioMarket:
    """Build conditional pricing views from the same role objects as path generation."""
    if selected_market.asof != source.asof:
        raise UnsupportedInputError("selected ORE scenario market asof differs from model source")
    _, _, _ = _curve_map(source, selected_market)
    hashes = dict(generated.source_sha256)
    if any(hashes.get(f"market:{name}") != digest
           for name, digest in selected_market.source_sha256.items()):
        raise UnsupportedInputError("generated LGM paths differ from selected market source hashes")

    rate_params = dict(source.rate_params)
    model_refs = dict(source.model_discount_references)
    model_views = {
        currency: _GridCurveView(
            reference, selected_market.discount_curves[reference], source,
            selected_market.object_provenance[reference],
            model_day_counter=rate_params[currency].model_day_counter,
        )
        for currency, reference in model_refs.items()
    }
    cross = source.model.cross_asset
    spec = CrossAssetLgmSpec(
        cross.domestic_currency, cross.currencies, source.rate_params,
        tuple((currency, model_views[currency]) for currency in cross.currencies),
        source.fx_factors, cross.correlation, cross.measure, source.grid.model_clock,
    )
    curve_views = dict(model_views)

    def view(reference: str, *, forwarding: bool = False):
        if reference not in curve_views:
            curves = selected_market.forward_curves if forwarding else selected_market.discount_curves
            try:
                curve = curves[reference]
                provenance = selected_market.object_provenance[reference]
            except KeyError as exc:
                kind = "forwarding" if forwarding else "discount"
                raise UnsupportedInputError(
                    f"selected ORE {kind} curve is unavailable: {reference}") from exc
            curve_views[reference] = _GridCurveView(
                reference, curve, source, provenance)
        return curve_views[reference]

    discounts = {
        currency: LgmCurveBinding(currency, reference, view(reference))
        for currency, reference in source.scenario_discount_references
    }
    projections = {
        index: LgmCurveBinding(index.split("-", 1)[0], reference,
                               view(reference, forwarding=True))
        for index, reference in source.forward_references
    }
    return LgmScenarioMarket(generated.scenarios, spec, discounts, projections)


__all__ = ["build_ore_lgm_scenario_market"]
