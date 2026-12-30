"""Bind source-selected ORE curves to an exact generated LGM path identity."""
from __future__ import annotations

from ingot.adapters.scenario_inputs.ore_exposure_model import OreExposureModelSource
from ingot.adapters.scenario_inputs.ore_exposure_paths import (
    OreExposureGeneratedPaths, OreExposureScenarioMarket, _GridCurveView, _curve_map,
)
from ingot.errors import UnsupportedInputError
from ingot.curve_views import curve_fingerprint
from ingot.scenario_pricing.lgm_market import LgmCurveBinding, LgmScenarioMarket
from ingot.scenario_pricing.curve_grid_validation import scenario_curve_fingerprint_key
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec


def build_ore_lgm_scenario_market(
    source: OreExposureModelSource,
    selected_market: OreExposureScenarioMarket,
    generated: OreExposureGeneratedPaths,
    *, fixing_update_dates=None,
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
    model_curves = (dict(selected_market.discount_curves)
                    | dict(selected_market.calibration_discount_curves)
                    if source.model_discount_role == "lgmcalibration"
                    else selected_market.discount_curves)
    model_views = {
        currency: _GridCurveView(
            reference, model_curves[reference], source,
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
    # Market bindings carry the raw source role curve and its role fingerprint.
    # The model-discount views remain attached only to the LGM spec above.
    curve_views = {}
    conditional_cache = {}

    def view(reference: str, *, forwarding: bool = False):
        role = "projection" if forwarding else "discount"
        key = (role, reference)
        if key not in curve_views:
            curves = selected_market.forward_curves if forwarding else selected_market.discount_curves
            try:
                curve = curves[reference]
                provenance = selected_market.object_provenance[reference]
            except KeyError as exc:
                kind = "forwarding" if forwarding else "discount"
                raise UnsupportedInputError(
                    f"selected ORE {kind} curve is unavailable: {reference}") from exc
            curve_views[key] = _GridCurveView(
                reference, curve, source, provenance)
        return curve_views[key]

    def conditional_view(reference: str, *, forwarding: bool, currency: str):
        key = (reference, forwarding, currency.upper())
        if key in conditional_cache:
            return conditional_cache[key]
        raw = view(reference, forwarding=forwarding)
        recipe = selected_market.scenario_curve_grid
        if recipe is None:
            conditional_cache[key] = raw
            return raw
        curves = selected_market.forward_curves if forwarding else selected_market.discount_curves
        raw_curve = curves[reference]
        sampled = recipe.sample(raw_curve, source.asof)
        # Retain this as-of sample as a source/grid integrity witness. Runtime
        # path pricing uses the raw selected binding above and rebuilds the
        # tenor curve after each scenario-date move, as ORE does.
        sampled_view = _GridCurveView(
            reference, sampled, source, selected_market.object_provenance[reference],
            model_day_counter=rate_params[currency].model_day_counter,
        )
        # Path generation fingerprints the selected raw role curve, not the
        # model-discount view (which may carry a model day-counter override).
        role_fingerprint_view = _GridCurveView(
            reference, raw_curve, source, selected_market.object_provenance[reference])
        source_fingerprint = curve_fingerprint(
            role_fingerprint_view, generated.scenarios.grid.calendar_dates,
            generated.scenarios.grid.model_times,
        )
        role = "projection" if forwarding else "discount"
        fingerprint = generated.scenarios.curve_fingerprints.get(
            scenario_curve_fingerprint_key(role, reference),
            generated.scenarios.curve_fingerprints.get(reference))
        if source_fingerprint != fingerprint:
            raise UnsupportedInputError(
                f"scenario grid source curve differs from generated paths: {reference}")
        sampled_view.source_curve_fingerprint = source_fingerprint
        sampled_view.scenario_curve_grid_sha256 = recipe.digest
        conditional_cache[key] = sampled_view
        return sampled_view

    discounts = {
        currency: LgmCurveBinding(currency, reference, view(reference))
        for currency, reference in source.scenario_discount_references
    }
    projections = {
        index: LgmCurveBinding(index.split("-", 1)[0], reference,
                               view(reference, forwarding=True))
        for index, reference in source.forward_references
    }
    if selected_market.scenario_curve_grid is None:
        conditional_discounts = {}
        conditional_projections = {}
    else:
        conditional_discounts = {
            currency: conditional_view(reference, forwarding=False, currency=currency)
            for currency, reference in source.scenario_discount_references
        }
        conditional_projections = {
            index: conditional_view(reference, forwarding=True,
                                   currency=index.split("-", 1)[0])
            for index, reference in source.forward_references
        }
    return LgmScenarioMarket(
        generated.scenarios, spec, discounts, projections,
        conditional_discounts, conditional_projections, selected_market.scenario_curve_grid,
        fixing_update_dates=(fixing_update_dates if fixing_update_dates is not None else
            (generated.scenarios.identity.clock_reference_date,
             *generated.closeout_grid.valuation_dates)
            if generated.closeout_grid is not None
            else generated.scenarios.grid.calendar_dates),
    )


def iter_ore_lgm_scenario_markets(source, selected, generated_slabs):
    """Bind forward ActualDate path children to one detached exact source geometry."""
    geometry = None
    source_hashes = None
    for generated in generated_slabs:
        paths = generated.scenarios
        if geometry is None:
            pricing = build_ore_lgm_scenario_market(
                source, selected, generated, fixing_update_dates=paths.grid.calendar_dates)
            geometry = pricing._moving_curve.source_geometry()
            source_hashes = generated.source_sha256
        else:
            if generated.source_sha256 != source_hashes:
                raise UnsupportedInputError("forward pricing slab source hashes differ")
            pricing = LgmScenarioMarket(paths, geometry.spec, geometry.discount_curves,
                geometry.projection_curves, geometry.conditional_discount_curves,
                geometry.conditional_projection_curves, geometry.grid,
                fixing_update_dates=paths.grid.calendar_dates)
            pricing._moving_curve.reuse_source_geometry(geometry)
        yield generated, pricing
        del generated, pricing, paths


__all__ = ["build_ore_lgm_scenario_market"]
