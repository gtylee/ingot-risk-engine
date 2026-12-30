"""Generate source-configured CCS paths from resolved calibration fits."""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite
from typing import Mapping

from ingot.adapters.market_inputs.exposure_ccs_fx_calibration import (
    build_exposure_ccs_fx_calibration_inputs,
)
from ingot.adapters.market_inputs.exposure_ccs_ir_calibration import (
    CcsIrCalibrationInputs,
)
from ingot.adapters.market_inputs.exposure_ccs_ir_instruments import _curve_view, _pydate
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.model_inputs.rates_fx_marginal import resolve_rates_fx_marginal
from ingot.adapters.scenario_inputs.ore_exposure_model import load_ore_exposure_model
from ingot.adapters.scenario_inputs.ore_exposure_model_config import transform_lgm_parameters
from ingot.adapters.scenario_inputs.ore_exposure_lgm_market import build_ore_lgm_scenario_market, iter_ore_lgm_scenario_markets
from ingot.adapters.scenario_inputs.ore_exposure_paths import (
    OreExposureGeneratedPaths, OreExposureScenarioMarket, generate_ore_exposure_paths,
    iter_ore_exposure_path_slabs,
)
from ingot.adapters.scenario_inputs.ore_exposure_sim_market_grid import (
    resolve_ore_exposure_sim_market_grid,
)
from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.calibration.lgm.types import CalibrationResult
from ingot.calibration.minimal_setup.fx_fit import GaussianFxCalibrationFit
from ingot.conventions.daycounts import year_fraction
from ingot.errors import UnsupportedInputError
from ingot.scenario_identity import canonical_day_counter
from ingot.simulation import LGMParams
from ingot.simulation.cross_asset_lgm import FxLgmFactor
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket


@dataclass(frozen=True, slots=True)
class ExposureCCSLgmRun:
    """One calibrated ORE path run and its matching conditional pricing market."""

    generated_paths: OreExposureGeneratedPaths
    pricing_market: LgmScenarioMarket

    def __post_init__(self) -> None:
        paths = self.generated_paths.scenarios
        if (self.pricing_market.paths is not paths
                or self.pricing_market.measure_currency != paths.measure_currency
                or self.pricing_market.spec.process_clock != paths.grid.model_clock):
            raise ValueError("CCS pricing market must retain the exact generated ORE path identity")


def _selected_role_market(
    assembly: ExposureMarketAssembly, ir_inputs: CcsIrCalibrationInputs, source,
) -> OreExposureScenarioMarket:
    source_hashes = dict(assembly.source_sha256)
    source_hashes["simulationFile"] = assembly.simulation_source.source_sha256
    simulation = assembly.roles.get("simulation")
    if simulation is None:
        raise UnsupportedInputError("CCS calibrated paths require the selected simulation market role")
    discount_refs = {
        reference for _currency, reference in (
            *source.model_discount_references, *source.scenario_discount_references)
    }
    ccs_market = assembly.ccs_calibration_market
    forward_refs = {reference for _index, reference in source.forward_references}
    spot_refs = {binding.source_reference for binding in source.fx_spot_bindings}
    all_refs = discount_refs | forward_refs | spot_refs
    if not discount_refs or not forward_refs or not spot_refs:
        raise UnsupportedInputError("selected CCS simulation role is missing curves or FX spots")
    # Preserve the selected discount/index role all the way into the path
    # market. A raw reference may legitimately be reused in both roles while
    # the two ORE structures have distinct spreaded offsets.
    simulation_discounts = {}
    simulation_forwards = {}
    # Keep calibration and simulation bindings in separate namespaces. A
    # reference can be identical across roles while the role-selected curves
    # differ (for example, under a configured simulation bump).
    calibration_discounts = {}
    if ccs_market is not None:
        for basket in ir_inputs.baskets.values():
            reference = basket.discount_curve_reference
            curve = ccs_market.curve_for(basket.discount_curve_role, reference)
            if curve is None:
                raise UnsupportedInputError(
                    f"selected CCS calibration curve is unavailable: {reference}")
            calibration_discounts[reference] = curve
    for market_key, reference in simulation.selector.objects["DiscountingCurves"].values.items():
        curve = simulation.discount_curves.get(market_key)
        if curve is not None:
            simulation_discounts[reference] = curve
    for market_key, reference in simulation.selector.objects["IndexForwardingCurves"].values.items():
        curve = simulation.index_curves.get(market_key)
        if curve is not None:
            simulation_forwards[reference] = curve
    source_spots = dict(assembly.available_fx_spots)
    if ccs_market is not None:
        for reference, spot in ccs_market.fx_spots.items():
            source_spots.setdefault(reference, spot.value)
    selected_discounts = {reference: simulation_discounts.get(reference) for reference in discount_refs}
    selected_forwards = {reference: simulation_forwards.get(reference) for reference in forward_refs}
    if ccs_market is not None:
        for reference in discount_refs:
            selected_discounts[reference] = selected_discounts[reference] or ccs_market.curve_for(
                "DiscountingCurves", reference)
        for reference in forward_refs:
            selected_forwards[reference] = selected_forwards[reference] or ccs_market.curve_for(
                "IndexForwardingCurves", reference)
    missing_curves = ({reference for reference, curve in selected_discounts.items() if curve is None}
                      | {reference for reference, curve in selected_forwards.items() if curve is None})
    missing_spots = spot_refs - set(source_spots)
    if missing_curves or missing_spots:
        raise UnsupportedInputError(
            f"selected CCS simulation objects are unavailable: curves={sorted(missing_curves)}, "
            f"spots={sorted(missing_spots)}")
    lineage = repr((tuple(sorted(source_hashes.items())),
                    tuple(sorted(assembly.curve_quote_key_sha256.items())))
                   ).encode("utf-8")
    provenance = {
        reference: sha256(reference.encode("utf-8") + b"\0" + lineage).hexdigest()
        for reference in all_refs | set(calibration_discounts)
    }
    role_configs = {
        name: item.selector.selected_configuration
        for name, item in assembly.roles.items()
    }
    simulation_bytes = assembly.source_files["simulationFile"].read_bytes()
    simulation_digest = dict(source.source_sha256)["simulation_xml"]
    grid = resolve_ore_exposure_sim_market_grid(
        simulation_bytes, expected_sha256=simulation_digest,
    )
    return OreExposureScenarioMarket(
        assembly.asof,
        {reference: curve for reference, curve in selected_discounts.items()
         if curve is not None},
        {reference: selected_forwards[reference] for reference in forward_refs},
        {reference: source_spots[reference] for reference in spot_refs},
        role_configs, provenance, source_hashes, grid,
        calibration_discount_curves=calibration_discounts,
    )


def _validate_ir_curve_closure(assembly, market, ir_inputs, ir_results) -> dict[str, LGMParams]:
    if set(ir_inputs.baskets) != set(ir_results):
        raise UnsupportedInputError("CCS IR results must cover all selected calibration baskets")
    source_hashes = tuple(sorted(market.source_sha256.items()))
    simulation_model = resolve_rates_fx_marginal(
        assembly.source_files["simulationFile"].read_bytes()).model
    if simulation_model.source_sha256 != market.source_sha256.get("simulationFile"):
        raise UnsupportedInputError("CCS LGM transformation source differs from selected simulation")
    configurations = {model.currency: model
                      for model in simulation_model.cross_asset.rate_models}
    rate_params = {}
    for factor, basket in ir_inputs.baskets.items():
        result = ir_results[factor]
        if (not isinstance(result, CalibrationResult) or not result.success
                or result.instruments != basket.instruments
                or result.source_curve_digest != basket.spec.source_curve_digest
                or result.model_reference_date != basket.spec.asof
                or result.model_day_counter != basket.spec.model_day_counter
                or result.kappa != basket.spec.kappa):
            raise UnsupportedInputError(f"CCS IR fit differs from its selected source basket: {factor}")
        expected_projections = tuple(sorted(basket.projection_curves))
        if tuple(result.projection_curve_digests) != expected_projections:
            raise UnsupportedInputError(f"CCS IR projection fits differ from selected roles: {factor}")
        references = {basket.discount_curve_reference}
        references.update(basket.projection_curve_references)
        required_dates_by_reference = {
            basket.discount_curve_reference: [
                day for instrument in basket.instruments for day in instrument.curve_dates
            ],
        }
        for instrument, reference in zip(
                basket.instruments, basket.projection_curve_references, strict=True):
            required_dates_by_reference.setdefault(reference, []).extend(instrument.curve_dates)
        projection_digest_by_reference = {
            reference: instrument.projection_curve_digest
            for instrument, reference in zip(
                basket.instruments, basket.projection_curve_references, strict=True)
        }
        for reference in references:
            curve_role = (basket.discount_curve_role if reference == basket.discount_curve_reference
                          else "IndexForwardingCurves")
            ql_curve = market.curve_for(curve_role, reference)
            if ql_curve is None:
                ql_curve = assembly.available_curves.get(reference)
            if ql_curve is None:
                raise UnsupportedInputError(f"selected CCS calibration curve is unavailable: {reference}")
            role = "discount" if reference == basket.discount_curve_reference else "projection"
            through_date = max(
                _pydate(ql_curve.maxDate()), max(required_dates_by_reference[reference]))
            view = _curve_view(
                ql_curve, reference, source_hashes, role=role,
                through_date=through_date,
            )
            expected = (basket.spec.source_curve_digest if role == "discount"
                        else source_curve_digest(basket.projection_curves[
                            projection_digest_by_reference[reference]]))
            if source_curve_digest(view) != expected:
                raise UnsupportedInputError(f"selected CCS curve economics differ: {reference}")
        untransformed = LGMParams(
            result.alpha_times, result.alpha_values, (), (result.kappa,),
            model_reference_date=result.model_reference_date,
            model_day_counter=result.model_day_counter,
            provenance=(f"ccs-selected-fit:{result.calibration_digest};"
                        f"simulation={market.source_sha256['simulationFile']}"),
        )
        try:
            config = configurations[basket.request.currency]
        except KeyError as exc:
            raise UnsupportedInputError(
                f"CCS LGM source has no rate configuration for {basket.request.currency}") from exc
        rate_params[basket.request.currency] = transform_lgm_parameters(untransformed, config)
    return rate_params


def _resolve_exposure_ccs_model_market(
    assembly: ExposureMarketAssembly,
    ir_inputs: CcsIrCalibrationInputs,
    ir_results: Mapping[str, CalibrationResult],
    fx_results: Mapping[str, GaussianFxCalibrationFit],
):
    """Resolve calibrated model and selected scenario market inputs once."""
    if not isinstance(assembly, ExposureMarketAssembly):
        raise TypeError("resolved ORE Exposure market assembly is required")
    market = assembly.ccs_calibration_market
    if market is None:
        raise UnsupportedInputError("selected ORE market has no CCS calibration closure")
    try:
        assembly.assert_sources_unchanged()
        source_hashes = tuple(sorted(market.source_sha256.items()))
        if (set(market.source_sha256) - set(assembly.source_files)
                or market.source_sha256["simulationFile"]
                != assembly.simulation_source.source_sha256
                or market.requests.factor_order != assembly.simulation_source.factor_order
                or ir_inputs.source_sha256 != source_hashes):
            raise UnsupportedInputError("CCS calibration source identity differs from its entrypoint")

        selected_fx_inputs = build_exposure_ccs_fx_calibration_inputs(
            market=market, source_files=assembly.source_files,
            ir_inputs=ir_inputs, ir_results=ir_results,
            available_curves=assembly.available_curves,
        )
        if set(fx_results) != set(selected_fx_inputs.baskets):
            raise UnsupportedInputError("CCS FX fits must cover every selected FX factor")
        rate_params = _validate_ir_curve_closure(
            assembly, market, ir_inputs, ir_results)
        fx_factors = {}
        for factor, basket in selected_fx_inputs.baskets.items():
            fit = fx_results[factor]
            expected_digests = tuple(sorted(basket.inputs.curve_digests))
            expected_times = tuple(year_fraction(
                basket.inputs.model_day_counter, basket.inputs.asof, target.expiry)
                for target in basket.inputs.targets)
            if (not isinstance(fit, GaussianFxCalibrationFit)
                    or fit.source_hashes != source_hashes
                    or tuple(sorted(fit.curve_digests)) != expected_digests
                    or fit.model_day_counter != basket.inputs.model_day_counter
                    or len(fit.expiry_times) != len(expected_times)
                    or any(abs(actual - expected) > 1e-12
                           for actual, expected in zip(fit.expiry_times, expected_times, strict=True))
                    or fit.sigma_times != fit.expiry_times[:-1]
                    or len(fit.sigma_values) != len(basket.inputs.targets)
                    or len(fit.sigma_times) + 1 != len(fit.sigma_values)
                    or not all(isfinite(value) and value >= 0 for value in fit.sigma_values)
                    or not all(isfinite(value) for value in (
                        *fit.price_residuals, *fit.discount_errors, *fit.forward_errors))
                    or max(map(abs, fit.price_residuals), default=float("inf")) > 1e-8
                    or max(map(abs, fit.discount_errors), default=float("inf")) > 1e-10
                    or max(map(abs, fit.forward_errors), default=float("inf")) > 1e-10):
                raise UnsupportedInputError(f"CCS FX fit differs from selected source basket: {factor}")
            reference_curves = (
                (basket.domestic_curve_reference, "domestic"),
                (basket.foreign_curve_reference, "foreign"),
            )
            curve_digests = dict(basket.inputs.curve_digests)
            for reference, role in reference_curves:
                ql_curve = market.curve_for("DiscountingCurves", reference)
                if ql_curve is None:
                    ql_curve = assembly.available_curves.get(reference)
                if ql_curve is None:
                    raise UnsupportedInputError(f"selected CCS FX curve is unavailable: {reference}")
                view = _curve_view(
                    ql_curve, reference, source_hashes, role="discount")
                if source_curve_digest(view) != curve_digests.get(role):
                    raise UnsupportedInputError(f"selected CCS FX curve economics differ: {reference}")
            fx_factors[factor] = FxLgmFactor(
                basket.foreign_currency, basket.domestic_currency,
                fit.sigma_times, fit.sigma_values,
            )

        source = load_ore_exposure_model(
            assembly.entrypoint, calibrated_rate_params=rate_params,
            calibrated_fx_factors=fx_factors,
            calibration_source_sha256=market.source_sha256,
            rates_fx_marginal=market.rates_fx_marginal, paths=assembly.run_paths,
        )
        # ORE calibrates the LGM parameters on lgmcalibration curves, then
        # CrossAssetModelBuilder relinks the finished model to the simulation
        # configuration. Keep the basket curves bound above for fit validation;
        # the generated dynamics and numeraires use the final simulation role.
        source = replace(
            source,
            model_discount_references=source.scenario_discount_references,
            model_discount_role="simulation",
        )
        if (source.model.cross_asset.factor_order != market.requests.factor_order
                or canonical_day_counter(source.model.process.day_counter)
                != canonical_day_counter(source.grid.model_clock)):
            raise UnsupportedInputError("resolved CCS model order or process clock changed before simulation")
        for name, resolved in source.market_roles.items():
            selected = assembly.roles.get(name)
            if (selected is None
                    or selected.selector.selected_configuration != resolved.selected_configuration):
                raise UnsupportedInputError(f"CCS market role changed before simulation: {name}")
        scenario_market = _selected_role_market(assembly, ir_inputs, source)
    except UnsupportedInputError:
        raise
    except (KeyError, ValueError, OSError) as exc:
        raise UnsupportedInputError(f"selected CCS calibration cannot be simulated: {exc}") from exc
    return source, scenario_market


def generate_exposure_ccs_calibrated_paths(
    assembly: ExposureMarketAssembly,
    ir_inputs: CcsIrCalibrationInputs,
    ir_results: Mapping[str, CalibrationResult],
    fx_results: Mapping[str, GaussianFxCalibrationFit],
    *, path_count: int | None = None, run_id: str | None = None,
) -> OreExposureGeneratedPaths:
    """Join selected CCS calibration fits to the ordinary ORE path generator.

    The source process clock remains on the ORE event grid. Calibrated model
    clocks stay attached to their fitted curves; event-date discount lookups
    preserve each selected simulation curve without relabelling calibration
    time as process time. Product pricing and XVA aggregation are separate work.
    """
    source, scenario_market = _resolve_exposure_ccs_model_market(
        assembly, ir_inputs, ir_results, fx_results)
    return generate_ore_exposure_paths(
        source, scenario_market, path_count=path_count, run_id=run_id)


def generate_exposure_ccs_calibrated_run(
    assembly: ExposureMarketAssembly,
    ir_inputs: CcsIrCalibrationInputs,
    ir_results: Mapping[str, CalibrationResult],
    fx_results: Mapping[str, GaussianFxCalibrationFit],
    *, path_count: int | None = None, run_id: str | None = None,
) -> ExposureCCSLgmRun:
    """Generate unchanged ORE paths and bind their source-selected CCS market."""
    source, selected_market = _resolve_exposure_ccs_model_market(
        assembly, ir_inputs, ir_results, fx_results)
    generated = generate_ore_exposure_paths(
        source, selected_market, path_count=path_count, run_id=run_id)
    pricing_market = build_ore_lgm_scenario_market(source, selected_market, generated)
    return ExposureCCSLgmRun(generated, pricing_market)


def iter_exposure_ccs_calibrated_runs(assembly, ir_inputs, ir_results, fx_results, *, path_batch_size):
    """Reuse the resolved source across ordered pricing slabs."""
    source, selected = _resolve_exposure_ccs_model_market(assembly, ir_inputs, ir_results, fx_results)
    generated_slabs = iter_ore_exposure_path_slabs(source, selected, path_batch_size=path_batch_size)
    for generated, pricing in iter_ore_lgm_scenario_markets(source, selected, generated_slabs):
        yield ExposureCCSLgmRun(generated, pricing)
        del generated, pricing


__all__ = [
    "ExposureCCSLgmRun", "generate_exposure_ccs_calibrated_paths",
    "generate_exposure_ccs_calibrated_run",
]
