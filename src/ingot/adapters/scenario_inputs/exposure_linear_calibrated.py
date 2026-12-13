"""Calibrate original rates/FX Exposure inputs on their full-dimensional stream."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from ingot.adapters.market_inputs.exposure_ccs_calibration_market import (
    build_exposure_ccs_calibration_market,
)
from ingot.adapters.market_inputs.exposure_ccs_ir_calibration import (
    build_exposure_ccs_ir_calibration_inputs, fit_exposure_ccs_ir_basket,
)
from ingot.adapters.market_inputs.exposure_ccs_fx_calibration import (
    build_exposure_ccs_fx_calibration_inputs, fit_exposure_ccs_fx_basket,
)
from ingot.adapters.model_inputs.rates_fx_marginal import (
    RatesFxMarginal, resolve_rates_fx_marginal,
)
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.ore_exercise_conventions import validate_standard_index_conventions
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.scenario_inputs.exposure_ccs_calibrated_paths import (
    ExposureCCSLgmRun, generate_exposure_ccs_calibrated_run,
)
from ingot.adapters.scenario_inputs.exposure_linear_fx_scope import (
    ordinary_fx_forward_option_scope,
)
from ingot.errors import UnsupportedInputError


@dataclass(frozen=True, slots=True)
class ExposureLinearCalibratedRun:
    """Source-bound LGM path set, with the rates/FX model projection receipt."""

    assembly: ExposureMarketAssembly
    projection: RatesFxMarginal
    calibrated_run: ExposureCCSLgmRun

    def __post_init__(self) -> None:
        generated = self.calibrated_run.generated_paths
        if (generated.full_factor_order != self.projection.full_factor_order
                or dict(generated.source_sha256).get("simulation_xml")
                != self.assembly.simulation_source.source_sha256
                or dict(generated.source_sha256).get("rates_fx_marginal_projection_xml")
                != self.projection.projected_xml_sha256):
            raise ValueError("calibrated paths differ from selected marginal source")


def build_exposure_linear_calibrated_run(
    ore_xml: str | Path, *, path_count: int | None = None,
    assembly_override: ExposureMarketAssembly | None = None,
    ordinary_ore_exercise_policy: bool = False,
) -> ExposureLinearCalibratedRun:
    """Resolve source IR/FX baskets, fit and generate the unmodified grid.

    Does not simulate trailing EQ or COM factors, but retains their Sobol
    coordinates. This marginal is explicit and only available when all
    portfolio products are rates/FX. Native equality is independently tested,
    never inferred from calibration alone.
    """
    entrypoint = Path(ore_xml).resolve()
    if assembly_override is not None and assembly_override.entrypoint.resolve() != entrypoint:
        raise UnsupportedInputError("calibrated market override belongs to another raw entrypoint")
    assembly = assembly_override or assemble_exposure_market(
        entrypoint, include_simulation_index_curves=True,
        include_ccs_calibration_market=False)
    supported = frozenset({"FxForward", "FxOption", "ForwardRateAgreement", "Swap", "CapFloor",
                           "Swaption", "CallableSwap"})
    if not assembly.product_types or not set(assembly.product_types) <= supported:
        raise UnsupportedInputError("rates/FX marginal requires a supported rates/FX portfolio")
    if {"Swaption", "CallableSwap"} & set(assembly.product_types):
        validate_standard_index_conventions(assembly, lane="exercise lane")
    elif "ForwardRateAgreement" in assembly.product_types:
        validate_standard_index_conventions(assembly, lane="FRA/overnight lane")
    elif len(set(assembly.product_types))>1 and {"CapFloor","Swap"} & set(assembly.product_types):
        validate_standard_index_conventions(assembly, lane="mixed cap/floor and term IRS lane")
    # A loaded today fixing can change raw calibration helper prices,
    # rather than simply the downstream trade's payoff. This source boundary
    # is common to all products sharing the calibrated rates/FX marginal.
    load_exposure_fixings(assembly)
    files = assembly.source_files
    projection = resolve_rates_fx_marginal(files["simulationFile"].read_bytes())
    calibration = build_exposure_ccs_calibration_market(
        simulation_file=files["simulationFile"], curve_config_file=files["curveConfigFile"],
        conventions_file=files["conventionsFile"], market_config_file=files["marketConfigFile"],
        market_data_file=files["marketDataFile"], asof=assembly.asof,
        fixing_data_file=files["fixingDataFile"],
        market_roles={name: role.selector for name, role in assembly.roles.items()},
        existing_curves=assembly.available_curves,
        existing_curve_evidence=assembly.curve_quote_evidence, rates_fx_marginal=True,
    )
    if assembly.ccs_calibration_market is not None:
        role_curves = dict(calibration.role_curve_objects)
        role_curves.update(assembly.ccs_calibration_market.role_curve_objects)
        targets = dict(calibration.target_surface_volatilities)
        targets.update(assembly.ccs_calibration_market.target_surface_volatilities)
        swaption_surfaces = dict(calibration.swaption_surfaces)
        swaption_surfaces.update(assembly.ccs_calibration_market.swaption_surfaces)
        fx_vol_surfaces = dict(calibration.fx_vol_surfaces)
        fx_vol_surfaces.update(assembly.ccs_calibration_market.fx_vol_surfaces)
        fx_spots = dict(calibration.fx_spots)
        fx_spots.update(assembly.ccs_calibration_market.fx_spots)
        calibration = replace(calibration, role_curve_objects=role_curves,
                              target_surface_volatilities=targets,
                              swaption_surfaces=swaption_surfaces,
                              fx_vol_surfaces=fx_vol_surfaces, fx_spots=fx_spots)
    assembly = replace(assembly, ccs_calibration_market=calibration)
    # The exercise boundary prices source IR calibration helpers, not the
    # portfolio's payoff. Keep the existing selector for ordinary swaps and
    # forwards, and use the same policy on the verified ordinary FX option
    # and forward route. Other source consumers retain their established fit.
    use_ore_exercise_policy = ordinary_ore_exercise_policy and (
        set(assembly.product_types) <= {"Swap", "FxForward"}
        or ordinary_fx_forward_option_scope(assembly, projection.model.process)
    )
    ore_bootstrap_tolerance = (
        projection.model.cross_asset.bootstrap_tolerance if use_ore_exercise_policy else None
    )
    ir_inputs = build_exposure_ccs_ir_calibration_inputs(
        market=calibration, role=assembly.roles["lgmcalibration"].selector,
        source_files=files, ore_bootstrap_tolerance=ore_bootstrap_tolerance,
    )
    ir_results = {factor: fit_exposure_ccs_ir_basket(basket)
                  for factor, basket in ir_inputs.baskets.items()}
    if any(not result.success for result in ir_results.values()):
        raise UnsupportedInputError("one or more source-selected marginal IR targets failed")
    fx_inputs = build_exposure_ccs_fx_calibration_inputs(
        market=calibration, source_files=files, ir_inputs=ir_inputs, ir_results=ir_results,
        available_curves=assembly.available_curves,
    )
    fx_results = {factor: fit_exposure_ccs_fx_basket(basket, max_sigma=0.5)
                  for factor, basket in fx_inputs.baskets.items()}
    calibrated = generate_exposure_ccs_calibrated_run(
        assembly, ir_inputs, ir_results, fx_results, path_count=path_count)
    return ExposureLinearCalibratedRun(assembly, projection, calibrated)
