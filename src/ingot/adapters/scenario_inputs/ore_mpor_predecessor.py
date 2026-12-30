"""Source-bounded calibration and path generation for the ORE MPOR predecessor."""
from __future__ import annotations

from ingot.adapters.ore_exercise_conventions import validate_standard_index_source_files

from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_calibration_market import (
    ExposureCcsCalibrationMarket, build_exposure_ccs_calibration_market,
)
from ingot.adapters.market_inputs.exposure_ccs_fx_calibration import (
    build_exposure_ccs_fx_calibration_inputs, fit_exposure_ccs_fx_basket,
)
from ingot.adapters.market_inputs.exposure_ccs_ir_calibration import (
    build_exposure_ccs_ir_calibration_inputs, fit_exposure_ccs_ir_basket,
)
from ingot.adapters.market_inputs.exposure_usd import (
    ExposureUsdSources, build_exposure_usd_closure,
)
from ingot.adapters.market_inputs.exposure_usd6m import build_exposure_usd6m_closure
from ingot.adapters.market_inputs.exposure_usd_in_eur import (
    ExposureUsdInEurSources, build_exposure_usd_in_eur_closure,
)
from ingot.adapters.ore_collateral_request import resolve_ore_symmetric_mpor_request
from ingot.adapters.scenario_inputs.ore_exposure_model import (
    OreExposureModelSource, load_ore_exposure_model,
)
from ingot.adapters.scenario_inputs.ore_exposure_paths import (
    OreExposureGeneratedPaths, OreExposureScenarioMarket, generate_ore_exposure_paths,
)
from ingot.adapters.scenario_inputs.ore_exposure_lgm_market import build_ore_lgm_scenario_market
from ingot.adapters.scenario_inputs.ore_exposure_sim_market_grid import (
    resolve_ore_exposure_sim_market_grid,
)
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.ore_exposure_source import (
    resolve_exposure_source_files,
)
from ingot.calibration.lgm.types import CalibrationResult
from ingot.calibration.minimal_setup.fx_fit import GaussianFxCalibrationFit
from ingot.collateral.ore_request_types import OreSymmetricMporRequest
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_csa_source import bind_ore_csa_source
from ingot.scenario_pricing.lgm_market import LgmCurveBinding, LgmScenarioMarket
from ingot.simulation import LGMParams
from ingot.simulation.cross_asset_lgm import FxLgmFactor


class _ConfiguredYieldCurve:
    """Date-preserving view honoring Simulation/Market extrapolation policy."""

    def __init__(self, reference: str, curve: ql.YieldTermStructure, allow: bool):
        self.reference = reference
        self._curve = curve
        self._allow = bool(allow)

    def referenceDate(self):
        return self._curve.referenceDate()

    def maxDate(self):
        return self._curve.maxDate()

    def dayCounter(self):
        return self._curve.dayCounter()

    def allowsExtrapolation(self) -> bool:
        return self._allow

    def discount(self, value, extrapolate: bool = False):
        if isinstance(value, ql.Date) and value > self._curve.maxDate() and not self._allow:
            raise ValueError(
                f"selected simulation curve {self.reference} forbids extrapolation to {value}")
        return self._curve.discount(value, self._allow and bool(extrapolate))


@dataclass(frozen=True, slots=True)
class OreMporPredecessorRun:
    """Reproducible raw-input calibration and generated LGM path identity."""

    request: OreSymmetricMporRequest
    source: OreExposureModelSource
    generated: OreExposureGeneratedPaths
    pricing_market: LgmScenarioMarket
    source_files: Mapping[str, Path]
    source_sha256: tuple[tuple[str, str], ...]
    source_factor_order: tuple[str, ...]
    unsupported_factor_families: tuple[str, ...]
    ir_target_count: int
    fx_target_count: int
    ir_max_abs_price_residual: float
    fx_max_abs_price_residual: float
    extrapolation_enabled: bool

    def __post_init__(self) -> None:
        files = {name: Path(path).resolve() for name, path in self.source_files.items()}
        hashes = tuple(self.source_sha256)
        if (not files or len(hashes) != len(dict(hashes))
                or any(len(value) != 64 for _, value in hashes)
                or self.pricing_market.paths is not self.generated.scenarios
                or tuple(self.source_factor_order) != self.generated.factor_order
                or self.unsupported_factor_families):
            raise ValueError("MPOR predecessor run has incomplete source or path identity")
        if (self.ir_target_count != 55 or self.fx_target_count != 24
                or self.ir_max_abs_price_residual > 1e-8
                or self.fx_max_abs_price_residual > 1e-8):
            raise ValueError("MPOR predecessor calibration did not clear its raw target gates")
        object.__setattr__(self, "source_files", MappingProxyType(files))
        object.__setattr__(self, "source_sha256", hashes)
        object.__setattr__(self, "source_factor_order", tuple(self.source_factor_order))

    def assert_sources_unchanged(self) -> None:
        request_hashes = dict(self.request.source_lineage.source_sha256)
        for name, path in self.source_files.items():
            try:
                actual = sha256(path.read_bytes()).hexdigest()
            except OSError as exc:
                raise UnsupportedInputError(f"MPOR raw source is unavailable: {name}") from exc
            expected = dict(self.source_sha256).get(name)
            if name == "consumerOreXml":
                expected = request_hashes.get("consumer_ore_xml")
            elif name == "consumerNettingFile":
                expected = request_hashes.get("consumer_netting_xml")
            if actual != expected:
                raise UnsupportedInputError(f"MPOR raw source changed after calibration: {name}")


def _extrapolation_policy(simulation_file: Path) -> bool:
    root = ET.fromstring(simulation_file.read_bytes())
    nodes = root.findall("./Market/YieldCurves/Configuration/Extrapolation")
    if len(nodes) != 1:
        raise UnsupportedInputError(
            "MPOR source requires explicit Simulation/Market yield-curve extrapolation policy")
    value = (nodes[0].text or "").strip().upper()
    if value not in {"Y", "N"}:
        raise UnsupportedInputError("simulation curve extrapolation must be explicitly Y or N")
    return value == "Y"


def _raw_source_files(producer: Path, consumer: Path, files: Mapping[str, Path], request):
    result = {name: Path(path).resolve() for name, path in files.items()}
    result["producerOreXml"] = producer.resolve()
    lineage = request.source_lineage
    result["consumerOreXml"] = consumer.resolve()
    consumer_root = ET.fromstring(consumer.read_bytes())
    csa_refs = consumer_root.findall(
        "./Analytics/Analytic[@type='xva']/Parameter[@name='csaFile']")
    if len(csa_refs) != 1 or not (csa_refs[0].text or "").strip():
        raise UnsupportedInputError("MPOR consumer must select exactly one CSA source file")
    csa = bind_ore_csa_source(consumer, consumer_root, (csa_refs[0].text or "").strip(),
                              label="MPOR consumer CSA source")
    if csa.sha256 != dict(lineage.source_sha256)["consumer_netting_xml"]:
        raise UnsupportedInputError("MPOR consumer CSA source changed after request binding")
    result["consumerNettingFile"] = csa.path
    if not lineage.market_source_lineage_sha256:
        raise UnsupportedInputError("MPOR producer market source hashes are incomplete")
    return result


def _source_hashes(files: Mapping[str, Path]) -> tuple[tuple[str, str], ...]:
    # Consumer policy and CSA are checked by that consumer. They do not
    # define or invalidate the producer's cube and scenario artifacts.
    return tuple(sorted((name, sha256(path.read_bytes()).hexdigest())
                        for name, path in files.items()
                        if name not in {"consumerOreXml", "consumerNettingFile"}))


def _complete_curve_closure(
    market: ExposureCcsCalibrationMarket, source_files: Mapping[str, Path], asof: date,
) -> ExposureCcsCalibrationMarket:
    missing = set(market.curve_blockers)
    curves = {}
    cross = None
    if "Yield/USD/USD-IN-EUR" in missing:
        closure = build_exposure_usd_in_eur_closure(ExposureUsdInEurSources(
            source_files["curveConfigFile"], source_files["conventionsFile"],
            source_files["marketDataFile"], asof))
        cross = closure
        curves["Yield/USD/USD-IN-EUR"] = closure.usd_in_eur
    if "Yield/USD/USD6M" in missing:
        sources = ExposureUsdSources(
            source_files["curveConfigFile"], source_files["conventionsFile"],
            source_files["marketDataFile"], asof)
        usd = build_exposure_usd_closure(sources)
        if cross is None:
            cross = build_exposure_usd_in_eur_closure(ExposureUsdInEurSources(
                source_files["curveConfigFile"], source_files["conventionsFile"],
                source_files["marketDataFile"], asof))
        closure = build_exposure_usd6m_closure(sources, base=usd, usd3m=cross.usd3m)
        curves["Yield/USD/USD6M"] = closure.usd6m
    if missing != set(curves):
        details = "; ".join(f"{key}: {value}" for key, value in market.curve_blockers.items())
        raise UnsupportedInputError("MPOR source curve closure is incomplete: " + details)
    return build_exposure_ccs_calibration_market(
        simulation_file=source_files["simulationFile"],
        curve_config_file=source_files["curveConfigFile"],
        conventions_file=source_files["conventionsFile"],
        market_config_file=source_files["marketConfigFile"],
        market_data_file=source_files["marketDataFile"],
        fixing_data_file=source_files.get("fixingDataFile"),
        asof=asof,
        market_roles=resolve_market_roles(
            ET.fromstring(source_files["producerOreXml"].read_bytes()),
            source_files["marketConfigFile"],
        ),
        existing_curves=curves,
    )


def _selected_scenario_market(
    source: OreExposureModelSource, market: ExposureCcsCalibrationMarket,
    full_hashes: tuple[tuple[str, str], ...], extrapolation_enabled: bool,
    simulation_file: Path,
) -> OreExposureScenarioMarket:
    role_configs = {name: role.selected_configuration for name, role in source.market_roles.items()}
    discount_refs = {
        reference for _, reference in (
            *source.model_discount_references, *source.scenario_discount_references,
        )
    }
    forward_refs = {reference for _, reference in source.forward_references}
    fx_refs = {binding.source_reference for binding in source.fx_spot_bindings}
    all_curve_refs = discount_refs | forward_refs
    missing = all_curve_refs - set(market.curve_objects)
    missing_spots = fx_refs - {item.reference for item in market.fx_spots.values()}
    if missing or missing_spots:
        raise UnsupportedInputError(
            f"MPOR selected market objects are unavailable: curves={sorted(missing)}, "
            f"FX spots={sorted(missing_spots)}")
    quote_lineage = repr((full_hashes, tuple(sorted(market.curve_quote_key_sha256.items())),
                          tuple(sorted(market.quote_key_sha256.items())))).encode("utf-8")
    provenance = {
        reference: sha256(reference.encode("utf-8") + b"\0" + quote_lineage).hexdigest()
        for reference in all_curve_refs | fx_refs
    }
    curves = {
        reference: _ConfiguredYieldCurve(reference, market.curve_objects[reference],
                                         extrapolation_enabled)
        for reference in all_curve_refs
    }
    spots = {reference: item.value for reference, item in market.fx_spots.items()
             if reference in fx_refs}
    return OreExposureScenarioMarket(
        source.asof,
        {reference: curves[reference] for reference in discount_refs},
        {reference: curves[reference] for reference in forward_refs},
        spots, role_configs, provenance,
        dict(full_hashes),
        resolve_ore_exposure_sim_market_grid(
            simulation_file.read_bytes(),
            expected_sha256=dict(source.source_sha256)["simulation_xml"],
        ),
    )


def build_ore_mpor_predecessor_run(
    consumer_ore_xml: str | Path, producer_ore_xml: str | Path, *,
    max_fx_sigma: float, path_count: int | None = None, run_id: str | None = None,
) -> OreMporPredecessorRun:
    """Calibrate the raw configured 55 IR/24 FX basket and generate exact LGM paths.

    The FX solver bound is an explicit numerical search bound; ORE's source
    model does not declare one. This adapter does not read any generated cube.
    """
    if isinstance(max_fx_sigma, bool) or not isfinite(float(max_fx_sigma)) or max_fx_sigma <= 0:
        raise ValueError("MPOR FX calibration requires an explicit positive finite sigma search bound")
    consumer, producer = Path(consumer_ore_xml).resolve(), Path(producer_ore_xml).resolve()
    if (consumer.is_symlink() or producer.is_symlink() or not consumer.is_file()
            or not producer.is_file()):
        raise UnsupportedInputError("MPOR consumer and predecessor ORE files must be regular files")
    request = resolve_ore_symmetric_mpor_request(consumer, producer)
    if path_count is not None and (
            isinstance(path_count, bool) or not isinstance(path_count, int)
            or path_count <= 0 or path_count > request.source_lineage.simulation_samples):
        raise ValueError("MPOR path_count must be a positive prefix of the configured source samples")
    consumer_root = ET.fromstring(consumer.read_bytes())
    exercise = consumer_root.findall(
        "./Analytics/Analytic[@type='xva']/Parameter[@name='exerciseNextBreak']")
    if (len(exercise) != 1 or (exercise[0].text or "").strip().upper() != "N"):
        raise UnsupportedInputError(
            "MPOR predecessor slice requires source exerciseNextBreak=N")
    root = ET.fromstring(producer.read_bytes())
    report_request = read_ore_report_request(root)
    asof, source_files, simulation_source = resolve_exposure_source_files(
        producer, root, report_request)
    if simulation_source.unsupported_factor_families:
        raise UnsupportedInputError(
            "MPOR rates/FX path projection cannot silently omit configured factors: "
            + ", ".join(simulation_source.unsupported_factor_families))
    roles = resolve_market_roles(root, source_files["marketConfigFile"])
    raw_sources = _raw_source_files(producer, consumer, source_files, request)
    full_hashes = _source_hashes(raw_sources)
    hashes = dict(full_hashes)
    validate_standard_index_source_files(
        raw_sources["producerOreXml"], raw_sources["conventionsFile"],
        entrypoint_sha256=hashes["producerOreXml"],
        conventions_sha256=hashes["conventionsFile"],
        lane="MPOR predecessor lane",
    )
    # Consumer policy is validated against the request's bound consumer XML,
    # but is intentionally excluded from producer cube identity.
    consumer_hash = dict(request.source_lineage.source_sha256)["consumer_ore_xml"]
    validate_standard_index_source_files(
        raw_sources["consumerOreXml"], raw_sources["conventionsFile"],
        entrypoint_sha256=consumer_hash,
        conventions_sha256=hashes["conventionsFile"],
        lane="MPOR consumer lane",
    )
    initial = build_exposure_ccs_calibration_market(
        simulation_file=source_files["simulationFile"],
        curve_config_file=source_files["curveConfigFile"],
        conventions_file=source_files["conventionsFile"],
        market_config_file=source_files["marketConfigFile"],
        market_data_file=source_files["marketDataFile"],
        fixing_data_file=source_files.get("fixingDataFile"),
        asof=asof, market_roles=roles,
    )
    calibration_market = _complete_curve_closure(initial, raw_sources, asof)
    if (sum(len(item.targets) for item in calibration_market.requests.requests) != 79
            or calibration_market.curve_blockers):
        raise UnsupportedInputError("MPOR raw calibration market does not close all 79 targets")
    ir_inputs = build_exposure_ccs_ir_calibration_inputs(
        market=calibration_market, role=roles["lgmcalibration"],
        source_files=source_files,
    )
    ir_results: dict[str, CalibrationResult] = {
        key: fit_exposure_ccs_ir_basket(basket)
        for key, basket in ir_inputs.baskets.items()
    }
    ir_max = max(abs(value) for fit in ir_results.values() for value in fit.price_residuals)
    if (sum(len(basket.instruments) for basket in ir_inputs.baskets.values()) != 55
            or any(not fit.success for fit in ir_results.values()) or ir_max > 1e-8):
        raise UnsupportedInputError("MPOR raw 55-target IR calibration failed its price gate")
    fx_inputs = build_exposure_ccs_fx_calibration_inputs(
        market=calibration_market, source_files=source_files,
        ir_inputs=ir_inputs, ir_results=ir_results,
        available_curves=calibration_market.curve_objects,
    )
    fx_results: dict[str, GaussianFxCalibrationFit] = {
        key: fit_exposure_ccs_fx_basket(basket, max_sigma=max_fx_sigma)
        for key, basket in fx_inputs.baskets.items()
    }
    fx_max = max(abs(value) for fit in fx_results.values() for value in fit.price_residuals)
    if (sum(len(basket.inputs.targets) for basket in fx_inputs.baskets.values()) != 24
            or fx_max > 1e-8):
        raise UnsupportedInputError("MPOR raw 24-target FX calibration failed its price gate")
    rate_params = {
        currency: LGMParams(
            result.alpha_times, result.alpha_values, (), (result.kappa,),
            model_reference_date=result.model_reference_date,
            model_day_counter=result.model_day_counter,
            provenance=f"ore-mpor-raw-fit:{result.calibration_digest}",
        )
        for factor, result in ir_results.items()
        for currency in (factor.split(":", 1)[1],)
    }
    fx_factors = {
        factor: FxLgmFactor(
            basket.foreign_currency, basket.domestic_currency,
            fx_results[factor].sigma_times, fx_results[factor].sigma_values,
        )
        for factor, basket in fx_inputs.baskets.items()
    }
    market_hashes = dict(calibration_market.source_sha256)
    model_digest = sha256(source_files["simulationFile"].read_bytes()).hexdigest()
    if market_hashes.get("simulationFile") != model_digest:
        raise UnsupportedInputError("MPOR market calibration and simulation file hashes differ")
    source = load_ore_exposure_model(
        producer, calibrated_rate_params=rate_params,
        calibrated_fx_factors=fx_factors,
        calibration_source_sha256=market_hashes,
    )
    # Calibrate on the calibration-role curves, then relink the model
    # to the selected simulation market before path generation (ORE CAM builder).
    source = replace(source, model_discount_references=source.scenario_discount_references,
                     model_discount_role="simulation")
    if source.model.cross_asset.factor_order != calibration_market.requests.factor_order:
        raise UnsupportedInputError("MPOR calibration factors differ from configured source factor order")
    extrapolation_enabled = _extrapolation_policy(source_files["simulationFile"])
    selected_market = _selected_scenario_market(
        source, calibration_market, full_hashes, extrapolation_enabled,
        source_files["simulationFile"],
    )
    generated = generate_ore_exposure_paths(
        source, selected_market, path_count=path_count, run_id=run_id,
    )
    pricing_market = build_ore_lgm_scenario_market(source, selected_market, generated)
    source_hashes = tuple(sorted({**dict(full_hashes), **{
        f"calibration:{name}": digest for name, digest in market_hashes.items()
    }}.items()))
    raw_sources["producerOreXml"] = producer
    return OreMporPredecessorRun(
        request, source, generated, pricing_market, raw_sources, source_hashes,
        simulation_source.factor_order, simulation_source.unsupported_factor_families,
        55, 24, ir_max, fx_max, extrapolation_enabled,
    )


__all__ = ["OreMporPredecessorRun", "build_ore_mpor_predecessor_run"]
