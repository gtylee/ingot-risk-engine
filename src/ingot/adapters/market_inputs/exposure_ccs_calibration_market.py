"""Resolve the original CCS calibration market from selected ORE roles."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.model_inputs.calibration_request_types import (
    CalibrationRequestSet,
)
from ingot.adapters.model_inputs.calibration_requests import resolve_calibration_requests
from ingot.adapters.model_inputs.cross_asset import parse_ore_simulation_model
from ingot.adapters.model_inputs.rates_fx_marginal import resolve_rates_fx_marginal
from ingot.adapters.market_inputs.exposure_ccs_curve_closure import _build_curve_closure
from ingot.adapters.market_inputs.exposure_yield_plan import configured_yields, validated_yield_roots
from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.adapters.market_inputs.exposure_ccs_calibration_binding import (
    BoundCcsCalibrationRequest, bind_ccs_calibration_requests,
)
from ingot.adapters.market_inputs.exposure_ccs_swaption_config import CcsSwaptionSurface
from ingot.adapters.market_inputs.exposure_ccs_surface_market import (
    CcsFxSpot, CcsFxVolSurface, build_ccs_volatility_market,
)
from ingot.adapters.market_inputs.exposure_fx_curve_helpers import (
    selected_fx_forward_known_currencies, selected_native_discount_references,
)
from ingot.market_types import ResolvedMarketRole
from ingot.adapters.market_inputs.exposure_ccs_target_volatility import target_volatility
from ingot.adapters.market_inputs.exposure_ccs_yield_types import CcsYieldCurrencyField
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import build_ccs_source_yield_curve


@dataclass(frozen=True, slots=True)
class ExposureCcsCalibrationMarket:
    """Source-bound surfaces, spot quotes, curve closure and calibration inputs."""

    requests: CalibrationRequestSet
    swaption_surfaces: Mapping[str, CcsSwaptionSurface]
    fx_vol_surfaces: Mapping[str, CcsFxVolSurface]
    fx_spots: Mapping[str, CcsFxSpot]
    curve_objects: Mapping[str, ql.YieldTermStructure]
    selected_curve_references: tuple[str, ...]
    curve_blockers: Mapping[str, str]
    curve_quote_key_sha256: Mapping[str, str]
    curve_max_abs_quote_residual: Mapping[str, float]
    target_surface_volatilities: Mapping[str, tuple[float, ...]]
    quote_key_sha256: Mapping[str, str]
    source_sha256: Mapping[str, str]
    rates_fx_marginal: bool = False
    role_curve_objects: Mapping[tuple[str, str], ql.YieldTermStructure] = field(default_factory=dict)
    helper_currency_fields: tuple[CcsYieldCurrencyField, ...] = ()

    def __post_init__(self) -> None:
        swaps, fxvols, spots, curves, blockers, curve_quote_hashes, curve_residuals = (
            dict(self.swaption_surfaces), dict(self.fx_vol_surfaces), dict(self.fx_spots),
            dict(self.curve_objects), dict(self.curve_blockers),
            dict(self.curve_quote_key_sha256), dict(self.curve_max_abs_quote_residual))
        selected = tuple(self.selected_curve_references)
        role_curves = dict(self.role_curve_objects)
        helper_fields = tuple(self.helper_currency_fields)
        hashes = dict(self.source_sha256)
        if (not self.requests.requests or len(selected) != len(set(selected))
                or set(curves) & set(blockers)
                or set(curves) | set(blockers) != set(selected)
                or any(not isinstance(key, tuple) or len(key) != 2
                       or key[0] not in {"DiscountingCurves", "IndexForwardingCurves"}
                       or key[1] not in selected for key in role_curves)
                or any(not isinstance(item, CcsYieldCurrencyField)
                       or item.output_reference not in selected
                       or item.output_reference not in curves
                       or item.dependency_reference not in selected
                       or item.source_sha256 != hashes.get(item.source_file)
                       for item in helper_fields)
                or len({(item.output_reference, item.source_file, item.source_path)
                        for item in helper_fields}) != len(helper_fields)):
            raise ValueError("CCS curve selection must be completely built or explicitly blocked")
        targets = {key: tuple(values) for key, values in self.target_surface_volatilities.items()}
        if set(targets) != {request.factor for request in self.requests.requests}:
            raise ValueError("CCS surface-derived calibration coordinates are incomplete")
        for request in self.requests.requests:
            selected_surface = (swaps if request.family == "IR" else fxvols).get(
                request.surface.object_reference)
            values = targets[request.factor]
            if (selected_surface is None or len(values) != len(request.targets)
                    or any(not isfinite(value) or value <= 0 for value in values)):
                raise ValueError(f"CCS selected surface is incomplete for {request.factor}")
        quote_hashes = dict(self.quote_key_sha256)
        if (not hashes or any(len(value) != 64 for value in hashes.values())
                or any(len(value) != 64 for value in quote_hashes.values())
                or set(curve_quote_hashes) != set(curve_residuals)
                or not set(curve_quote_hashes) <= set(curves)
                or any(len(value) != 64 for value in curve_quote_hashes.values())
                or any(not isfinite(value) or value < 0 or value > 1e-8
                       for value in curve_residuals.values())):
            raise ValueError("CCS market provenance hashes are invalid")
        object.__setattr__(self, "selected_curve_references", selected)
        for name, values in (("swaption_surfaces", swaps), ("fx_vol_surfaces", fxvols),
                             ("fx_spots", spots), ("curve_objects", curves),
                             ("curve_blockers", blockers),
                             ("curve_quote_key_sha256", curve_quote_hashes),
                             ("curve_max_abs_quote_residual", curve_residuals),
                             ("target_surface_volatilities", targets),
                             ("quote_key_sha256", quote_hashes), ("source_sha256", hashes),
                             ("role_curve_objects", role_curves)):
            object.__setattr__(self, name, MappingProxyType(values))
        object.__setattr__(self, "helper_currency_fields", helper_fields)

    def curve_for(self, role: str, reference: str):
        """Return an explicitly role-bound scenario curve or base source curve."""
        if role not in {"DiscountingCurves", "IndexForwardingCurves"}:
            raise ExposureCcsMarketError(f"unsupported CCS curve role {role!r}")
        return self.role_curve_objects.get((role, reference), self.curve_objects.get(reference))

    @property
    def factor_surface_references(self) -> Mapping[str, str]:
        return MappingProxyType({request.factor: request.surface.object_reference
                                 for request in self.requests.requests})

    @property
    def bound_calibration_requests(self) -> tuple[BoundCcsCalibrationRequest, ...]:
        """Resolve typed 55+24 requests to selected curves, surfaces and spot inputs.

        This is a read-only market binding. It does not construct a model or
        perform calibration.
        """
        return bind_ccs_calibration_requests(
            requests=self.requests, curves=self.curve_objects,
            swaption_surfaces=self.swaption_surfaces, fx_vol_surfaces=self.fx_vol_surfaces,
            fx_spots=self.fx_spots, target_values=self.target_surface_volatilities,
        )

    def assert_sources_unchanged(self, paths: Mapping[str, Path]) -> None:
        for name, path in paths.items():
            try:
                actual = sha256(Path(path).read_bytes()).hexdigest()
            except OSError as exc:
                raise ExposureCcsMarketError(f"CCS market source unavailable: {name}") from exc
            if actual != self.source_sha256.get(name):
                raise ExposureCcsMarketError(f"CCS market source changed: {name}")


def _source_hashes(paths: Mapping[str, Path]) -> dict[str, str]:
    result = {}
    for name, path in paths.items():
        try:
            result[name] = sha256(Path(path).read_bytes()).hexdigest()
        except OSError as exc:
            raise ExposureCcsMarketError(f"CCS market source unavailable: {name}") from exc
    return result


def build_exposure_ccs_calibration_market(
    *, simulation_file: Path, curve_config_file: Path, conventions_file: Path,
    market_config_file: Path, market_data_file: Path, asof: date,
    fixing_data_file: Path | None = None,
    market_roles: Mapping[str, ResolvedMarketRole],
    existing_curves: Mapping[str, ql.YieldTermStructure] | None = None,
    existing_curve_evidence: Mapping[str, tuple[str, float]] | None = None,
    fixing_selection=None,
    rates_fx_marginal: bool = False,
) -> ExposureCcsCalibrationMarket:
    """Build selected CCS surfaces/spot quotes and expose every curve outcome."""
    if isinstance(asof, datetime) or not isinstance(asof, date):
        raise ExposureCcsMarketError("CCS market as-of must be a calendar date")
    source_paths = {
        "simulationFile": Path(simulation_file), "curveConfigFile": Path(curve_config_file),
        "conventionsFile": Path(conventions_file), "marketConfigFile": Path(market_config_file),
        "marketDataFile": Path(market_data_file),
    }
    if fixing_data_file is not None:
        source_paths["fixingDataFile"] = Path(fixing_data_file)
    source_hashes = _source_hashes(source_paths)
    try:
        raw_simulation = source_paths["simulationFile"].read_bytes()
        model = (resolve_rates_fx_marginal(raw_simulation).model if rates_fx_marginal
                 else parse_ore_simulation_model(raw_simulation))
        requests = resolve_calibration_requests(model, asof=asof, market_roles=market_roles)
        config_root = ET.fromstring(source_paths["curveConfigFile"].read_bytes())
        convention_root = ET.fromstring(source_paths["conventionsFile"].read_bytes())
    except (OSError, ET.ParseError, ValueError) as exc:
        raise ExposureCcsMarketError(f"invalid CCS simulation or curve configuration: {exc}") from exc
    references = validated_yield_roots(configured_yields(config_root), market_roles)
    known_currencies = selected_fx_forward_known_currencies(config_root, references)
    native_discount_refs = selected_native_discount_references(
        market_roles, source_paths["marketConfigFile"], set(known_currencies),
        config_root=config_root)
    if known_currencies:
        references = tuple(sorted(set(references) | set(native_discount_refs.values())))
    swaps, fxvols, spots = build_ccs_volatility_market(
        config_root, source_paths["marketDataFile"], asof, source_hashes,
        market_roles, requests,
    )
    curves, blockers, curve_quote_hashes, curve_residuals = _build_curve_closure(
        references, source_paths, asof, existing_curves or {}, spots,
        native_discount_references=native_discount_refs, config_root=config_root)
    for ref, (digest, residual) in (existing_curve_evidence or {}).items():
        if ref not in (existing_curves or {}):
            raise ExposureCcsMarketError("curve evidence has no existing source object")
        if ref in curves:
            curve_quote_hashes[ref] = digest
            curve_residuals[ref] = residual
    helper_currency_fields: list[CcsYieldCurrencyField] = []
    for reference in references:
        selected_curve = curves.get(reference)
        if selected_curve is None:
            continue
        curve_id = reference.rsplit("/", 1)[-1]
        configured = [node for node in config_root.findall("./YieldCurves/YieldCurve")
                      if (node.findtext("./CurveId") or "").strip() == curve_id]
        if len(configured) != 1 or not any(
                (segment.findtext("./Type") or "").strip()
                in {"BMA Basis Swap", "Tenor Basis Two Swaps"}
                for segment in configured[0].findall("./Segments/*")):
            continue
        try:
            recipe = build_ccs_source_yield_curve(
                reference=reference, asof=asof,
                curve_config_file=source_paths["curveConfigFile"],
                conventions_file=source_paths["conventionsFile"],
                market_file=source_paths["marketDataFile"],
                fixings_file=source_paths.get("fixingDataFile"),
                fixing_selection=fixing_selection, available_curves=curves,
                selected_spots=spots, native_discount_references=native_discount_refs,
            )
        except (ValueError, KeyError, TypeError, ArithmeticError, RuntimeError):
            continue
        fields = tuple(recipe.helper_currency_fields)
        if not fields:
            continue
        pillar_ids = {pillar.quote_key for pillar in recipe.pillars}
        if any(item.output_reference != reference
               or item.source_sha256 != source_hashes.get(item.source_file)
               or not set(item.quote_ids) <= pillar_ids for item in fields):
            continue
        # Exact equality is a provenance gate only; this never changes the
        # selected curve or relaxes a financial comparison tolerance.
        dates = set(selected_curve.dates()) | set(recipe.curve.dates())
        if all(float(selected_curve.discount(day)) == float(recipe.curve.discount(day))
               for day in dates):
            helper_currency_fields.extend(fields)
    target_values = {request.factor: target_volatility(request, swaps, fxvols, asof, convention_root)
                     for request in requests.requests}
    quote_hashes = {}
    for reference, surface in (*swaps.items(), *fxvols.items()):
        quote_hashes[reference] = sha256("\n".join(surface.quote_keys).encode()).hexdigest()
    for reference, spot in spots.items():
        quote_hashes[reference] = sha256(spot.quote_id.encode()).hexdigest()
    return ExposureCcsCalibrationMarket(
        requests, swaps, fxvols, spots, curves, references, blockers,
        curve_quote_hashes, curve_residuals, target_values, quote_hashes, source_hashes,
        rates_fx_marginal, helper_currency_fields=tuple(helper_currency_fields),
    )


__all__ = [
    "BoundCcsCalibrationRequest", "CcsFxSpot", "CcsFxVolSurface", "CcsSwaptionSurface",
    "ExposureCcsCalibrationMarket", "ExposureCcsMarketError",
    "build_exposure_ccs_calibration_market",
]
