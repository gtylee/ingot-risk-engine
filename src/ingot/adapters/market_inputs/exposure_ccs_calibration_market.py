"""Resolve the original CCS calibration market from selected ORE roles."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.model_inputs.calibration_request_types import (
    CalibrationRequestSet,
)
from ingot.adapters.model_inputs.calibration_requests import resolve_calibration_requests
from ingot.adapters.model_inputs.cross_asset import parse_ore_simulation_model
from ingot.adapters.model_inputs.rates_fx_marginal import resolve_rates_fx_marginal
from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import (
    build_ccs_source_yield_curve,
)
from ingot.market_builders.helper_ql_state import source_curve_ql_state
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
from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.errors import UnsupportedInputError
from ingot.market_types import ResolvedMarketRole
from ingot.adapters.market_inputs.exposure_ccs_target_volatility import target_volatility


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

    def __post_init__(self) -> None:
        swaps, fxvols, spots, curves, blockers, curve_quote_hashes, curve_residuals = (
            dict(self.swaption_surfaces), dict(self.fx_vol_surfaces), dict(self.fx_spots),
            dict(self.curve_objects), dict(self.curve_blockers),
            dict(self.curve_quote_key_sha256), dict(self.curve_max_abs_quote_residual))
        selected = tuple(self.selected_curve_references)
        role_curves = dict(self.role_curve_objects)
        if (not self.requests.requests or len(selected) != len(set(selected))
                or set(curves) & set(blockers)
                or set(curves) | set(blockers) != set(selected)
                or any(not isinstance(key, tuple) or len(key) != 2
                       or key[0] not in {"DiscountingCurves", "IndexForwardingCurves"}
                       or key[1] not in selected for key in role_curves)):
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
        hashes = dict(self.source_sha256)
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


def _yield_curve_id(reference: str) -> str:
    fields = reference.split("/")
    if len(fields) != 3 or fields[0] != "Yield" or not fields[-1]:
        raise ExposureCcsMarketError(f"invalid selected yield curve reference {reference!r}")
    return fields[-1]


def _selected_curves(roles: Mapping[str, ResolvedMarketRole]) -> tuple[str, ...]:
    values = set()
    for role in roles.values():
        values.update(role.objects["DiscountingCurves"].values.values())
        values.update(role.objects["IndexForwardingCurves"].values.values())
    return tuple(sorted(values))


def _validate_selected_curve_roles(
    config_root: ET.Element, roles: Mapping[str, ResolvedMarketRole],
    references: tuple[str, ...],
) -> None:
    """Bind each selected Yield path to both its curve config and role key."""
    nodes = config_root.findall("./YieldCurves/YieldCurve")
    currencies_by_reference: dict[str, list[tuple[str, str]]] = {}
    for role_name, role in roles.items():
        if role.role != role_name:
            raise ExposureCcsMarketError("selected market role key and role name differ")
        discounts = role.objects.get("DiscountingCurves")
        forwards = role.objects.get("IndexForwardingCurves")
        if discounts is None or forwards is None:
            raise ExposureCcsMarketError(f"selected market role {role_name!r} lacks yield mappings")
        for currency, reference in discounts.values.items():
            currencies_by_reference.setdefault(reference, []).append(
                (role_name, currency.strip().upper()))
        for index_name, reference in forwards.values.items():
            currency = index_name.strip().partition("-")[0].upper()
            if len(currency) != 3 or not currency.isalpha():
                raise ExposureCcsMarketError(
                    f"selected forwarding index {index_name!r} has no source currency qualifier")
            currencies_by_reference.setdefault(reference, []).append(
                (role_name, currency))

    for reference in references:
        parts = reference.split("/")
        if (len(parts) != 3 or parts[0] != "Yield" or len(parts[1]) != 3
                or not parts[1].isalpha()):
            raise ExposureCcsMarketError(f"invalid selected Yield reference {reference!r}")
        reference_currency, curve_id = parts[1].upper(), parts[2]
        selected = [node for node in nodes
                    if (node.findtext("./CurveId") or "").strip() == curve_id]
        if len(selected) != 1:
            raise ExposureCcsMarketError(
                f"selected Yield reference {reference!r} has missing or duplicate curve configuration")
        configured_currency = (selected[0].findtext("./Currency") or "").strip().upper()
        if not configured_currency:
            raise ExposureCcsMarketError(
                f"selected Yield reference {reference!r} has no configured curve currency")
        if configured_currency != reference_currency:
            raise ExposureCcsMarketError(
                f"selected Yield reference {reference!r} currency differs from configured curve "
                f"currency {configured_currency!r}")
        bindings = currencies_by_reference.get(reference, ())
        if not bindings or any(currency != configured_currency for _, currency in bindings):
            roles_text = sorted({role_name for role_name, _ in bindings})
            raise ExposureCcsMarketError(
                f"selected Yield reference {reference!r} currency differs from its role binding "
                f"in {roles_text}")


def _build_curve_closure_impl(
    references: tuple[str, ...], sources: Mapping[str, Path], asof: date,
    existing: Mapping[str, ql.YieldTermStructure],
    selected_spots: Mapping[str, CcsFxSpot],
    native_discount_references: Mapping[str, str] | None = None,
) -> tuple[dict[str, ql.YieldTermStructure], dict[str, str],
           dict[str, str], dict[str, float]]:
    curves = {reference: curve for reference, curve in existing.items()
              if reference in references}
    pending = set(references) - curves.keys()
    blockers: dict[str, str] = {}
    quote_hashes: dict[str, str] = {}
    residuals: dict[str, float] = {}
    request = SimpleNamespace(curve_config_file=sources["curveConfigFile"],
                              conventions_file=sources["conventionsFile"])
    while pending:
        progressed = False
        for reference in tuple(sorted(pending)):
            curve_id = _yield_curve_id(reference)
            try:
                spec = resolve_curve_specs(request, {curve_id})[curve_id]
                dependency = spec.discount_curve_id
                dependencies = {}
                if dependency and dependency != curve_id:
                    dependency_refs = [key for key in references
                                       if key.rsplit("/", 1)[-1] == dependency]
                    ready = [key for key in dependency_refs if key in curves]
                    if len(ready) != 1:
                        blockers[reference] = (
                            f"selected dependency {dependency!r} is not uniquely built"
                        )
                        continue
                    dependencies[dependency] = curves[ready[0]]
                built = build_ore_helper_curve(
                    asof=asof,
                    curve_id=curve_id,
                    curve_config_file=sources["curveConfigFile"],
                    conventions_file=sources["conventionsFile"],
                    market_file=sources["marketDataFile"],
                    dependency_curves=dependencies, fixings_file=sources.get("fixingDataFile"),
                )
                curves[reference] = built.curve
                quote_hashes[reference] = sha256(
                    "\n".join(pillar.quote_key for pillar in built.pillars).encode()).hexdigest()
                residuals[reference] = max(abs(pillar.residual) for pillar in built.pillars)
                pending.remove(reference)
                blockers.pop(reference, None)
                progressed = True
            except (ValueError, UnsupportedInputError, KeyError, TypeError,
                    ArithmeticError, RuntimeError) as exc:
                reason = str(exc) or type(exc).__name__
                try:
                    config_root = ET.parse(sources["curveConfigFile"]).getroot()
                    from ingot.adapters.market_inputs.exposure_fx_curve_helpers import (
                        build_selected_fx_forward_curve, is_selected_fx_forward_curve,
                    )
                    if is_selected_fx_forward_curve(config_root, reference):
                        recipe = build_selected_fx_forward_curve(
                            reference=reference, asof=asof,
                            curve_config_file=sources["curveConfigFile"],
                            conventions_file=sources["conventionsFile"],
                            market_file=sources["marketDataFile"],
                            fixings_file=sources.get("fixingDataFile"),
                            available_curves=curves, selected_spots=selected_spots,
                            native_discount_references=native_discount_references or {},
                        )
                    else:
                        recipe = build_ccs_source_yield_curve(
                            reference=reference, asof=asof,
                            curve_config_file=sources["curveConfigFile"],
                            conventions_file=sources["conventionsFile"],
                            market_file=sources["marketDataFile"],
                            fixings_file=sources.get("fixingDataFile"),
                            available_curves=curves, selected_spots=selected_spots,
                        )
                except (ValueError, UnsupportedInputError, KeyError,
                        TypeError, ArithmeticError, RuntimeError) as recipe_exc:
                    blockers[reference] = f"{reason}; source recipe: {recipe_exc}"
                else:
                    curves[reference] = recipe.curve
                    quote_hashes[reference] = sha256(
                        "\n".join(pillar.quote_key for pillar in recipe.pillars).encode()
                    ).hexdigest()
                    residuals[reference] = max(
                        abs(pillar.residual) for pillar in recipe.pillars)
                    pending.remove(reference)
                    blockers.pop(reference, None)
                    progressed = True
        if not progressed:
            break
    for reference in pending:
        blockers.setdefault(reference, "selected curve recipe is not supported by the helper builder")
    return curves, blockers, quote_hashes, residuals


def _build_curve_closure(
    references: tuple[str, ...], sources: Mapping[str, Path], asof: date,
    existing: Mapping[str, ql.YieldTermStructure],
    selected_spots: Mapping[str, CcsFxSpot],
    native_discount_references: Mapping[str, str] | None = None,
) -> tuple[dict[str, ql.YieldTermStructure], dict[str, str],
           dict[str, str], dict[str, float]]:
    with source_curve_ql_state(asof, at_par_coupons=True):
        return _build_curve_closure_impl(
            references, sources, asof, existing, selected_spots,
            native_discount_references)


def build_exposure_ccs_calibration_market(
    *, simulation_file: Path, curve_config_file: Path, conventions_file: Path,
    market_config_file: Path, market_data_file: Path, asof: date,
    fixing_data_file: Path | None = None,
    market_roles: Mapping[str, ResolvedMarketRole],
    existing_curves: Mapping[str, ql.YieldTermStructure] | None = None,
    existing_curve_evidence: Mapping[str, tuple[str, float]] | None = None,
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
    references = _selected_curves(market_roles)
    _validate_selected_curve_roles(config_root, market_roles, references)
    known_currencies = selected_fx_forward_known_currencies(config_root, references)
    native_discount_refs = selected_native_discount_references(
        market_roles, source_paths["marketConfigFile"], set(known_currencies))
    if known_currencies:
        references = tuple(sorted(set(references) | set(native_discount_refs.values())))
    swaps, fxvols, spots = build_ccs_volatility_market(
        config_root, source_paths["marketDataFile"], asof, source_hashes,
        market_roles, requests,
    )
    curves, blockers, curve_quote_hashes, curve_residuals = _build_curve_closure(
        references, source_paths, asof, existing_curves or {}, spots,
        native_discount_references=native_discount_refs)
    for ref, (digest, residual) in (existing_curve_evidence or {}).items():
        if ref not in (existing_curves or {}):
            raise ExposureCcsMarketError("curve evidence has no existing source object")
        if ref in curves:
            curve_quote_hashes[ref] = digest
            curve_residuals[ref] = residual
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
        rates_fx_marginal,
    )


__all__ = [
    "BoundCcsCalibrationRequest", "CcsFxSpot", "CcsFxVolSurface", "CcsSwaptionSurface",
    "ExposureCcsCalibrationMarket", "ExposureCcsMarketError",
    "build_exposure_ccs_calibration_market",
]
