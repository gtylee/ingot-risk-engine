"""Resolved source and role bindings for one original Exposure market build."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ingot.adapters.ore_run_paths import OreRunPaths
import QuantLib as ql

from ingot.adapters.market_inputs.exposure_fx_vol import ExposureFxVolClosure
from ingot.adapters.market_inputs.exposure_ccs_calibration_market import ExposureCcsCalibrationMarket
from ingot.adapters.market_inputs.exposure_currency_configuration import CurrencyConfigurationSourceEvidence
from ingot.adapters.market_inputs.exposure_ccs_yield_types import SelectedHelperCurrencyUse
from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError
from ingot.domain.fixings import FixingSelection
from ingot.adapters.ore_exposure_source import ExposureSimulationSource
from ingot.adapters.product_inputs.raw_capfloor_cubic import RawUsdCubicOptionlets
from ingot.market_types import ResolvedMarketRole
from ingot.ore_definitions.curves import CurvesRequest
from ingot.reports.ore_request import OreReportRequest


@dataclass(frozen=True)
class ExposureRoleMarket:
    selector: ResolvedMarketRole
    discount_curves: Mapping[str, ql.YieldTermStructure]
    index_curves: Mapping[str, ql.YieldTermStructure]
    fx_spots: Mapping[str, float]
    fx_volatilities: Mapping[str, ExposureFxVolClosure]
    missing: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("discount_curves", "index_curves", "fx_spots", "fx_volatilities"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def local_to(self, currency: str, base_currency: str) -> float:
        """Convert local currency to the requested source-selected base."""
        currency, base_currency = currency.upper(), base_currency.upper()
        if currency == base_currency:
            return 1.0
        pair, reverse = base_currency + currency, currency + base_currency
        if pair in self.fx_spots:
            return 1.0 / self.fx_spots[pair]
        if reverse in self.fx_spots:
            return self.fx_spots[reverse]
        raise ExposureMarketAssemblyError(f"source FX conversion {currency}/{base_currency} is unavailable")

    def local_to_eur(self, currency: str) -> float:
        """Explicit EUR conversion used by bounded EUR-valued product adapters."""
        return self.local_to(currency, "EUR")


@dataclass(frozen=True)
class ExposureMarketAssembly:
    """Run-scoped raw inputs and built market objects, separated by ORE role."""

    entrypoint: Path
    asof: date
    source_files: Mapping[str, Path]
    report_request: OreReportRequest
    curves_request: CurvesRequest | None
    curve_columns: tuple[tuple[str, str, str], ...]
    curve_request_error: str
    simulation_source: ExposureSimulationSource
    roles: Mapping[str, ExposureRoleMarket]
    available_curves: Mapping[str, ql.YieldTermStructure]
    available_fx_spots: Mapping[str, float]
    available_fx_volatilities: Mapping[str, ExposureFxVolClosure]
    source_sha256: Mapping[str, str]
    fixing_selection: FixingSelection
    curve_quote_key_sha256: Mapping[str, str]
    product_types: tuple[str, ...]
    curve_report_blockers: tuple[str, ...]
    curve_quote_evidence: Mapping[str, tuple[str, float]] = field(default_factory=dict)
    cubic_optionlet_diagnostic: RawUsdCubicOptionlets | None = None
    ccs_calibration_market: ExposureCcsCalibrationMarket | None = None
    currency_configuration_evidence: CurrencyConfigurationSourceEvidence | None = None
    selected_helper_currency_uses: tuple[SelectedHelperCurrencyUse, ...] = ()
    selected_curve_dependencies: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    run_paths: OreRunPaths | None = None

    def __post_init__(self) -> None:
        if self.run_paths is not None:
            self.run_paths.assert_entrypoint(self.entrypoint)
        required_files = {
            "curveConfigFile", "conventionsFile", "marketDataFile", "marketConfigFile",
            "portfolioFile", "fixingDataFile", "pricingEnginesFile", "simulationFile",
        }
        optional_files = {
            "calendarAdjustment", "xvaSensitivityMarketConfigFile",
            "xvaSensitivityConfigFile",
        }
        if (not required_files.issubset(self.source_files)
                or set(self.source_files) - required_files - optional_files
                or self.source_files["simulationFile"] != self.simulation_source.path
                or not self.roles or not isinstance(self.report_request, OreReportRequest)
                or not isinstance(self.fixing_selection, FixingSelection)
                or self.fixing_selection.asof != self.asof
                or self.fixing_selection.source_sha256 != self.source_sha256.get("fixingDataFile")
                or self.fixing_selection.source_path != self.source_files["fixingDataFile"].resolve()
                or (self.curves_request is None and self.curve_columns)):
            raise ValueError("Exposure market assembly source and role identities are incomplete")
        available = dict(self.available_curves)
        spots = dict(self.available_fx_spots)
        if any(not isinstance(reference, str) or not reference
               or isinstance(value, bool) or not isinstance(value, (int, float))
               or not isfinite(value) or value <= 0
               for reference, value in spots.items()):
            raise ValueError("Exposure FX spot references and values must be valid")
        evidence = dict(self.curve_quote_evidence)
        if set(evidence) - set(available) or any(
            len(digest) != 64 or not isfinite(residual) or not 0 <= residual <= 1e-8
            or self.curve_quote_key_sha256.get(ref.rsplit("/", 1)[-1]) != digest
            for ref, (digest, residual) in evidence.items()
        ):
            raise ValueError("selected curve quote evidence differs from assembly provenance")
        object.__setattr__(self, "curve_quote_evidence", MappingProxyType(evidence))
        dependencies = {ref: tuple(deps) for ref, deps in self.selected_curve_dependencies.items()}
        if any(ref not in evidence or ref in deps or len(deps) != len(set(deps))
               or any(dep not in available for dep in deps) for ref, deps in dependencies.items()):
            raise ValueError("selected dependency graph differs from built Exposure curves")
        object.__setattr__(self, "selected_curve_dependencies", MappingProxyType(dependencies))
        fx_volatilities = dict(self.available_fx_volatilities)
        ccs_market = self.ccs_calibration_market
        currency_evidence = self.currency_configuration_evidence
        if currency_evidence is not None and not isinstance(
                currency_evidence, CurrencyConfigurationSourceEvidence):
            raise ValueError("currency configuration source evidence has an invalid type")
        currency_uses = tuple(self.selected_helper_currency_uses)
        if any(not isinstance(item, SelectedHelperCurrencyUse) for item in currency_uses):
            raise ValueError("selected helper currency evidence has an invalid type")
        object.__setattr__(self, "selected_helper_currency_uses", currency_uses)
        if ccs_market is not None:
            expected_ccs_sources = {
                "simulationFile": self.simulation_source.source_sha256,
                "curveConfigFile": self.source_sha256.get("curveConfigFile"),
                "conventionsFile": self.source_sha256.get("conventionsFile"),
                "marketConfigFile": self.source_sha256.get("marketConfigFile"),
                "marketDataFile": self.source_sha256.get("marketDataFile"),
                "fixingDataFile": self.source_sha256.get("fixingDataFile"),
            }
            if (dict(ccs_market.source_sha256) != expected_ccs_sources
                    or ccs_market.requests.source_sha256 != self.simulation_source.source_sha256
                    or ccs_market.requests.factor_order != self.simulation_source.factor_order
                    or (not ccs_market.rates_fx_marginal and set(self.product_types) != {"Swap"})
                    or (ccs_market.rates_fx_marginal
                        and not set(self.product_types) <= {"FxForward", "FxOption",
                            "ForwardRateAgreement", "Swap", "CapFloor", "Swaption", "CallableSwap"})):
                raise ValueError("CCS calibration market sources differ from Exposure assembly")
            for reference, curve in ccs_market.curve_objects.items():
                if reference in available and available[reference] is not curve:
                    raise ValueError("CCS selected curve object differs from shared Exposure object")
            for reference, spot in ccs_market.fx_spots.items():
                selected_pairs = [role.selector.objects["FxSpots"].values
                                  for role in self.roles.values()]
                if not any(mapping.get(spot.pair) == reference for mapping in selected_pairs):
                    raise ValueError("CCS source spot is outside resolved Exposure market roles")
        for role in self.roles.values():
            for section, bound in (("DiscountingCurves", role.discount_curves),
                                   ("IndexForwardingCurves", role.index_curves)):
                mappings = role.selector.objects[section].values
                for name, curve in bound.items():
                    reference = mappings.get(name)
                    role_section = ("DiscountingCurves" if section == "DiscountingCurves"
                                    else "IndexForwardingCurves")
                    scenario_curve = (ccs_market.curve_for(role_section, reference)
                                      if ccs_market is not None and reference else None)
                    if (not reference or (available.get(reference) is not curve
                                          and scenario_curve is not curve)):
                        raise ValueError("Exposure role curve is not its selected shared source object")
            for pair, volatility in role.fx_volatilities.items():
                reference = role.selector.objects["FxVolatilities"].values.get(pair)
                if not reference or fx_volatilities.get(reference) is not volatility:
                    raise ValueError("Exposure role volatility is not its selected shared source object")
            for pair, spot in role.fx_spots.items():
                reference = role.selector.objects["FxSpots"].values.get(pair)
                if not reference or spots.get(reference) != spot:
                    raise ValueError("Exposure role spot is not its selected shared source object")
        object.__setattr__(self, "entrypoint", Path(self.entrypoint).resolve())
        object.__setattr__(self, "curve_columns", tuple(self.curve_columns))
        for name, value in (("source_files", self.source_files), ("roles", self.roles),
                            ("available_curves", available), ("available_fx_spots", spots),
                            ("available_fx_volatilities", fx_volatilities),
                            ("source_sha256", self.source_sha256),
                            ("curve_quote_key_sha256", self.curve_quote_key_sha256)):
            object.__setattr__(self, name, MappingProxyType(dict(value)))

    def assert_sources_unchanged(self) -> None:
        """Keep a resolved entrypoint context tied to the source bytes it built."""
        for name, path in self.source_files.items():
            if name == "simulationFile":
                self.simulation_source.assert_unchanged()
                continue
            expected = self.source_sha256.get(name)
            try:
                actual = sha256(path.read_bytes()).hexdigest()
            except OSError as exc:
                raise ExposureMarketAssemblyError(
                    f"resolved Exposure source is unavailable: {name}") from exc
            if expected is None or actual != expected:
                raise ExposureMarketAssemblyError(f"resolved Exposure source changed: {name}")
        try:
            actual_entrypoint = sha256(self.entrypoint.read_bytes()).hexdigest()
        except OSError as exc:
            raise ExposureMarketAssemblyError("resolved Exposure entrypoint is unavailable") from exc
        if actual_entrypoint != self.source_sha256.get("oreXml"):
            raise ExposureMarketAssemblyError("resolved Exposure entrypoint changed")
        if not self.fixing_selection.source_is_unchanged():
            raise ExposureMarketAssemblyError("resolved fixing selection source changed")
        if self.currency_configuration_evidence is not None:
            try:
                self.currency_configuration_evidence.assert_unchanged()
            except (OSError, ValueError) as exc:
                raise ExposureMarketAssemblyError(
                    "resolved currency configuration source changed") from exc
        for use in self.selected_helper_currency_uses:
            path = self.source_files.get(use.source_file)
            expected = self.source_sha256.get(use.source_file)
            if path is None or expected != use.source_sha256:
                raise ExposureMarketAssemblyError("selected helper currency source binding differs")
            try:
                actual = sha256(path.read_bytes()).hexdigest()
            except OSError as exc:
                raise ExposureMarketAssemblyError(
                    f"selected helper currency source is unavailable: {use.source_file}") from exc
            if actual != use.source_sha256:
                raise ExposureMarketAssemblyError(
                    f"selected helper currency source changed: {use.source_file}")
        if self.ccs_calibration_market is not None:
            names = ("simulationFile", "curveConfigFile", "conventionsFile",
                     "marketConfigFile", "marketDataFile")
            self.ccs_calibration_market.assert_sources_unchanged(
                {name: self.source_files[name] for name in names})


@dataclass(frozen=True)
class OrdinaryCCSPricingMarket:
    """Source-bound pricing-only market for deterministic ordinary CCS reports.

    This contract deliberately has no simulation source, simulation selector,
    calibrated model, or scenario objects. Its only resolved market role is
    the ORE ``pricing`` role used by the ordinary analytic.
    """

    entrypoint: Path
    asof: date
    source_files: Mapping[str, Path]
    report_request: OreReportRequest
    roles: Mapping[str, ExposureRoleMarket]
    fixing_selection: FixingSelection
    source_sha256: Mapping[str, str]
    curve_quote_key_sha256: Mapping[str, str]
    product_types: tuple[str, ...]

    def __post_init__(self) -> None:
        required = {
            "curveConfigFile", "conventionsFile", "marketDataFile", "marketConfigFile",
            "portfolioFile", "fixingDataFile", "pricingEnginesFile",
        }
        if (not required.issubset(self.source_files)
                or set(self.source_files) - required - {"calendarAdjustment"}
                or set(self.roles) != {"pricing"}
                or self.roles["pricing"].selector.role != "pricing"
                or not isinstance(self.report_request, OreReportRequest)
                or not isinstance(self.fixing_selection, FixingSelection)
                or self.fixing_selection.asof != self.asof
                or self.fixing_selection.source_sha256 != self.source_sha256.get("fixingDataFile")
                or self.fixing_selection.source_path != self.source_files["fixingDataFile"].resolve()
                or tuple(self.product_types) != ("Swap",)
                or len(self.source_sha256.get("oreXml", "")) != 64):
            raise ValueError("ordinary CCS pricing market must bind only complete pricing sources")
        for name, path in self.source_files.items():
            if len(self.source_sha256.get(name, "")) != 64 or not Path(path).is_file():
                raise ValueError(f"ordinary CCS pricing source identity is incomplete: {name}")
        object.__setattr__(self, "entrypoint", Path(self.entrypoint).resolve())
        object.__setattr__(self, "source_files", MappingProxyType(dict(self.source_files)))
        object.__setattr__(self, "roles", MappingProxyType(dict(self.roles)))
        object.__setattr__(self, "source_sha256", MappingProxyType(dict(self.source_sha256)))
        object.__setattr__(self, "curve_quote_key_sha256",
                           MappingProxyType(dict(self.curve_quote_key_sha256)))
        object.__setattr__(self, "product_types", tuple(self.product_types))

    def assert_sources_unchanged(self) -> None:
        """Verify every selected input and the entrypoint still match the built market."""
        for name, path in self.source_files.items():
            try:
                actual = sha256(path.read_bytes()).hexdigest()
            except OSError as exc:
                raise ExposureMarketAssemblyError(
                    f"ordinary CCS source is unavailable: {name}") from exc
            if actual != self.source_sha256.get(name):
                raise ExposureMarketAssemblyError(f"ordinary CCS source changed: {name}")
        try:
            actual_entrypoint = sha256(self.entrypoint.read_bytes()).hexdigest()
        except OSError as exc:
            raise ExposureMarketAssemblyError("ordinary CCS entrypoint is unavailable") from exc
        if actual_entrypoint != self.source_sha256.get("oreXml"):
            raise ExposureMarketAssemblyError("ordinary CCS entrypoint changed")
