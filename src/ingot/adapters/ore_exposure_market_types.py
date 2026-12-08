"""Resolved source and role bindings for one original Exposure market build."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_fx_vol import ExposureFxVolClosure
from ingot.adapters.market_inputs.exposure_ccs_calibration_market import ExposureCcsCalibrationMarket
from ingot.adapters.market_inputs.exposure_usd6m import ExposureUsd6mClosure
from ingot.adapters.ore_exposure_source import ExposureSimulationSource
from ingot.adapters.product_inputs.raw_capfloor_cubic import RawUsdCubicOptionlets
from ingot.market_types import ResolvedMarketRole
from ingot.ore_definitions.curves import CurvesRequest
from ingot.reports.ore_request import OreReportRequest


class ExposureMarketAssemblyError(ValueError):
    """A raw entrypoint cannot be represented by the selected Exposure market stage."""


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
    curve_quote_key_sha256: Mapping[str, str]
    product_types: tuple[str, ...]
    curve_report_blockers: tuple[str, ...]
    curve_quote_evidence: Mapping[str, tuple[str, float]] = field(default_factory=dict)
    cubic_optionlet_diagnostic: RawUsdCubicOptionlets | None = None
    usd6m_projection_closure: ExposureUsd6mClosure | None = None
    ccs_calibration_market: ExposureCcsCalibrationMarket | None = None

    def __post_init__(self) -> None:
        required_files = {
            "curveConfigFile", "conventionsFile", "marketDataFile", "marketConfigFile",
            "portfolioFile", "fixingDataFile", "pricingEnginesFile", "simulationFile",
        }
        if (set(self.source_files) != required_files
                or self.source_files["simulationFile"] != self.simulation_source.path
                or not self.roles or not isinstance(self.report_request, OreReportRequest)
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
        fx_volatilities = dict(self.available_fx_volatilities)
        ccs_market = self.ccs_calibration_market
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
        usd6m = self.usd6m_projection_closure
        if usd6m is None:
            if "Yield/USD/USD6M" in available or "USD6M" in self.curve_quote_key_sha256:
                raise ValueError("USD6M curve and provenance must be bound together")
        else:
            expected_usd6m_sources = {
                "curveconfig": self.source_sha256.get("curveConfigFile"),
                "conventions": self.source_sha256.get("conventionsFile"),
                "market": self.source_sha256.get("marketDataFile"),
            }
            if (usd6m.asof != self.asof or dict(usd6m.source_sha256) != expected_usd6m_sources
                    or available.get("Yield/USD/USD6M") is not usd6m.usd6m
                    or available.get("Yield/USD/USD1D") is not usd6m.usd1d
                    or available.get("Yield/USD/USD3M") is not usd6m.usd3m
                    or self.curve_quote_key_sha256.get("USD6M") != usd6m.quote_key_sha256):
                raise ValueError("USD6M closure, selected dependencies and provenance differ")
        for role in self.roles.values():
            for section, bound in (("DiscountingCurves", role.discount_curves),
                                   ("IndexForwardingCurves", role.index_curves)):
                mappings = role.selector.objects[section].values
                for name, curve in bound.items():
                    reference = mappings.get(name)
                    if not reference or available.get(reference) is not curve:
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
        if self.ccs_calibration_market is not None:
            names = ("simulationFile", "curveConfigFile", "conventionsFile",
                     "marketConfigFile", "marketDataFile")
            self.ccs_calibration_market.assert_sources_unchanged(
                {name: self.source_files[name] for name in names})
