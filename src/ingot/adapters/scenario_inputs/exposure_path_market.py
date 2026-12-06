"""Selected raw Exposure market objects for stochastic product path adapters."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ingot.adapters.market_inputs.exposure_fx_vol import (
    ExposureFxVolClosure, ExposureFxVolSources, build_exposure_eurusd_fx_vol,
)
from ingot.adapters.market_inputs.exposure_usd_in_eur import (
    ExposureUsdInEurSources, build_exposure_usd_in_eur_closure,
)
from ingot.adapters.ore_exposure_market import ExposureMarketAssembly, assemble_exposure_market
from ingot.adapters.product_inputs.raw_capfloor import (
    read_capfloor_vol_decay, read_raw_usd_capfloor_case,
)
from ingot.adapters.scenario_inputs.capfloor_market import Curve, _model_clock_view


class ExposurePathMarketError(ValueError):
    """The selected raw Exposure market is outside this stochastic slice."""


_SIMULATION_SHA256 = "bd635f6d82f62494dc23cbc52d561a5165e9d3d656bfd2f3b4b8bc6c4805ed22"


@dataclass(frozen=True, slots=True)
class ExposurePathMarket:
    """Raw-source curves and volatility terms used to price supplied paths."""

    assembly: ExposureMarketAssembly
    curves: Mapping[str, Curve]
    usd_projection: Curve | None
    fx_volatility: ExposureFxVolClosure
    simulation_file: Path
    source_files: Mapping[str, Path]
    fx_decay: str
    capfloor_decay: str | None
    source_sha256: Mapping[str, str]

    def __post_init__(self) -> None:
        curves = dict(self.curves)
        if set(curves) != {"EUR", "USD"} or not self.source_sha256:
            raise ExposurePathMarketError("stochastic Exposure market requires source EUR/USD curves and hashes")
        object.__setattr__(self, "curves", MappingProxyType(curves))
        object.__setattr__(self, "source_sha256", MappingProxyType(dict(self.source_sha256)))
        object.__setattr__(self, "source_files", MappingProxyType(
            {name: Path(path).resolve() for name, path in self.source_files.items()}))
        if set(self.source_sha256) != set(self.source_files):
            raise ExposurePathMarketError("every path valuation source hash needs its source file")

    @property
    def asof(self) -> date:
        """Configured valuation date exposed to the shared scenario context."""
        return self.assembly.asof

    def assert_sources_unchanged(self) -> None:
        """Reject source edits made after the market and contracts were resolved."""
        for name, path in self.source_files.items():
            try:
                digest = sha256(path.read_bytes()).hexdigest()
            except OSError as exc:
                raise ExposurePathMarketError(f"raw source unavailable after market build: {name}") from exc
            if digest != self.source_sha256[name]:
                raise ExposurePathMarketError(f"raw source changed after market build: {name}")


def build_exposure_path_market(ore_xml: str | Path) -> ExposurePathMarket:
    """Bind exact original Exposure curves, USD optionlets and EUR/USD FX vol."""
    entrypoint = Path(ore_xml).resolve()
    assembly = assemble_exposure_market(entrypoint)
    case = entrypoint.stem.removeprefix("ore_")
    if case not in {"capfloor", "fx"}:
        raise ExposurePathMarketError("only original Exposure capfloor and fx entrypoints are supported")
    expected_products = {"CapFloor"} if case == "capfloor" else {"FxForward", "FxOption"}
    if set(assembly.product_types) != expected_products:
        raise ExposurePathMarketError("original Exposure portfolio membership differs")
    files = assembly.source_files
    for role_name in ("pricing", "simulation"):
        role = assembly.roles.get(role_name)
        if (role is None or role.selector.requested_configuration != "xois_eur"
                or role.selector.selected_configuration != "xois_eur"):
            raise ExposurePathMarketError(f"original {role_name} role must resolve to xois_eur")
    pricing = assembly.roles.get("pricing")
    if pricing is None:
        raise ExposurePathMarketError("selected pricing market is unavailable")
    discount_mapping = pricing.selector.objects["DiscountingCurves"].values
    if (discount_mapping.get("EUR") != "Yield/EUR/EUR1D"
            or discount_mapping.get("USD") != "Yield/USD/USD-IN-EUR"
            or "USD" not in pricing.discount_curves):
        raise ExposurePathMarketError("pricing market must select EUR1D and USD-IN-EUR discount roles")
    if not any(key in pricing.fx_spots for key in ("EURUSD", "EUR/USD")):
        raise ExposurePathMarketError("selected pricing market must bind the raw EUR/USD spot")
    digest = sha256(repr(sorted(assembly.source_sha256.items())).encode("utf-8")).hexdigest()
    selected_curves = dict(pricing.discount_curves)
    if "EUR" not in selected_curves:
        # Capfloor's USD-only portfolio does not cause market assembly to bind
        # the EUR reporting curve. Rebuild the explicitly selected EUR1D object
        # from the same raw market snapshot for EUR-domestic path pricing.
        closure = build_exposure_usd_in_eur_closure(ExposureUsdInEurSources(
            files["curveConfigFile"], files["conventionsFile"],
            files["marketDataFile"], assembly.asof))
        selected_curves["EUR"] = closure.eur1d
    model_curves = {
        currency: _model_clock_view(selected_curves[currency], assembly.asof,
            "EUR1D" if currency == "EUR" else "USD-IN-EUR", digest)
        for currency in ("EUR", "USD")
    }
    projection = None
    capfloor_decay = None
    if case == "capfloor":
        projection_mapping = pricing.selector.objects["IndexForwardingCurves"].values
        if (projection_mapping.get("USD-LIBOR-3M") != "Yield/USD/USD3M"
                or "USD-LIBOR-3M" not in pricing.index_curves):
            raise ExposurePathMarketError("cap/floor pricing requires the selected USD3M projection role")
        projection = _model_clock_view(pricing.index_curves["USD-LIBOR-3M"], assembly.asof,
                                       "USD3M", digest)
        _simulation, capfloor_decay = read_capfloor_vol_decay(read_raw_usd_capfloor_case(entrypoint))

    fxvol = build_exposure_eurusd_fx_vol(ExposureFxVolSources(
        entrypoint, files["curveConfigFile"], files["marketConfigFile"], files["marketDataFile"]))
    simulation_source = assembly.simulation_source
    if simulation_source.fx_volatility_decay != "ConstantVariance":
        raise ExposurePathMarketError("source FX volatility supports ConstantVariance decay only")
    hashes = dict(assembly.source_sha256)
    hashes.update({f"fxvol:{name}": value for name, value in fxvol.source_sha256})
    simulation_digest = simulation_source.source_sha256
    if simulation_digest != _SIMULATION_SHA256:
        raise ExposurePathMarketError("simulation config differs from pinned original Exposure source")
    hashes["simulation.xml"] = simulation_digest
    source_paths = {
        "curveConfigFile": files["curveConfigFile"],
        "conventionsFile": files["conventionsFile"],
        "marketDataFile": files["marketDataFile"],
        "marketConfigFile": files["marketConfigFile"],
        "portfolioFile": files["portfolioFile"],
        "fixingDataFile": files["fixingDataFile"],
        "pricingEnginesFile": files["pricingEnginesFile"],
        "oreXml": entrypoint,
        "fxvol:ore": entrypoint,
        "fxvol:curveconfig": files["curveConfigFile"],
        "fxvol:todaysmarket": files["marketConfigFile"],
        "fxvol:market": files["marketDataFile"],
        "simulation.xml": files["simulationFile"],
    }
    return ExposurePathMarket(assembly, model_curves, projection, fxvol,
                              files["simulationFile"], source_paths, "ConstantVariance",
                              capfloor_decay, hashes)
