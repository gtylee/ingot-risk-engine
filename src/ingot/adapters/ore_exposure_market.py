"""Diagnostic market assembly for unchanged pinned Exposure ORE entrypoints.

This is a market stage, not an analytic/report route. It binds only curves
whose source-built recipes have been independently checked; absent products
and market objects remain explicit dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.ore_exposure_source import (
    ExposureSimulationSource, ExposureSourceError, resolve_exposure_source_files,
)
from ingot.market_types import ResolvedMarketRole
from ingot.ore_definitions.curves import CurvesRequest, UnsupportedCurvesReport, _selected_columns
from ingot.adapters.product_inputs.raw_capfloor import read_raw_usd_capfloor_case
from ingot.adapters.product_inputs.raw_capfloor_cubic import RawUsdCubicOptionlets, build_raw_usd_cubic_optionlets
from ingot.adapters.market_inputs.exposure_fx_vol import (ExposureFxVolClosure, ExposureFxVolSources,
                              build_exposure_eurusd_fx_vol)
from ingot.adapters.ore_exposure_eur6m import build_exposure_eur6m_closure
from ingot.adapters.market_inputs.exposure_usd import ExposureUsdSources, build_exposure_usd_closure
from ingot.adapters.market_inputs.exposure_usd_in_eur import ExposureUsdInEurSources, build_exposure_usd_in_eur_closure


class ExposureMarketAssemblyError(ValueError):
    """A raw entrypoint cannot be represented by the pinned Exposure market stage."""


# These are byte identities of the five unchanged ORE bf423b2b Exposure
# entrypoints and portfolios. The diagnostic does not interpret edited runs.
_PINNED_ENTRYPOINTS = {
    "fx": ("762cf6cec5b1f67135c99e606986b8073ad3454ad815d70e6fad094412088cb3",
           "c0003e6b9d4f4701a0a39a6bd0a6aab30f89b6dddc1059ab55eee0762f9e0660"),
    "fra": ("94bb9bd14db6771c6e25bf5b640829be699bf9b3bae1131107c5e589b87bbb79",
            "32df95b84d0e42a5498dc88dd8505f50711b98ae13178de072162b208fdadc87"),
    "capfloor": ("e906bfdb16c73b4de14d1032aa42d5a9aa4a9ccb6f7a9b97bb1bca440ccd4882",
                 "1e4c7fd6a11e9ea024f0639a7c213ce1a7ad20fb4dd0a3a91a0bf3ed234756a6"),
    "ccs": ("d2e4f19e20ef226f4b197471bb40be35a02df6fd3631384a4923db7c37429ed4",
            "42d5eebd7d8ec7926571312009419703968c983d4b595c003f6dfcbfa1cdde73"),
    "swaption": ("32b42ea8f6b9ac8cdb3be6aa83132f55912f9d975dd91c89561b178227787ad4",
                 "fe96de15ecbec7428da5b3e12006cd03da28897f4ee4fb274b829098a5ca9d66"),
}
_PINNED_MARKET_CONFIG_SHA256 = "efab25ee9fa6883c75b2d8ada72bbdb38deb294834e6639570777acb6ddd6433"
_PINNED_FIXINGS_SHA256 = "3278d52f4fc1d8befe98273c20bc5b89f2f5684b593cf96b95ea47f6cd11b9f7"
_PINNED_ENGINES_SHA256 = "dc2eb9910b26740009dbf8ff7e04a1b00251a5b26b005f97b2534c267d1e148d"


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

    def local_to_eur(self, currency: str) -> float:
        """ORE local-to-EUR factor from the selected source spot orientation."""
        currency = currency.upper()
        if currency == "EUR":
            return 1.0
        pair = "EUR" + currency
        reverse = currency + "EUR"
        if pair in self.fx_spots:
            return 1.0 / self.fx_spots[pair]
        if reverse in self.fx_spots:
            return self.fx_spots[reverse]
        raise ExposureMarketAssemblyError(f"source FX conversion {currency}/EUR is unavailable")


@dataclass(frozen=True)
class ExposureMarketAssembly:
    entrypoint: Path
    asof: date
    source_files: Mapping[str, Path]
    simulation_source: ExposureSimulationSource
    roles: Mapping[str, ExposureRoleMarket]
    source_sha256: Mapping[str, str]
    curve_quote_key_sha256: Mapping[str, str]
    product_types: tuple[str, ...]
    curve_report_blockers: tuple[str, ...]
    cubic_optionlet_diagnostic: RawUsdCubicOptionlets | None = None

    def __post_init__(self) -> None:
        required_files = {
            "curveConfigFile", "conventionsFile", "marketDataFile", "marketConfigFile",
            "portfolioFile", "fixingDataFile", "pricingEnginesFile", "simulationFile",
        }
        if (set(self.source_files) != required_files
                or self.source_files["simulationFile"] != self.simulation_source.path
                or not self.roles):
            raise ValueError("Exposure market assembly source and role identities are incomplete")
        for name in ("source_files", "roles", "source_sha256", "curve_quote_key_sha256"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))


def _requirements(portfolio: Path) -> tuple[set[str], set[str], set[str], set[str]]:
    root = ET.fromstring(portfolio.read_bytes())
    if root.tag != "Portfolio":
        raise ExposureMarketAssemblyError("Portfolio root is required")
    currencies: set[str] = set()
    indexes: set[str] = set()
    pairs: set[str] = set()
    kinds: set[str] = set()
    for trade in root.findall("./Trade"):
        kind = (trade.findtext("TradeType") or "").strip()
        if not kind:
            raise ExposureMarketAssemblyError("TradeType is missing")
        kinds.add(kind)
        trade_currencies = {(node.text or "").strip().upper() for node in trade.iter("Currency") if (node.text or "").strip()}
        currencies.update(trade_currencies)
        indexes.update((node.text or "").strip() for node in trade.iter("Index") if (node.text or "").strip())
        if kind == "Swap" and len(trade_currencies) > 1:
            if len(trade_currencies) != 2:
                raise ExposureMarketAssemblyError("multi-currency Swap has more than two currencies")
            pairs.add("".join(sorted(trade_currencies)))
        bought = (trade.findtext("./FxForwardData/BoughtCurrency") or trade.findtext("./FxOptionData/BoughtCurrency") or "").strip().upper()
        sold = (trade.findtext("./FxForwardData/SoldCurrency") or trade.findtext("./FxOptionData/SoldCurrency") or "").strip().upper()
        if kind in {"FxForward", "FxOption"}:
            if len(bought) != 3 or len(sold) != 3 or bought == sold:
                raise ExposureMarketAssemblyError(f"{kind} has invalid currency pair")
            currencies.update((bought, sold))
            pairs.add(bought + sold)
    if not kinds:
        raise ExposureMarketAssemblyError("Portfolio has no trades")
    # NPV reporting is in the original EUR base currency, so every non-EUR
    # local currency also requires a source FX conversion even without an FX trade.
    pairs.update("EUR" + currency for currency in currencies if currency != "EUR")
    return currencies, indexes, pairs, kinds


def _curves_report_blockers(run_root: ET.Element, market_config: Path,
                            available: Mapping[str, ql.YieldTermStructure]) -> tuple[str, ...]:
    analytics = run_root.findall("./Analytics/Analytic[@type='curves']")
    if not analytics:
        return ()
    if len(analytics) != 1:
        return ("curves analytic is duplicated",)
    parameters = {}
    for node in analytics[0].findall("Parameter"):
        name = node.get("name", "")
        if not name or name in parameters:
            return (f"curves parameter {name!r} is missing or duplicated",)
        parameters[name] = (node.text or "").strip()
    if parameters.get("active", "N").upper() != "Y":
        return ()
    try:
        request = CurvesRequest.from_parameters(parameters)
        columns = _selected_columns(market_config.read_bytes(), request.configuration)
    except (UnsupportedCurvesReport, ET.ParseError) as exc:
        return (str(exc),)
    missing = []
    if request.output_todays_market_calibration:
        missing.append("curves: requested todays-market calibration report is unavailable")
    for role, name, reference in columns:
        if role not in {"discount", "index"}:
            missing.append(f"curves: unsupported {role} object {name}:{reference}")
        elif reference not in available:
            missing.append(f"curves: unbuilt {role} object {name}:{reference}")
    return tuple(missing)


def assemble_exposure_market(ore_xml: Path) -> ExposureMarketAssembly:
    """Build supported source curves, then bind required objects per ORE role.

    Missing objects are returned as diagnostics. This function does not price,
    simulate, activate analytics or write any ORE report.
    """
    entrypoint = Path(ore_xml).resolve()
    root = ET.fromstring(entrypoint.read_bytes())
    if root.tag != "ORE":
        raise ExposureMarketAssemblyError("ORE root is required")
    try:
        asof, source_files, simulation_source = resolve_exposure_source_files(entrypoint, root)
    except ExposureSourceError as exc:
        raise ExposureMarketAssemblyError(str(exc)) from exc
    paths = {name: path for name, path in source_files.items() if name != "simulationFile"}
    case = entrypoint.stem.removeprefix("ore_")
    pinned = _PINNED_ENTRYPOINTS.get(case)
    if (pinned is None or sha256(entrypoint.read_bytes()).hexdigest() != pinned[0]
            or sha256(paths["portfolioFile"].read_bytes()).hexdigest() != pinned[1]
            or sha256(paths["marketConfigFile"].read_bytes()).hexdigest() != _PINNED_MARKET_CONFIG_SHA256
            or sha256(paths["fixingDataFile"].read_bytes()).hexdigest() != _PINNED_FIXINGS_SHA256
            or sha256(paths["pricingEnginesFile"].read_bytes()).hexdigest() != _PINNED_ENGINES_SHA256):
        raise ExposureMarketAssemblyError("modified or unsupported Exposure entrypoint or input source")
    roles = resolve_market_roles(root, paths["marketConfigFile"])
    required_currencies, required_indexes, required_pairs, kinds = _requirements(paths["portfolioFile"])
    sources = (paths["curveConfigFile"], paths["conventionsFile"], paths["marketDataFile"], asof)
    cross = build_exposure_usd_in_eur_closure(ExposureUsdInEurSources(*sources))
    usd = build_exposure_usd_closure(ExposureUsdSources(*sources))
    if cross.source_sha256 != usd.source_sha256:
        raise ExposureMarketAssemblyError("Exposure curve sources differ")
    available = {
        "Yield/EUR/EUR1D": cross.eur1d,
        "Yield/EUR/EUR3M": cross.eur3m,
        "Yield/USD/USD1D": usd.usd1d,
        "Yield/USD/USD3M": cross.usd3m,
        "Yield/USD/USD-IN-EUR": cross.usd_in_eur,
    }
    quote_key_digests = {"USD-IN-EUR": cross.quote_key_sha256,
                         "USD1D/USD3M": usd.quote_key_sha256}
    if "EUR-EURIBOR-6M" in required_indexes:
        eur6m = build_exposure_eur6m_closure(
            *sources[:3], paths["marketConfigFile"], asof, roles["pricing"])
        source_hashes = dict(eur6m.source_sha256)
        cross_hashes = dict(cross.source_sha256)
        for name, key in (("curveConfigFile", "curveconfig"),
                          ("conventionsFile", "conventions"),
                          ("marketDataFile", "market")):
            if source_hashes[name] != cross_hashes[key]:
                raise ExposureMarketAssemblyError(f"EUR6M and cross-currency {key} sources differ")
        available["Yield/EUR/EUR6M"] = eur6m.eur6m
        quote_key_digests["EUR6M"] = sha256("\n".join(eur6m.quote_ids).encode()).hexdigest()
    spots = {"FX/EUR/USD": cross.spot_eur_usd}
    volatilities = {}
    if case == "capfloor":
        fx_vol = build_exposure_eurusd_fx_vol(ExposureFxVolSources(
            entrypoint, paths["curveConfigFile"], paths["marketConfigFile"],
            paths["marketDataFile"]))
        if fx_vol.spot_quote_id != "FX/RATE/EUR/USD" or fx_vol.spot != cross.spot_eur_usd:
            raise ExposureMarketAssemblyError("FX volatility and curve spot sources differ")
        volatilities["FXVolatility/EUR/USD/EURUSD"] = fx_vol
    cubic_optionlets = None
    if case == "capfloor":
        capfloor_case = read_raw_usd_capfloor_case(entrypoint)
        cubic_optionlets = build_raw_usd_cubic_optionlets(
            capfloor_case, usd, paths["conventionsFile"])
    role_markets = {}
    for role_name, selected in roles.items():
        bound_discount = {}
        bound_index = {}
        bound_spot = {}
        bound_vol = {}
        missing = []
        for currency in sorted(required_currencies):
            ref = selected.objects["DiscountingCurves"].values.get(currency)
            if ref is None or ref not in available:
                missing.append(f"{role_name}:DiscountingCurves:{currency}:{ref or 'unmapped'}")
            else:
                bound_discount[currency] = available[ref]
        for index in sorted(required_indexes):
            ref = selected.objects["IndexForwardingCurves"].values.get(index)
            if ref is None or ref not in available:
                missing.append(f"{role_name}:IndexForwardingCurves:{index}:{ref or 'unmapped'}")
            else:
                bound_index[index] = available[ref]
        for pair in sorted(required_pairs):
            ref = selected.objects["FxSpots"].values.get(pair)
            if ref is None or ref not in spots:
                missing.append(f"{role_name}:FxSpots:{pair}:{ref or 'unmapped'}")
            else:
                bound_spot[pair] = spots[ref]
            vol_ref = selected.objects["FxVolatilities"].values.get(pair)
            if vol_ref in volatilities:
                bound_vol[pair] = volatilities[vol_ref]
        if role_name == "pricing":
            if "FxOption" in kinds:
                for pair in sorted(required_pairs):
                    ref = selected.objects["FxVolatilities"].values.get(pair)
                    if pair not in bound_vol:
                        missing.append(f"pricing:FxVolatilities:{pair}:{ref or 'unmapped'}")
            if "CapFloor" in kinds:
                for currency in sorted(required_currencies):
                    ref = selected.objects["CapFloorVolatilities"].values.get(currency)
                    missing.append(f"pricing:CapFloorVolatilities:{currency}:{ref or 'unmapped'}")
            if "Swaption" in kinds or "CallableSwap" in kinds:
                for currency in sorted(required_currencies):
                    ref = selected.objects["SwaptionVolatilities"].values.get(currency)
                    missing.append(f"pricing:SwaptionVolatilities:{currency}:{ref or 'unmapped'}")
                missing.append("pricing:Swaption/CallableSwap model and exercise engine:unavailable")
        role_markets[role_name] = ExposureRoleMarket(selected, bound_discount, bound_index,
                                                    bound_spot, bound_vol, tuple(missing))
    digests = {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    digests["oreXml"] = sha256(entrypoint.read_bytes()).hexdigest()
    blockers = _curves_report_blockers(root, paths["marketConfigFile"], available)
    return ExposureMarketAssembly(entrypoint, asof, source_files, simulation_source,
                                  role_markets, digests,
                                  quote_key_digests, tuple(sorted(kinds)), blockers,
                                  cubic_optionlets)


__all__ = ["ExposureMarketAssembly", "ExposureMarketAssemblyError",
           "ExposureRoleMarket", "assemble_exposure_market"]


def main(argv: list[str] | None = None) -> int:
    """Print source-bound market diagnostics without invoking ORE analytics."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Inspect pinned Exposure market dependencies")
    parser.add_argument("ore_xml", type=Path)
    args = parser.parse_args(argv)
    assembly = assemble_exposure_market(args.ore_xml)
    print(json.dumps({
        "entrypoint": str(assembly.entrypoint),
        "asof": assembly.asof.isoformat(),
        "product_types": assembly.product_types,
        "source_sha256": dict(assembly.source_sha256),
        "curve_quote_key_sha256": dict(assembly.curve_quote_key_sha256),
        "curve_report_blockers": assembly.curve_report_blockers,
        "cubic_optionlet_diagnostic": None if assembly.cubic_optionlet_diagnostic is None else {
            "source": assembly.cubic_optionlet_diagnostic.source,
            "fixing_count": len(assembly.cubic_optionlet_diagnostic.fixing_dates),
            "max_abs_unit_pv_residual": assembly.cubic_optionlet_diagnostic.max_abs_unit_pv_residual,
        },
        "roles": {name: {
            "requested_selector": role.selector.requested_configuration,
            "selected_configuration": role.selector.selected_configuration,
            "discount_curves": {key: role.selector.objects["DiscountingCurves"].values[key]
                                for key in role.discount_curves},
            "index_curves": {key: role.selector.objects["IndexForwardingCurves"].values[key]
                             for key in role.index_curves},
            "fx_spots": dict(role.fx_spots),
            "fx_volatilities": {pair: {
                "source": "pinned_Exposure_EURUSD_ATM_BlackVarianceCurve",
                "curve_id": vol.curve_id,
                "pillar_count": len(vol.pillars),
                "max_quote_residual": max(abs(p.residual) for p in vol.pillars),
            } for pair, vol in role.fx_volatilities.items()},
            "missing": role.missing,
        } for name, role in assembly.roles.items()},
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
