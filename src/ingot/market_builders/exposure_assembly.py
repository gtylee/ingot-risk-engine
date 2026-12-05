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

from ingot.adapters.ore_market_selection import ResolvedMarketRole, resolve_market_roles
from .exposure_usd import ExposureUsdSources, build_exposure_usd_closure
from .exposure_usd_in_eur import ExposureUsdInEurSources, build_exposure_usd_in_eur_closure


class ExposureMarketAssemblyError(ValueError):
    """A raw entrypoint cannot be represented by the pinned Exposure market stage."""


@dataclass(frozen=True)
class ExposureRoleMarket:
    selector: ResolvedMarketRole
    discount_curves: Mapping[str, ql.YieldTermStructure]
    index_curves: Mapping[str, ql.YieldTermStructure]
    fx_spots: Mapping[str, float]
    missing: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("discount_curves", "index_curves", "fx_spots"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))


@dataclass(frozen=True)
class ExposureMarketAssembly:
    entrypoint: Path
    asof: date
    roles: Mapping[str, ExposureRoleMarket]
    source_sha256: Mapping[str, str]
    curve_quote_key_sha256: Mapping[str, str]
    product_types: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("roles", "source_sha256", "curve_quote_key_sha256"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))


def _parameter(parent: ET.Element, name: str) -> str:
    found = parent.findall(f"./Parameter[@name='{name}']")
    if len(found) != 1 or not (found[0].text or "").strip():
        raise ExposureMarketAssemblyError(f"Setup {name} is missing or ambiguous")
    return found[0].text.strip()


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
        currencies.update((node.text or "").strip().upper() for node in trade.iter("Currency") if (node.text or "").strip())
        indexes.update((node.text or "").strip() for node in trade.iter("Index") if (node.text or "").strip())
        bought = (trade.findtext("./FxForwardData/BoughtCurrency") or trade.findtext("./FxOptionData/BoughtCurrency") or "").strip().upper()
        sold = (trade.findtext("./FxForwardData/SoldCurrency") or trade.findtext("./FxOptionData/SoldCurrency") or "").strip().upper()
        if kind in {"FxForward", "FxOption"}:
            if len(bought) != 3 or len(sold) != 3 or bought == sold:
                raise ExposureMarketAssemblyError(f"{kind} has invalid currency pair")
            currencies.update((bought, sold))
            pairs.add(bought + sold)
    if not kinds:
        raise ExposureMarketAssemblyError("Portfolio has no trades")
    return currencies, indexes, pairs, kinds


def assemble_exposure_market(ore_xml: Path) -> ExposureMarketAssembly:
    """Build supported source curves, then bind required objects per ORE role.

    Missing objects are returned as diagnostics. This function does not price,
    simulate, activate analytics or write any ORE report.
    """
    entrypoint = Path(ore_xml).resolve()
    root = ET.fromstring(entrypoint.read_bytes())
    if root.tag != "ORE":
        raise ExposureMarketAssemblyError("ORE root is required")
    setup = root.find("Setup")
    if setup is None:
        raise ExposureMarketAssemblyError("Setup is required")
    asof = date.fromisoformat(_parameter(setup, "asofDate"))
    input_dir = entrypoint.parent
    paths = {name: (input_dir / _parameter(setup, name)).resolve() for name in
             ("curveConfigFile", "conventionsFile", "marketDataFile", "marketConfigFile", "portfolioFile")}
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
    spots = {"FX/EUR/USD": cross.spot_eur_usd}
    role_markets = {}
    for role_name, selected in roles.items():
        bound_discount = {}
        bound_index = {}
        bound_spot = {}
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
        if role_name == "pricing":
            if "FxOption" in kinds:
                for pair in sorted(required_pairs):
                    ref = selected.objects["FxVolatilities"].values.get(pair)
                    missing.append(f"pricing:FxVolatilities:{pair}:{ref or 'unmapped'}")
            if "CapFloor" in kinds:
                for currency in sorted(required_currencies):
                    ref = selected.objects["CapFloorVolatilities"].values.get(currency)
                    missing.append(f"pricing:CapFloorVolatilities:{currency}:{ref or 'unmapped'}")
        role_markets[role_name] = ExposureRoleMarket(selected, bound_discount, bound_index,
                                                    bound_spot, tuple(missing))
    digests = {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    digests["oreXml"] = sha256(entrypoint.read_bytes()).hexdigest()
    return ExposureMarketAssembly(entrypoint, asof, role_markets, digests,
                                  {"USD-IN-EUR": cross.quote_key_sha256,
                                   "USD1D/USD3M": usd.quote_key_sha256}, tuple(sorted(kinds)))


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
        "roles": {name: {
            "requested_selector": role.selector.requested_configuration,
            "selected_configuration": role.selector.selected_configuration,
            "discount_curves": {key: role.selector.objects["DiscountingCurves"].values[key]
                                for key in role.discount_curves},
            "index_curves": {key: role.selector.objects["IndexForwardingCurves"].values[key]
                             for key in role.index_curves},
            "fx_spots": dict(role.fx_spots),
            "missing": role.missing,
        } for name, role in assembly.roles.items()},
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
