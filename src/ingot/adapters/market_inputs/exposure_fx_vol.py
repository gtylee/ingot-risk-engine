"""Source-configured FX ATM and BFRR volatility adapters."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_fx_vol_types import (
    ExposureFxVolSourceError, ExposureFxVolSources,
)


@dataclass(frozen=True, slots=True)
class ExposureFxVolPillar:
    quote_id: str
    tenor: str
    expiry: date
    quoted_vol: float
    repriced_vol: float
    residual: float


@dataclass(frozen=True, slots=True)
class ExposureFxVolClosure:
    asof: date
    pair: str
    curve_id: str
    spot_quote_id: str
    spot: float
    calendar: str
    day_counter: str
    atm_type: str
    delta_type: str
    time_interpolation: str
    time_extrapolation: str
    pillars: tuple[ExposureFxVolPillar, ...]
    source_sha256: tuple[tuple[str, str], ...]
    surface: object
    dimension: str = "ATM"

    def volatility(self, expiry: date) -> float:
        if self.dimension != "ATM":
            raise ValueError("BFRR volatility requires an option strike")
        if expiry < self.asof:
            raise ValueError('FX vol expiry precedes valuation date')
        qdate = ql.Date(expiry.day, expiry.month, expiry.year)
        return float(self.surface.blackVol(qdate, 0.0, True))

    def black_vol(self, expiry: date, strike: float) -> float:
        if expiry < self.asof:
            raise ValueError('FX vol expiry precedes valuation date')
        qdate = ql.Date(expiry.day, expiry.month, expiry.year)
        return float(self.surface.blackVol(qdate, strike, True))

    def time_from_reference(self, expiry: date) -> float:
        if expiry < self.asof:
            raise ValueError('FX vol expiry precedes valuation date')
        qdate = ql.Date.from_date(expiry)
        if hasattr(self.surface, "timeFromReference"):
            return float(self.surface.timeFromReference(qdate))
        day_counter = getattr(self.surface, "day_counter", None)
        if day_counter is None:
            raise ValueError("selected FX volatility has no time basis")
        return float(day_counter.yearFraction(ql.Date.from_date(self.asof), qdate))

    def black_variance(self, expiry: date, strike: float) -> float:
        qdate = ql.Date.from_date(expiry)
        # The raw BFRR surface is strike dependent and deliberately remains a
        # Python implementation.  Convert its actual strike vol to variance
        # for pricing; ATM QuantLib surfaces retain their native variance.
        if self.dimension.casefold() == "smile":
            t = self.time_from_reference(expiry)
            return self.black_vol(expiry, strike) ** 2 * t
        return float(self.surface.blackVariance(qdate, strike, True))




def build_exposure_fx_vol(sources: ExposureFxVolSources, pair: str, *,
                          role_name: str = "pricing",
                          curve_objects: dict[str, ql.YieldTermStructure] | None = None) -> ExposureFxVolClosure:
    """Build one explicitly selected ATM FX surface from actual raw inputs.

    The source selector is resolved from ORE XML and source configuration.
    ATM surfaces use QuantLib's variance curve; configured BFRR smile surfaces
    use the source-bound adapter and the selected FX discount curves.
    """
    from ingot.adapters.ore_market_selection import resolve_market_roles
    from ingot.adapters.market_inputs.exposure_ccs_surface_market import (
        CcsFxSpot, _fx_surface, _market_quotes, _one, _period,
    )
    from ingot.adapters.ore_exposure_source import _parameter, _configured_file

    path = {name: Path(getattr(sources, name)).resolve() for name in
            ("ore", "curveconfig", "todaysmarket", "market")}
    try:
        raw = {name: target.read_bytes() for name, target in path.items()}
        root = ET.fromstring(raw["ore"])
        setup = root.find("./Setup")
        if root.tag != "ORE" or setup is None:
            raise ValueError("ORE Setup required")
        asof = date.fromisoformat(_parameter(setup, "asofDate"))
        case_root = (path["ore"].parent.parent if path["ore"].parent.name == "Input"
                     else path["ore"].parent)
        config_input = Path(_parameter(setup, "inputPath", default="Input"))
        input_dir = (config_input if config_input.is_absolute()
                     else case_root / config_input).resolve()
        for key, parameter in (("curveconfig", "curveConfigFile"),
                               ("todaysmarket", "marketConfigFile"), ("market", "marketDataFile")):
            if _configured_file(input_dir, _parameter(setup, parameter), parameter) != path[key]:
                raise ValueError(f"{key} differs from the configured raw source path")
        selectors = [item for item in root.findall("./Markets/Parameter")
                     if item.get("name") == role_name]
        if len(selectors) != 1 or not (selectors[0].text or "").strip():
            raise ValueError(f"requested ORE market role {role_name!r} is missing or duplicated")
        market_root = ET.fromstring(raw["todaysmarket"])
        configurations = [item for item in market_root.findall("./Configuration")
                          if item.get("id") == selectors[0].text.strip()]
        defaults = [item for item in market_root.findall("./Configuration")
                    if item.get("id") == "default"]
        if len(configurations) != 1 or len(defaults) > 1:
            raise ValueError("selected FX market configuration is missing or duplicated")
        def selected_section(section):
            configured = configurations[0].findtext(f"{section}Id")
            fallback = defaults[0].findtext(f"{section}Id") if defaults else None
            identifier = (configured or fallback or "default").strip()
            candidates = [item for item in market_root.findall(f"./{section}")
                          if item.get("id") == identifier]
            if len(candidates) != 1:
                raise ValueError(f"selected {section} configuration {identifier!r} is missing or duplicated")
            return candidates[0]
        pair = pair.strip().upper()
        if len(pair) != 6 or not pair.isalpha() or pair[:3] == pair[3:]:
            raise ValueError("explicit FX currency pair is required")
        fx_volatilities = {item.get("pair", "").strip().upper(): (item.text or "").strip()
                           for item in selected_section("FxVolatilities").findall("./FxVolatility")}
        fx_spots = {item.get("pair", "").strip().upper(): (item.text or "").strip()
                    for item in selected_section("FxSpots").findall("./FxSpot")}
        surface_ref = fx_volatilities.get(pair)
        spot_ref = fx_spots.get(pair)
        if not surface_ref or not spot_ref:
            raise ValueError("selected FX volatility or spot mapping is absent")
        if spot_ref != f"FX/{pair[:3]}/{pair[3:]}":
            raise ValueError("selected FX spot reference differs from configured pair")
        config = ET.fromstring(raw["curveconfig"])
        parts = surface_ref.split("/")
        if len(parts) != 4 or parts[:3] != ["FXVolatility", pair[:3], pair[3:]]:
            raise ValueError("selected FX volatility reference differs from configured pair")
        nodes = [node for node in config.findall("./FXVolatilities/FXVolatility")
                 if node.findtext("CurveId") == parts[-1]]
        if len(nodes) != 1:
            raise ValueError("selected FX volatility definition is missing or duplicated")
        node = nodes[0]
        tags = [child.tag for child in node]
        allowed = {"CurveId", "CurveDescription", "Dimension", "Expiries", "FXSpotID",
                   "FXForeignCurveID", "FXDomesticCurveID", "Calendar", "DayCounter",
                   "SmileType", "SmileInterpolation", "SmileDelta", "Conventions",
                   "AtmType", "DeltaType", "TimeInterpolation", "TimeWeighting",
                   "ButterflyErrorTolerance", "Report"}
        if len(tags) != len(set(tags)) or set(tags) - allowed:
            raise ValueError("unsupported or duplicate selected FX volatility field")
        dimension = _one(node, "Dimension").strip()
        spot_quote = f"FX/RATE/{pair[:3]}/{pair[3:]}"
        hashes = {name: sha256(data).hexdigest() for name, data in raw.items()}
        if dimension.casefold() == "smile":
            if curve_objects is None:
                raise ValueError("selected BFRR surface requires source-built selected FX discount curves")
            from ingot.adapters.market_inputs.exposure_fx_smile import build_exposure_fx_bfrr_surface
            foreign_ref = _one(node, "FXForeignCurveID")
            domestic_ref = _one(node, "FXDomesticCurveID")
            if foreign_ref not in curve_objects or domestic_ref not in curve_objects:
                raise ValueError("selected BFRR foreign/domestic curves are not source-built")
            surface = build_exposure_fx_bfrr_surface(
                sources, pair, domestic_curve=curve_objects[domestic_ref],
                foreign_curve=curve_objects[foreign_ref],
                domestic_discount_reference=domestic_ref,
                foreign_discount_reference=foreign_ref, role_name=role_name)
            for name, target in path.items():
                if sha256(target.read_bytes()).hexdigest() != hashes[name]:
                    raise ValueError(f"{name} changed during FX BFRR assembly")
            return ExposureFxVolClosure(
                asof, pair, surface_ref.rsplit("/", 1)[-1], spot_quote, surface.spot,
                _one(node, "Calendar", required=False) or f"{pair[:3]},{pair[3:]} joint (implicit)",
                _one(node, "DayCounter", required=False) or "A365 (implicit)",
                _one(node, "AtmType", required=False) or "BFRR",
                _one(node, "DeltaType", required=False) or "BFRR",
                _one(node, "TimeInterpolation", required=False) or "V",
                "source-configured", (), tuple(sorted(hashes.items())), surface, "Smile")
        if dimension.casefold() != "atm":
            raise ValueError(f"unsupported selected FX volatility dimension {dimension!r}")
        spot_value = _market_quotes(path["market"], asof, {spot_quote})[spot_quote]
        selected_spot = CcsFxSpot(spot_ref, pair, spot_quote, spot_value)
        roles = resolve_market_roles(root, path["todaysmarket"])
        role = roles[role_name]
        if (role.objects["FxVolatilities"].values.get(pair) != surface_ref
                or role.objects["FxSpots"].values.get(pair) != spot_ref):
            raise ValueError("selected ATM FX objects differ from resolved market role")
        discount = role.objects["DiscountingCurves"].values
        source_hashes = {"curveConfigFile": hashes["curveconfig"],
                         "marketConfigFile": hashes["todaysmarket"],
                         "marketDataFile": hashes["market"]}
        surface = _fx_surface(
            surface_ref, config, path["market"], asof, source_hashes,
            {spot_ref: selected_spot}, discount[pair[3:]], discount[pair[:3]],
            pair[3:], pair[:3], roles)
        qasof = ql.Date.from_date(asof)
        pillars = []
        for key, vol in zip(surface.quote_keys, surface.quote_values, strict=True):
            tenor = key.split("/")[-2]
            expiry = surface.calendar.advance(qasof, _period(tenor))
            repriced = float(surface.surface.blackVol(expiry, 0.0))
            pillars.append(ExposureFxVolPillar(
                key, tenor, date(expiry.year(), expiry.month(), expiry.dayOfMonth()),
                vol, repriced, repriced - vol))
        if any(abs(p.residual) > 1e-14 for p in pillars):
            raise ValueError("selected ATM FX quote failed independent repricing")
        for name, target in path.items():
            if sha256(target.read_bytes()).hexdigest() != hashes[name]:
                raise ValueError(f"{name} changed during FX volatility assembly")
        return ExposureFxVolClosure(
            asof, pair, surface.curve_id, spot_quote, spot_value,
            (_one(node, "Calendar", required=False) or f"{pair[:3]},{pair[3:]} joint (implicit)"),
            surface.surface.dayCounter().name() + ("" if node.find("DayCounter") is not None else " (implicit)"),
            "AtmDeltaNeutral (default, unused for ATM quotes)",
            "Spot (default, unused for ATM quotes)", "linear total variance", "flat volatility",
            tuple(pillars), tuple(hashes.items()), surface.surface, "ATM",
        )
    except (OSError, ET.ParseError, KeyError, ValueError, RuntimeError, ArithmeticError) as exc:
        raise ExposureFxVolSourceError(str(exc)) from exc
