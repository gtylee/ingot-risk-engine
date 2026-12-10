"""Source-configured FX ATM surface and BFRR delta-smile quote adapters.

The ATM surface builder supports configured ATM tenors. The smile builder
resolves one ORE ATM/RR/BF expiry and delta into explicit strike nodes; it
does not claim full ORE cubic surface interpolation parity.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql


class ExposureFxVolSourceError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ExposureFxVolSources:
    ore: Path
    curveconfig: Path
    todaysmarket: Path
    market: Path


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
    surface: ql.BlackVarianceCurve

    def volatility(self, expiry: date) -> float:
        if expiry < self.asof:
            raise ValueError('FX vol expiry precedes valuation date')
        qdate = ql.Date(expiry.day, expiry.month, expiry.year)
        return float(self.surface.blackVol(qdate, 0.0, True))




def build_exposure_fx_vol(sources: ExposureFxVolSources, pair: str, *,
                          role_name: str = "pricing") -> ExposureFxVolClosure:
    """Build one explicitly selected ATM FX surface from actual raw inputs.

    The source selector is resolved from ORE XML, not filenames or stored
    fixture digests. Only the verified ATM BlackVarianceCurve convention
    is supported here; smile/delta-surface variants fail closed.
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
        roles = resolve_market_roles(root, path["todaysmarket"])
        role = roles[role_name]
        pair = pair.strip().upper()
        if len(pair) != 6 or not pair.isalpha() or pair[:3] == pair[3:]:
            raise ValueError("explicit FX currency pair is required")
        surface_ref = role.objects["FxVolatilities"].values.get(pair)
        spot_ref = role.objects["FxSpots"].values.get(pair)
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
                   "FXForeignCurveID", "FXDomesticCurveID", "Calendar", "DayCounter"}
        if len(tags) != len(set(tags)) or set(tags) - allowed:
            raise ValueError("unsupported or duplicate selected FX volatility field")
        if _one(node, "Dimension").casefold() != "atm":
            raise ValueError("selected FX volatility must be ATM")
        spot_quote = f"FX/RATE/{pair[:3]}/{pair[3:]}"
        spot_value = _market_quotes(path["market"], asof, {spot_quote})[spot_quote]
        selected_spot = CcsFxSpot(spot_ref, pair, spot_quote, spot_value)
        discount = role.objects["DiscountingCurves"].values
        hashes = {name: sha256(data).hexdigest() for name, data in raw.items()}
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
            tuple(pillars), tuple(hashes.items()), surface.surface,
        )
    except (OSError, ET.ParseError, KeyError, ValueError, RuntimeError, ArithmeticError) as exc:
        raise ExposureFxVolSourceError(str(exc)) from exc
