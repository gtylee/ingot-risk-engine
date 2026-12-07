"""Resolve ORE Simulation/Market yield-curve sampling configuration."""
from __future__ import annotations

from hashlib import sha256
from xml.etree import ElementTree as ET

from ingot.errors import UnsupportedInputError
from ingot.market_builders.scenario_curve_grid import ScenarioCurveGrid


def resolve_ore_exposure_sim_market_grid(
    source: bytes, *, expected_sha256: str,
) -> ScenarioCurveGrid:
    """Resolve the source's default ScenarioSimMarket curve recipe.

    ORE's pinned parser maps legacy boolean Extrapolation values to FlatFwd.
    Curve-specific tenor blocks are left unsupported here; callers must use
    the one default recipe selected for every curve by this path adapter.
    """
    digest = sha256(source).hexdigest()
    if digest != expected_sha256:
        raise UnsupportedInputError("ScenarioSimMarket grid source changed before curve sampling")
    try:
        root = ET.fromstring(source)
    except ET.ParseError as exc:
        raise UnsupportedInputError("simulation market grid XML is invalid") from exc
    market = root.find("./Market")
    block = None if market is None else market.find("./YieldCurves")
    configurations = () if block is None else tuple(block.findall("./Configuration"))
    if (block is None or len(configurations) != 1 or len(tuple(block)) != 1
            or configurations[0].attrib.get("curve")
            or set(configurations[0].attrib) - {"curve"}):
        raise UnsupportedInputError(
            "CCS simulation curve grid requires one default YieldCurves Configuration")
    config = configurations[0]
    if {child.tag for child in config} != {"Tenors", "Interpolation", "Extrapolation"}:
        raise UnsupportedInputError("simulation curve grid has unsupported configuration fields")
    if any(len(config.findall(f"./{name}")) != 1
           for name in ("Tenors", "Interpolation", "Extrapolation")):
        raise UnsupportedInputError("simulation curve grid configuration is incomplete or duplicated")
    tokens = tuple(token.strip().upper() for token in
                   (config.findtext("./Tenors") or "").split(",") if token.strip())
    interpolation = (config.findtext("./Interpolation") or "").strip()
    extrapolation = (config.findtext("./Extrapolation") or "").strip()
    if extrapolation.casefold() in {"y", "yes", "true", "1", "n", "no", "false", "0"}:
        extrapolation = "FlatFwd"
    try:
        return ScenarioCurveGrid(tokens, interpolation, extrapolation, digest)
    except (TypeError, ValueError) as exc:
        raise UnsupportedInputError(f"unsupported ScenarioSimMarket curve grid: {exc}") from exc


__all__ = ["resolve_ore_exposure_sim_market_grid"]
