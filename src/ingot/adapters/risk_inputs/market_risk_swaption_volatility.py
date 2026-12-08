"""Source ATM swaption matrix and two-dimensional ORE risk shifts."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import _period, _swaption_surface
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


def _grid(row, name):
    if len(row.findall(name)) != 1 or row.find(name).attrib:
        raise UnsupportedSensitivityError(f"ambiguous {name} grid")
    values = tuple(t.strip() for t in row.findtext(name, "").split(","))
    if not values or not all(values) or len(set(values)) != len(values):
        raise UnsupportedSensitivityError(f"missing or repeated {name} grid")
    return values


def _typed_value(row, name, template):
    items = row.findall(name)
    chosen = [item for item in items if item.get("key") == template] or [
        item for item in items if item.get("key") is None]
    keys = [item.get("key") for item in items]
    if (len(keys) != len(set(keys)) or any(set(item.attrib) - {"key"} for item in items)
            or len(chosen) != 1 or not chosen[0].text):
        raise UnsupportedSensitivityError(f"ambiguous swaption risk {name}")
    return chosen[0].text.strip().casefold()


def _times(asof, dc, tenors):
    result = tuple(dc.yearFraction(asof, asof + _period(t)) for t in tenors)
    if result[0] <= 0 or any(b <= a for a, b in zip(result, result[1:])):
        raise UnsupportedSensitivityError("swaption matrix tenors must increase")
    return result


@dataclass(frozen=True, slots=True)
class SwaptionRiskVolatility:
    """ATM volatility on simulation dates, with source configured rectangular risk hats."""

    currency: str
    source_reference: str
    source_quote_keys: tuple[str, ...]
    source_sha256: tuple[tuple[str, str], ...]
    source_surface: ql.SwaptionVolatilityMatrix
    simulation_expiries: tuple[str, ...]
    simulation_terms: tuple[str, ...]
    simulation_times: tuple[tuple[float, ...], tuple[float, ...]]
    base_volatilities: tuple[tuple[float, ...], ...]
    shifts: tuple[ResolvedShift, ...]
    shift_times: tuple[tuple[float, ...], tuple[float, ...]]
    base_nodes: Mapping[RiskFactorKey, float]
    native_shift_size_available: bool
    flat_extrapolation: bool

    def matrix(self, nodes: Mapping[RiskFactorKey, float]):
        """Apply shifts to the sampled matrix before bilinear volatility interpolation."""
        base = np.asarray(self.base_volatilities)
        vol = base.copy()
        et, tt = self.shift_times
        for n, shift in enumerate(self.shifts):
            diff = nodes[shift.key] - self.base_nodes[shift.key]
            if diff == 0:
                continue
            j, k = divmod(n, len(tt))
            ew = np.interp(self.simulation_times[0], et, [float(i == j) for i in range(len(et))])
            tw = np.interp(self.simulation_times[1], tt, [float(i == k) for i in range(len(tt))])
            weights = np.outer(ew, tw)
            vol += weights * diff if shift.kind == "absolute" else weights * base * (
                diff / self.base_nodes[shift.key])
        if not np.all(np.isfinite(vol)) or np.any(vol <= 0):
            raise UnsupportedSensitivityError("invalid bumped swaption volatility matrix")
        src = self.source_surface
        handles = [[ql.QuoteHandle(ql.SimpleQuote(float(v))) for v in row] for row in vol]
        surface = ql.SwaptionVolatilityMatrix(
            src.referenceDate(), src.calendar(), src.businessDayConvention(),
            [_period(t) for t in self.simulation_expiries], [_period(t) for t in self.simulation_terms],
            handles, src.dayCounter(), self.flat_extrapolation, ql.Normal)
        surface.enableExtrapolation()
        return surface


def build_market_risk_swaption_volatility(scope, currency: str, template: str) -> SwaptionRiskVolatility:
    """Read normal ATM source and simulation matrix, preserving distinct risk grids."""
    request = scope.request
    paths = (scope.entrypoint, request.curve_config_file, request.market_config_file,
             request.market_data_file, scope.simulation_file, scope.sensitivity_file)
    hashes = tuple((str(path), sha256(path.read_bytes()).hexdigest()) for path in paths)
    roles = resolve_market_roles(ET.parse(scope.entrypoint).getroot(), request.market_config_file)
    refs = roles.get("sensitivity", roles["pricing"]).objects["SwaptionVolatilities"].values
    ref = refs.get(currency)
    if (not ref or ref.split("/")[:2] != ["SwaptionVolatility", currency]
            or roles["pricing"].objects["SwaptionVolatilities"].values.get(currency) != ref):
        raise UnsupportedSensitivityError("missing or different pricing/sensitivity swaption surface")
    config = ET.parse(request.curve_config_file).getroot()
    raw = _swaption_surface(ref, config, request.market_data_file, request.context.asof,
        {"curveConfigFile": hashes[1][1], "marketDataFile": hashes[3][1]})
    surface = raw.surface
    if raw.qualifier != currency or surface.volatilityType() != ql.Normal:
        raise UnsupportedSensitivityError("normal ATM swaption sensitivity needs matching currency")
    config_row = next(row for row in config.findall("./SwaptionVolatilities/SwaptionVolatility")
                      if row.findtext("CurveId") == raw.curve_id)
    flat = config_row.findtext("Extrapolation", "").strip().casefold() == "flat"
    simulation = ET.parse(scope.simulation_file).getroot().find("./Market/SwaptionVolatilities")
    if simulation is None or simulation.findtext("Simulate", "").casefold() not in {"true", "y", "1"}:
        raise UnsupportedSensitivityError("swaption volatility must be actively simulated")
    if set(child.tag for child in simulation) - {
            "Simulate", "ReactionToTimeDecay", "Currencies", "Expiries", "Terms"}:
        raise UnsupportedSensitivityError("swaption smile/other simulation controls outside ATM scope")
    currencies = [row.text for row in simulation.findall("./Currencies/Currency")]
    if currency not in currencies or len(set(currencies)) != len(currencies):
        raise UnsupportedSensitivityError("swaption currency missing or duplicated")
    se, st = _grid(simulation, "Expiries"), _grid(simulation, "Terms")
    risk = ET.parse(scope.sensitivity_file).getroot()
    if risk.findtext("UseSpreadedTermStructures", "false").strip().casefold() not in {"false", "n", "0"}:
        raise UnsupportedSensitivityError("spreaded swaption volatility outside scope")
    rows = [row for row in risk.findall("./SwaptionVolatilities/SwaptionVolatility")
            if row.get("ccy") == currency]
    if len(rows) != 1 or set(child.tag for child in rows[0]) != {
            "ShiftType", "ShiftSize", "ShiftScheme", "ShiftExpiries", "ShiftStrikes", "ShiftTerms"}:
        raise UnsupportedSensitivityError("missing or unsupported swaption shift source")
    row = rows[0]
    if (row.findtext("ShiftStrikes") or "").strip():
        raise UnsupportedSensitivityError("only ATM swaption shifts supported")
    kind, scheme = (_typed_value(row, name, template) for name in ("ShiftType", "ShiftScheme"))
    size = float(_typed_value(row, "ShiftSize", template))
    if kind not in {"absolute", "relative"} or scheme not in {"forward", "central", "backward"} or not isfinite(size) or size <= 0:
        raise UnsupportedSensitivityError("invalid source swaption risk shift")
    e, t = _grid(row, "ShiftExpiries"), _grid(row, "ShiftTerms")
    asof, dc = surface.referenceDate(), surface.dayCounter()
    sim_times = _times(asof, dc, se), _times(asof, dc, st)
    shift_times = _times(asof, dc, e), _times(asof, dc, t)
    # ORE samples the selected source matrix by option/swap tenor, not
    # by its raw unadjusted risk-hat clock (distinct time grids).
    base = tuple(tuple(float(surface.volatility(surface.optionDateFromTenor(_period(expiry)), _period(term), 0.0, True))
                       for term in st) for expiry in se)
    if any(not isfinite(v) or v <= 0.0 for row in base for v in row):
        raise UnsupportedSensitivityError("source swaption volatility matrix must be finite and positive")
    handles = [[ql.QuoteHandle(ql.SimpleQuote(v)) for v in row] for row in base]
    sim_surface = ql.SwaptionVolatilityMatrix(asof, surface.calendar(), surface.businessDayConvention(),
        [_period(v) for v in se], [_period(v) for v in st], handles, dc, flat, ql.Normal)
    sim_surface.enableExtrapolation()
    shifts, nodes = [], {}
    for i, expiry in enumerate(e):
        for j, term in enumerate(t):
            key = RiskFactorKey("SWAPTION_VOLATILITY", currency, {"expiry": expiry, "term": term, "strike": "ATM"})
            shifts.append(ResolvedShift(key, OREFactorLabel("SwaptionVolatility", currency, i * len(t) + j),
                BuiltNodeKey(f"swaption-volatility/{ref}/{expiry}/{term}/ATM"), "SwaptionVolatilities",
                "normal_volatility", "decimal", None, "rate", size, kind, scheme))
            nodes[key] = float(sim_surface.volatility(sim_surface.optionDateFromTenor(_period(expiry)), _period(term), 0.0, True))
    if any(sha256(Path(path).read_bytes()).hexdigest() != digest for path, digest in hashes):
        raise UnsupportedSensitivityError("swaption volatility source changed during assembly")
    available = all(set(a) <= set(b) for a, b in zip(shift_times, sim_times))
    return SwaptionRiskVolatility(currency, ref, raw.quote_keys, hashes, surface, se, st,
        sim_times, base, tuple(shifts), shift_times, MappingProxyType(nodes), available, flat)
