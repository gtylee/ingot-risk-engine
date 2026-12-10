"""Source ATM swaption curve and ORE strike-spread risk shifts."""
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
from ingot.adapters.risk_inputs.market_risk_swaption_surface import (
    _tenor_length, source_swaption_volatility, swaption_tenor_times,
)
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
    return swaption_tenor_times(asof, dc, tenors)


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
    simulation_strikes: tuple[float, ...]
    simulation_times: tuple[tuple[float, ...], tuple[float, ...]]
    simulation_risk_times: tuple[tuple[float, ...], tuple[float, ...]]
    base_volatilities: tuple[tuple[float, ...], ...]
    simulation_volatilities: tuple[tuple[tuple[float, ...], ...], ...]
    smile_expiries: tuple[str, ...]
    smile_terms: tuple[str, ...]
    smile_strikes: tuple[float, ...]
    smile_vol_spreads: tuple[tuple[tuple[float, ...], ...], ...]
    shifts: tuple[ResolvedShift, ...]
    shift_times: tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]
    shift_strikes: tuple[float, ...]
    base_nodes: Mapping[RiskFactorKey, float]
    native_shift_size_available: bool
    flat_extrapolation: bool

    def volatility(self, expiry: ql.Date, term: ql.Period, strike_spread: float,
                   nodes: Mapping[RiskFactorKey, float]) -> float:
        """Rebuild the native simulated vol grid and interpolate the trade point."""
        expiry_time = float(self.source_surface.timeFromReference(expiry))
        term_time = _tenor_length(term)
        scenario_exp_times, term_times = self.simulation_times
        scenario_risk_exp_times, scenario_risk_term_times = self.simulation_risk_times
        asof, dc = self.source_surface.referenceDate(), self.source_surface.dayCounter()
        exp_times = tuple(dc.yearFraction(asof, self.source_surface.optionDateFromTenor(_period(expiry)))
                          for expiry in self.simulation_expiries)
        strikes = self.simulation_strikes

        def interpolate_grid(grid):
            at_strikes = []
            for strike_index in range(len(strikes)):
                at_expiries = [float(np.interp(term_time, term_times,
                    [grid[e][t][strike_index] for t in range(len(term_times))]))
                    for e in range(len(exp_times))]
                at_strikes.append(float(np.interp(expiry_time, exp_times, at_expiries)))
            return float(np.interp(strike_spread, strikes, at_strikes))

        base_vol = interpolate_grid(self.simulation_volatilities)
        vol = base_vol
        et, tt, _ = self.shift_times
        for n, shift in enumerate(self.shifts):
            diff = nodes[shift.key] - self.base_nodes[shift.key]
            if diff == 0:
                continue
            strike_count, term_count = len(self.shift_strikes), len(tt)
            i, rem = divmod(n, term_count * strike_count)
            j, k = divmod(rem, strike_count)
            bump_ratio = diff / self.base_nodes[shift.key] if shift.kind == "relative" else None
            bumped_grid = []
            for e, etime in enumerate(scenario_exp_times):
                ew = float(np.interp(scenario_risk_exp_times[e], et,
                    [float(axis_index == i) for axis_index in range(len(et))]))
                row = []
                for t, ttime in enumerate(term_times):
                    tw = float(np.interp(scenario_risk_term_times[t], tt,
                        [float(axis_index == j) for axis_index in range(len(tt))]))
                    strike_row = list(self.simulation_volatilities[e][t])
                    sim_strike_index = strikes.index(self.shift_strikes[k])
                    original = strike_row[sim_strike_index]
                    strike_row[sim_strike_index] += (ew * tw * diff if shift.kind == "absolute"
                        else ew * tw * original * bump_ratio)
                    row.append(tuple(strike_row))
                bumped_grid.append(tuple(row))
            # Interpolate the changed data after applying the shift at each
            # simulation expiry/term/strike node, matching ORE's scenario
            # market reconstruction order.
            vol += interpolate_grid(tuple(bumped_grid)) - base_vol
        if not isfinite(vol) or vol <= 0:
            raise UnsupportedSensitivityError("invalid bumped swaption volatility matrix")
        return float(vol)

    def source_volatility(self, expiry: ql.Date, term: ql.Period, strike_spread: float) -> float:
        """Interpolate ATM quote surface plus raw ORE smile vol-spread quotes."""
        return source_swaption_volatility(self.source_surface, self.smile_expiries, self.smile_terms,
            self.smile_strikes, self.smile_vol_spreads, expiry, term, strike_spread)


def _tenor_grid(node, name):
    found = node.findall(name)
    if len(found) != 1 or found[0].attrib:
        raise UnsupportedSensitivityError(f"swaption smile requires one {name} grid")
    values = tuple(value.strip() for value in (found[0].text or "").split(",") if value.strip())
    if not values or len(set(values)) != len(values):
        raise UnsupportedSensitivityError(f"invalid swaption {name} grid")
    return values


def _raw_smile_quotes(path, asof, currency, expiries, terms, strikes):
    prefix = f"SWAPTION/RATE_NVOL/{currency}/"
    selected, values = {}, {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise UnsupportedSensitivityError("swaption raw smile source is unavailable") from exc
    for line in lines:
        fields = line.partition("#")[0].split()
        if len(fields) != 3 or not fields[1].startswith(prefix):
            continue
        parts = fields[1][len(prefix):].split("/")
        if len(parts) != 4 or parts[2] != "Smile":
            continue
        expiry, term, _, raw_spread = parts
        if expiry not in expiries or term not in terms:
            continue
        try:
            spread, value = float(raw_spread), float(fields[2])
        except ValueError as exc:
            raise UnsupportedSensitivityError("invalid raw swaption smile quote") from exc
        if spread not in strikes:
            raise UnsupportedSensitivityError("raw swaption smile quote is outside configured strike spreads")
        if fields[0] != asof.strftime("%Y%m%d") or (expiry, term, spread) in values:
            raise UnsupportedSensitivityError("duplicate or wrong-date raw swaption smile quote")
        if not isfinite(value) or value < 0:
            raise UnsupportedSensitivityError("invalid raw swaption smile quote value")
        values[expiry, term, spread] = value
        selected[fields[1]] = value
    return values, tuple(sorted(selected))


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
    config_row = next(row for row in config.findall("./SwaptionVolatilities/SwaptionVolatility")
                      if row.findtext("CurveId") == ref.rsplit("/", 1)[-1])
    dimension = (config_row.findtext("Dimension") or "ATM").strip().casefold()
    if dimension not in {"atm", "smile"}:
        raise UnsupportedSensitivityError("only ATM-based swaption smile surfaces are supported")
    # The native MarketRisk source has a Smile-configured cube with no raw
    # non-ATM market quotes. ORE therefore fills the spread cube with zero
    # spreads around the raw ATM matrix; construct that same ATM source curve.
    if dimension == "smile":
        if config_row.find("SmileOptionTenors") is None or config_row.find("SmileSwapTenors") is None:
            raise UnsupportedSensitivityError("swaption smile needs configured option and swap tenors")
        config_row.find("Dimension").text = "ATM"
    raw = _swaption_surface(ref, config, request.market_data_file, request.context.asof,
        {"curveConfigFile": hashes[1][1], "marketDataFile": hashes[3][1]})
    surface = raw.surface
    if raw.qualifier != currency or surface.volatilityType() != ql.Normal:
        raise UnsupportedSensitivityError("normal ATM swaption sensitivity needs matching currency")
    smile_expiries, smile_terms, smile_strikes, smile_grid = (), (), (), ()
    smile_quote_keys = ()
    if dimension == "smile":
        smile_expiries = _tenor_grid(config_row, "SmileOptionTenors")
        smile_terms = _tenor_grid(config_row, "SmileSwapTenors")
        raw_spreads = _tenor_grid(config_row, "SmileSpreads")
        try:
            smile_strikes = tuple(sorted(set(float(value) for value in raw_spreads) | {0.0}))
        except ValueError as exc:
            raise UnsupportedSensitivityError("invalid configured swaption smile strike spreads") from exc
        if any(not isfinite(value) for value in smile_strikes):
            raise UnsupportedSensitivityError("non-finite configured swaption smile strike spreads")
        raw_smile_quotes, smile_quote_keys = _raw_smile_quotes(
            request.market_data_file, request.context.asof, currency,
            smile_expiries, smile_terms, smile_strikes)
        rows = []
        for expiry_tenor in smile_expiries:
            option_date = surface.optionDateFromTenor(_period(expiry_tenor))
            row = []
            for term_tenor in smile_terms:
                atm = float(surface.volatility(option_date, _period(term_tenor), 0.0, True))
                spread_values = []
                zero_flags = []
                for strike in smile_strikes:
                    source_value = raw_smile_quotes.get((expiry_tenor, term_tenor, strike))
                    is_zero = source_value is None or abs(source_value) <= 1e-14
                    zero_flags.append(is_zero)
                    spread_values.append(0.0 if is_zero else source_value - atm)
                last_nonzero = 0.0
                found_nonzero = False
                for strike_index in range(len(smile_strikes) - 1, -1, -1):
                    if zero_flags[strike_index] and smile_strikes[strike_index] != 0.0:
                        spread_values[strike_index] = last_nonzero
                    if not zero_flags[strike_index]:
                        last_nonzero = spread_values[strike_index]
                        found_nonzero = True
                if not found_nonzero:
                    spread_values = [0.0] * len(spread_values)
                row.append(tuple(spread_values))
            rows.append(tuple(row))
        smile_grid = tuple(rows)
    flat = config_row.findtext("Extrapolation", "").strip().casefold() == "flat"
    simulation = ET.parse(scope.simulation_file).getroot().find("./Market/SwaptionVolatilities")
    if simulation is None or simulation.findtext("Simulate", "").casefold() not in {"true", "y", "1"}:
        raise UnsupportedSensitivityError("swaption volatility must be actively simulated")
    if set(child.tag for child in simulation) - {
            "Simulate", "ReactionToTimeDecay", "Currencies", "Expiries", "Terms",
            "SimulateATMOnly", "StrikeSpreads"}:
        raise UnsupportedSensitivityError("swaption smile/other simulation controls outside ATM scope")
    currencies = [row.text for row in simulation.findall("./Currencies/Currency")]
    if currency not in currencies or len(set(currencies)) != len(currencies):
        raise UnsupportedSensitivityError("swaption currency missing or duplicated")
    se, st = _grid(simulation, "Expiries"), _grid(simulation, "Terms")
    atm_default = "false" if simulation.findall("./StrikeSpreads") else "true"
    atm_only = (simulation.findtext("SimulateATMOnly", atm_default) or atm_default).strip().casefold()
    if atm_only not in {"true", "false"}:
        raise UnsupportedSensitivityError("invalid swaption SimulateATMOnly flag")
    spread_rows = [n for n in simulation.findall("./StrikeSpreads") if n.get("ccy") == currency]
    if atm_only == "true" and not spread_rows:
        simulation_spreads = (0.0,)
    else:
        if (len(spread_rows) != 1
                or set(n.get("ccy") for n in simulation.findall("./StrikeSpreads")) != {currency}
                or spread_rows[0].attrib != {"ccy": currency}):
            raise UnsupportedSensitivityError("swaption strike-spread simulation grid is missing or ambiguous")
        simulation_spreads = tuple(float(value) for value in (spread_rows[0].text or "").split(","))
    if (not simulation_spreads or any(not isfinite(v) for v in simulation_spreads)
            or tuple(sorted(set(simulation_spreads))) != simulation_spreads):
        raise UnsupportedSensitivityError("invalid swaption simulation strike-spread grid")
    risk = ET.parse(scope.sensitivity_file).getroot()
    if risk.findtext("UseSpreadedTermStructures", "false").strip().casefold() not in {"false", "n", "0"}:
        raise UnsupportedSensitivityError("spreaded swaption volatility outside scope")
    rows = [row for row in risk.findall("./SwaptionVolatilities/SwaptionVolatility")
            if row.get("ccy") == currency]
    required_tags = {"ShiftType", "ShiftSize", "ShiftExpiries", "ShiftStrikes", "ShiftTerms"}
    if len(rows) != 1 or frozenset(child.tag for child in rows[0]) not in {
            frozenset(required_tags), frozenset(required_tags | {"ShiftScheme"})}:
        raise UnsupportedSensitivityError("missing or unsupported swaption shift source")
    row = rows[0]
    raw_strikes = (row.findtext("ShiftStrikes") or "").strip()
    strikes = tuple(float(value) for value in raw_strikes.split(",")) if raw_strikes else (0.0,)
    if (not strikes or any(not isfinite(v) for v in strikes)
            or tuple(sorted(set(strikes))) != strikes):
        raise UnsupportedSensitivityError("invalid swaption shift strike-spread grid")
    if not set(strikes) <= set(simulation_spreads):
        raise UnsupportedSensitivityError("swaption risk strike-spread grid is outside simulation surface")
    kind = _typed_value(row, "ShiftType", template)
    scheme = _typed_value(row, "ShiftScheme", template) if row.find("ShiftScheme") is not None else "forward"
    size = float(_typed_value(row, "ShiftSize", template))
    if kind not in {"absolute", "relative"} or scheme not in {"forward", "central", "backward"} or not isfinite(size) or size <= 0:
        raise UnsupportedSensitivityError("invalid source swaption risk shift")
    e, t = _grid(row, "ShiftExpiries"), _grid(row, "ShiftTerms")
    asof, dc = surface.referenceDate(), surface.dayCounter()
    sim_times = (
        tuple(float(surface.timeFromReference(surface.optionDateFromTenor(_period(tenor)))) for tenor in se),
        tuple(_tenor_length(_period(tenor)) for tenor in st),
    )
    sim_risk_times = _times(asof, dc, se), _times(asof, dc, st)
    shift_times = _times(asof, dc, e), _times(asof, dc, t), tuple(strikes)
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
    simulation_vols = tuple(tuple(tuple(source_swaption_volatility(surface, smile_expiries, smile_terms,
        smile_strikes, smile_grid, sim_surface.optionDateFromTenor(_period(expiry)), _period(term), strike)
        for strike in simulation_spreads) for term in st) for expiry in se)
    shifts, nodes = [], {}
    for i, expiry in enumerate(e):
        for j, term in enumerate(t):
            for k, strike in enumerate(strikes):
                strike_label = "ATM" if strike == 0 else format(strike, ".12g")
                key = RiskFactorKey("SWAPTION_VOLATILITY", currency, {
                    "expiry": expiry, "term": term, "strike": strike_label})
                index = (i * len(t) + j) * len(strikes) + k
                shifts.append(ResolvedShift(key, OREFactorLabel("SwaptionVolatility", currency, index),
                    BuiltNodeKey(f"swaption-volatility/{ref}/{expiry}/{term}/{strike_label}"),
                    "SwaptionVolatilities", "normal_volatility", "decimal", None,
                    "rate", size, kind, scheme))
                option_date = sim_surface.optionDateFromTenor(_period(expiry))
                nodes[key] = source_swaption_volatility(surface, smile_expiries, smile_terms, smile_strikes,
                    smile_grid, option_date, _period(term), strike)
    if any(sha256(Path(path).read_bytes()).hexdigest() != digest for path, digest in hashes):
        raise UnsupportedSensitivityError("swaption volatility source changed during assembly")
    available = all(set(a) <= set(b) for a, b in zip(shift_times, sim_risk_times))
    # The raw source contains ATM quote keys only. Missing ORE smile quote
    # cells have zero spread; repeat the configured ATM matrix along the
    # simulation strike-spread axis.
    return SwaptionRiskVolatility(currency, ref, tuple(raw.quote_keys) + tuple(smile_quote_keys), hashes,
        surface, se, st, simulation_spreads, sim_times, sim_risk_times, base, simulation_vols,
        smile_expiries, smile_terms, smile_strikes, smile_grid, tuple(shifts), shift_times, strikes,
        MappingProxyType(nodes), available, flat)
