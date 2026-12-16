"""Source ATM FX volatility and the configured sensitivity expiry grid."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import (
    _calendar, _day_counter, _market_quotes, _one, _period,
)
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.risk_inputs.market_risk_rates_fx_scope import MarketRiskRatesFxScope
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class FxRiskVolatility:
    """Configured FX volatility surface and its simulation-grid risk nodes."""

    pair: str
    source_reference: str
    source_quote_keys: tuple[str, ...]
    source_sha256: tuple[tuple[str, str], ...]
    asof: ql.Date
    day_counter: ql.DayCounter
    simulation_expiries: tuple[str, ...]
    simulation_dates: tuple[ql.Date, ...]
    simulation_times: tuple[float, ...]
    base_volatilities: tuple[float, ...]
    shifts: tuple[ResolvedShift, ...]
    shift_times: tuple[float, ...]
    base_nodes: Mapping[RiskFactorKey, float]
    native_shift_size_available: bool
    surface: object | None = None
    dimension: str = "ATM"

    def variance(self, expiry: ql.Date, nodes: Mapping[RiskFactorKey, float],
                 strike: float | None = None) -> float:
        """Apply configured ATM expiry shifts and retain the source strike smile."""
        base = np.asarray(self.base_volatilities)
        vol = base.copy()
        for i, shift in enumerate(self.shifts):
            difference = nodes[shift.key] - self.base_nodes[shift.key]
            if difference == 0:
                continue
            weights = np.interp(self.simulation_times, self.shift_times,
                                [float(i == j) for j in range(len(self.shifts))])
            vol += (weights * difference if shift.kind == "absolute" else
                    weights * base * (difference / self.base_nodes[shift.key]))
        if not np.all(np.isfinite(vol)) or np.any(vol <= 0):
            raise UnsupportedSensitivityError("FX volatility scenario must be finite and positive")
        # ORE's MoneynessForward surface is flat in moneyness for an ATM
        # source with a single strike shift. Its time slice is exactly a
        # linear-total-variance curve with flat volatility extrapolation.
        surface = ql.BlackVarianceCurve(self.asof, list(self.simulation_dates),
                                       list(vol), self.day_counter, False)
        surface.enableExtrapolation()
        atm_variance = float(surface.blackVariance(expiry, 0.0))
        if self.dimension.casefold() != "smile":
            return atm_variance
        if self.surface is None or strike is None or not isfinite(strike) or strike <= 0:
            raise UnsupportedSensitivityError("BFRR FX option risk requires an explicit positive strike")
        t = self.day_counter.yearFraction(self.asof, expiry)
        if t <= 0:
            return 0.0
        base_curve = ql.BlackVarianceCurve(self.asof, list(self.simulation_dates),
                                            list(self.base_volatilities), self.day_counter, False)
        base_curve.enableExtrapolation()
        base_atm_variance = float(base_curve.blackVariance(expiry, 0.0))
        base_atm = (base_atm_variance / t) ** 0.5
        scenario_atm = (atm_variance / t) ** 0.5
        strike_vol = float(self.surface.black_vol(expiry.to_date(), strike))
        shifted = strike_vol + scenario_atm - base_atm
        if not isfinite(shifted) or shifted <= 0:
            raise UnsupportedSensitivityError("FX smile scenario volatility must be finite and positive")
        return shifted * shifted * t


def _csv(value: str, label: str) -> tuple[str, ...]:
    result = tuple(x.strip() for x in value.split(",") if x.strip())
    if not result or len(result) != len(set(result)):
        raise UnsupportedSensitivityError(f"invalid or duplicate {label}")
    return result


def _selected_vol_source(entrypoint, request, node_pair, *, shifts=(), ordinary_atm=False):
    root = ET.parse(entrypoint).getroot()
    selected = resolve_market_roles(root, request.market_config_file)
    role = selected["pricing"] if ordinary_atm else selected.get("sensitivity", selected["pricing"])
    mapping = role.objects["FxVolatilities"].values
    inverse = node_pair[3:] + node_pair[:3]
    pairs = [key for key in (node_pair, inverse) if key in mapping]
    if len(pairs) != 1:
        raise UnsupportedSensitivityError("need exactly one selected direct or inverse FX volatility source")
    key = pairs[0]
    ref = mapping[key]
    if selected["pricing"].objects["FxVolatilities"].values.get(key) != ref:
        raise UnsupportedSensitivityError("risk and pricing FX volatility selectors differ")
    parts = ref.split("/")
    if len(parts) != 4 or parts[:3] != ["FXVolatility", key[:3], key[3:]]:
        raise UnsupportedSensitivityError("configured FX volatility reference disagrees with its pair")
    config = ET.parse(request.curve_config_file).getroot()
    rows = [row for row in config.findall("./FXVolatilities/FXVolatility")
            if row.findtext("CurveId") == parts[-1]]
    if len(rows) != 1:
        raise UnsupportedSensitivityError("selected FX volatility configuration missing or ambiguous")
    row = rows[0]
    allowed = {"CurveId", "CurveDescription", "Dimension", "Expiries", "FXSpotID",
               "FXForeignCurveID", "FXDomesticCurveID", "Calendar", "DayCounter",
               "SmileType", "SmileInterpolation", "SmileDelta", "Conventions",
               "AtmType", "DeltaType", "TimeInterpolation", "TimeWeighting",
               "ButterflyErrorTolerance", "Report"}
    tags = tuple(n.tag for n in row)
    dimension = _one(row, "Dimension").casefold()
    if len(tags) != len(set(tags)) or set(tags) - allowed or dimension not in {"atm", "smile"}:
        raise UnsupportedSensitivityError("only explicit source ATM or BFRR FX surfaces are supported")
    if ordinary_atm and (key != node_pair or dimension != "atm"):
        raise UnsupportedSensitivityError("ordinary FX options require a direct configured ATM volatility surface")
    smile_fields = {"SmileType", "SmileInterpolation", "SmileDelta", "AtmType", "DeltaType",
                    "TimeInterpolation", "TimeWeighting", "ButterflyErrorTolerance"}
    if dimension == "smile" and not (set(tags) & smile_fields):
        # ORE's default Smile configuration is 25-delta Vanna-Volga. Treating
        # it as ATM silently changes the risk input; until this source form is
        # built from raw BFRR quotes, fail closed.
        raise UnsupportedSensitivityError(
            "ORE Dimension=Smile defaults to 25-delta Vanna-Volga; "
            "raw BFRR source support is required"
        )
    if _one(row, "FXSpotID") != role.objects["FxSpots"].values.get(key):
        raise UnsupportedSensitivityError("selected FX volatility spot role disagrees with source")
    smile_surface = None
    if dimension == "smile":
        from ingot.adapters.market_inputs.exposure_fx_vol import build_exposure_fx_vol
        from ingot.adapters.market_inputs.exposure_fx_vol_types import ExposureFxVolSources

        resolved_roles = resolve_market_roles(root, request.market_config_file)
        currencies = {key[:3], key[3:]}
        foreign_ref = _one(row, "FXForeignCurveID")
        domestic_ref = _one(row, "FXDomesticCurveID")
        expected_curves = {key[:3]: domestic_ref, key[3:]: foreign_ref}
        source_roles = [name for name, role in resolved_roles.items()
                        if all(role.objects["DiscountingCurves"].values.get(currency) == reference
                               for currency, reference in expected_curves.items())]
        if not source_roles:
            raise UnsupportedSensitivityError("selected BFRR FX curves are not bound by a source market role")
        from ingot.adapters.risk_inputs.ore_cross_currency_market import build_market_risk_cross_currency_market
        market = build_market_risk_cross_currency_market(
            entrypoint, request, shifts,
            market_role=sorted(source_roles)[0]).market
        curve_refs = resolved_roles[sorted(source_roles)[0]].objects["DiscountingCurves"].values
        curve_objects = {curve_refs[currency]: market.discount_curves[currency]
                         for currency in currencies}
        sources = ExposureFxVolSources(entrypoint, request.curve_config_file,
                                       request.market_config_file, request.market_data_file)
        try:
            smile_surface = build_exposure_fx_vol(sources, key, role_name="pricing",
                                                  curve_objects=curve_objects)
        except (ValueError, RuntimeError, OSError) as exc:
            raise UnsupportedSensitivityError(f"cannot resolve selected BFRR FX surface: {exc}") from exc
    asof = ql.Date.from_date(request.context.asof)
    calendar = _calendar(_one(row, "Calendar", required=False) or f"{key[:3]},{key[3:]}")
    dc = _day_counter(_one(row, "DayCounter", required=False) or "A365")
    tenors = _csv(_one(row, "Expiries"), "source FX expiry")
    pillars = sorted((calendar.advance(asof, _period(tenor)), tenor) for tenor in tenors)
    dates = tuple(day for day, _ in pillars)
    if len(dates) < 2 or len(set(dates)) != len(dates):
        raise UnsupportedSensitivityError("FX volatility source needs distinct increasing expiry dates")
    keys = tuple(f"FX_OPTION/RATE_LNVOL/{key[:3]}/{key[3:]}/{tenor}/ATM" for _, tenor in pillars)
    quotes = _market_quotes(request.market_data_file, request.context.asof, set(keys))
    vols = tuple(quotes[k] for k in keys)
    if any(not isfinite(v) or v <= 0 for v in vols):
        raise UnsupportedSensitivityError("FX ATM source volatility must be positive")
    if smile_surface is None:
        surface = ql.BlackVarianceCurve(asof, list(dates), list(vols), dc, False)
        surface.enableExtrapolation()
        if any(abs(surface.blackVol(day, 0.0) - vol) > 1e-14 for day,vol in zip(dates, vols)):
            raise UnsupportedSensitivityError("source ATM curve failed to reprice its quotes")
        return surface, ref, keys, None
    return smile_surface, ref, keys, smile_surface


def build_market_risk_fx_volatility(scope: MarketRiskRatesFxScope, pair: str, *,
                                    pricing_market=None) -> FxRiskVolatility:
    paths = (scope.entrypoint, scope.request.curve_config_file, scope.request.market_config_file,
             scope.request.market_data_file, scope.simulation_file, scope.sensitivity_file)
    hashes = tuple((str(path), sha256(path.read_bytes()).hexdigest()) for path in paths)
    source, ref, keys, smile_surface = _selected_vol_source(
        scope.entrypoint, scope.request, pair, shifts=scope.sensitivity.shifts)
    simulation = ET.parse(scope.simulation_file).getroot().find("./Market/FxVolatilities")
    if simulation is None or simulation.findtext("Simulate", "").strip().casefold() not in {"true", "y", "1"}:
        raise UnsupportedSensitivityError("FX volatility must be actively simulated by source")
    pairs = tuple((row.text or "").strip() for row in simulation.findall("./CurrencyPairs/CurrencyPair"))
    if pair not in pairs or len(set(pairs)) != len(pairs):
        raise UnsupportedSensitivityError("FX volatility pair absent or repeated in simulation market")
    sim_exp = _csv(_one(simulation, "Expiries"), "simulation FX expiry")
    surface_node = simulation.find("./Surface")
    if surface_node is None and smile_surface is not None:
        raise UnsupportedSensitivityError("BFRR FX risk requires the source moneyness surface")
    if surface_node is not None and tuple(row.tag for row in surface_node) != ("Moneyness",):
        raise UnsupportedSensitivityError("unsupported FX simulation strike grid")
    moneyness = (() if surface_node is None else
                 tuple(float(x) for x in _csv(_one(surface_node, "Moneyness"), "FX moneyness")))
    if (any(not isfinite(x) or x <= 0 for x in moneyness)
            or any(r <= l for l, r in zip(moneyness, moneyness[1:])) or 1.0 not in moneyness):
        if moneyness or smile_surface is not None:
            raise UnsupportedSensitivityError("configured FX moneyness grid must be positive and contain ATM")
    if set(child.tag for child in simulation) - {"Simulate", "ReactionToTimeDecay", "CurrencyPairs", "Expiries", "Surface"}:
        raise UnsupportedSensitivityError("unsupported source FX volatility simulation controls")
    risk = ET.parse(scope.sensitivity_file).getroot()
    if risk.findtext("UseSpreadedTermStructures", "false").strip().casefold() not in {"false", "n", "0"}:
        raise UnsupportedSensitivityError("spreaded FX volatility simulation not supported by this slice")
    entries = [row for row in risk.findall("./FxVolatilities/FxVolatility") if row.get("ccypair") == pair]
    if len(entries) != 1:
        raise UnsupportedSensitivityError("FX vol shift source missing or ambiguous")
    entry = entries[0]
    required_shifts = {"ShiftType", "ShiftSize", "ShiftExpiries", "ShiftStrikes"}
    tags = frozenset(row.tag for row in entry)
    if (any(row.attrib for row in entry) or tags not in
            {frozenset(required_shifts), frozenset(required_shifts | {"ShiftScheme"})}
            or (entry.findtext("ShiftStrikes") or "").strip()):
        raise UnsupportedSensitivityError("only ATM single-strike FX sensitivity supported")
    # A single shift strike applies on all moneyness points, so it is exact
    # to carry only the term slice, despite source's explicit 20 strikes.
    kind = _one(entry, "ShiftType").casefold()
    scheme = (_one(entry, "ShiftScheme").casefold()
              if entry.find("ShiftScheme") is not None else "forward")
    size = float(_one(entry, "ShiftSize"))
    if kind not in {"absolute", "relative"} or scheme not in {"forward", "backward", "central"} or not isfinite(size) or size <= 0:
        raise UnsupportedSensitivityError("invalid configured FX volatility shift")
    expiries = _csv(_one(entry, "ShiftExpiries"), "FX shift expiries")
    asof = (source.referenceDate() if smile_surface is None
            else ql.Date.from_date(smile_surface.asof))
    dc = (source.dayCounter() if smile_surface is None
          else smile_surface.surface.day_counter)
    sim_dates = tuple(asof + _period(tenor) for tenor in sim_exp)
    sim_times = tuple(dc.yearFraction(asof, day) for day in sim_dates)
    shift_dates = tuple(asof + _period(tenor) for tenor in expiries)
    shift_times = tuple(dc.yearFraction(asof, day) for day in shift_dates)
    if (any(b <= a for a,b in zip(sim_times, sim_times[1:])) or sim_times[0] <= 0
            or any(b <= a for a,b in zip(shift_times, shift_times[1:])) or shift_times[0] <= 0):
        raise UnsupportedSensitivityError("FX volatility expiry grids must increase")
    if smile_surface is None:
        base = tuple(float(source.blackVol(day, 0.0)) for day in sim_dates)
    else:
        raw = smile_surface.surface
        base_values = []
        for day in sim_dates:
            settle = raw.spot_calendar.advance(day, raw.spot_days, ql.Days)
            dom = raw.dom_curve.discount(settle) / raw.spot_dom_disc
            foreign = raw.for_curve.discount(settle) / raw.spot_for_disc
            base_values.append(float(smile_surface.black_vol(day.to_date(), raw.spot * foreign / dom)))
        base = tuple(base_values)
    sim_curve = ql.BlackVarianceCurve(asof, list(sim_dates), list(base), dc, False)
    sim_curve.enableExtrapolation()
    shifts, nodes = [], {}
    # Empty source ShiftStrikes maps to a single numeric 0 (ATM) shift. ORE
    # cannot store native target shifts if 0 is absent from moneyness points.
    # Arithmetic retains real semantic move rather than native CSV's sentinel.
    available = set(shift_times) <= set(sim_times) and 0.0 in moneyness
    for i, (expiry, day) in enumerate(zip(expiries, shift_dates)):
        key = RiskFactorKey("FX_VOLATILITY", pair, {"expiry": expiry, "strike": "ATM"})
        shifts.append(ResolvedShift(key, OREFactorLabel("FXVolatility", pair, i),
            BuiltNodeKey(f"fx-volatility/{ref}/{pair}/{expiry}/ATM"), "FxVolatilities",
            "black_volatility", "decimal", None, "fx", size, kind, scheme))
        nodes[key] = float(sim_curve.blackVol(day, 0.0))
    if any(sha256(Path(path).read_bytes()).hexdigest() != digest for path,digest in hashes):
        raise UnsupportedSensitivityError("FX volatility sources changed during assembly")
    return FxRiskVolatility(pair, ref, keys, hashes, asof, dc, sim_exp, sim_dates, sim_times,
                           base, tuple(shifts), shift_times, nodes, available,
                           smile_surface, "Smile" if smile_surface is not None else "ATM")
