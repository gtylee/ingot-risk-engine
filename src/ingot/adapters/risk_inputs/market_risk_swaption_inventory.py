"""Source-built configured swaption-volatility report states."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.risk_inputs.market_risk_swaption_volatility import (
    build_market_risk_swaption_volatility,
)
from ingot.adapters.risk_inputs.ore_equity_risk_source import build_equity_risk_source
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, RiskFactorKey
from ingot.sensitivity.types import UnsupportedSensitivityError


def build_configured_swaption_inventory(ore_xml: Path):
    """Return native sensitivity-config rows from selected source and sim grids.

    ORE records shift metadata only if the complete configured expiry, term and
    strike grids are representable by the simulation surface. If any dimension
    is incomplete, its initialized zero sentinel is reported for every key.
    The source volatility matrix and model values are never changed.
    """
    scope = build_equity_risk_source(Path(ore_xml).resolve(), require_terms=False,
                                     require_par_reporting=False)
    simulation = ET.parse(scope.simulation_file).getroot().find("./Market/SwaptionVolatilities")
    if simulation is None or (simulation.findtext("Simulate") or "false").strip().casefold() not in {"true", "y", "1"}:
        return ()
    risk = ET.parse(scope.sensitivity_file).getroot()
    currencies = tuple((node.get("ccy") or "").strip()
                       for node in risk.findall("./SwaptionVolatilities/SwaptionVolatility"))
    if any(not ccy for ccy in currencies) or len(set(currencies)) != len(currencies):
        raise UnsupportedSensitivityError("swaption shift currencies are missing or ambiguous")
    simulated = {(node.text or "").strip() for node in simulation.findall("./Currencies/Currency")}
    if any(ccy not in simulated for ccy in currencies):
        raise UnsupportedSensitivityError("swaption shift currency is not selected for simulation")
    engine_path = dict(scope.source_files)["pricing_engines_file"]
    engines = ET.parse(engine_path).getroot()
    products = engines.findall("./Product[@type='Swap']")
    if len(products) != 1:
        raise UnsupportedSensitivityError("swaption inventory requires one selected Swap engine")
    template = (products[0].findtext("./EngineParameters/Parameter[@name='SensitivityTemplate']") or "").strip()
    result = []
    for ccy in currencies:
        # Config inventory records the native shift metadata for either normal
        # or lognormal selected market surfaces. Valuation consumers keep the
        # stricter default normal-only contract.
        state = build_market_risk_swaption_volatility(scope, ccy, template, allow_lognormal=True)
        egrid = state.simulation_expiries
        tgrid = state.simulation_terms
        strike_grid = state.simulation_strikes
        shift_e, shift_t, shift_k = state.shifts, (), ()
        # Native ORE's vectorSubset(simulation, shifts) plus vectorEqual(strikes)
        # is a currency-wide gate. A single absent shift node leaves every
        # shift-size/base-value entry at the scenario description's zero default.
        valid = (set(state.shift_times[0]) <= set(state.simulation_risk_times[0])
                 and set(state.shift_times[1]) <= set(state.simulation_risk_times[1])
                 and len(strike_grid) == len(state.shift_strikes)
                 and all(abs(a - b) <= 1e-12 for a, b in zip(strike_grid, state.shift_strikes)))
        # ORE first stores shift-size metadata under simulation-matrix key
        # indices at matched nodes, then initializes the configured shift key
        # to zero if that integer key was not populated already. Consequently
        # a matched grid can expose extra `Factor=na` rows, and collisions use
        # the first stored simulation value under the configured label. Keep
        # this report-layer behavior separate from model-volatility values.
        metadata: dict[int, tuple[float, float]] = {}
        shift_by_index = {index: shift for index, shift in enumerate(state.shifts)}
        for shift_index, shift in enumerate(state.shifts):
            expiry = shift.key.coordinate_value("expiry")
            term = shift.key.coordinate_value("term")
            strike = shift.key.coordinate_value("strike")
            if not valid:
                continue
            try:
                i, j = egrid.index(expiry), tgrid.index(term)
                k = strike_grid.index(0.0 if strike == "ATM" else float(strike))
            except (ValueError, TypeError) as exc:
                raise UnsupportedSensitivityError("swaption shift key is not on its selected simulation grid") from exc
            sim_index = (i * len(tgrid) + j) * len(strike_grid) + k
            if sim_index not in metadata:
                base = float(state.simulation_volatilities[i][j][k])
                actual = base * shift.size if shift.kind == "relative" else shift.size
                metadata[sim_index] = (base, actual)
            # The corresponding scenario description is inserted after the
            # native node storage for this scenario. Its default is zero and
            # does not replace a simulation key already stored at that index.
            metadata.setdefault(shift_index, (0.0, 0.0))
        for shift_index in range(len(state.shifts)):
            metadata.setdefault(shift_index, (0.0, 0.0))

        for index in sorted(metadata):
            base, bump = metadata[index]
            template_shift = shift_by_index.get(index)
            if template_shift is None:
                # This key is a simulation-grid node with no configured shift
                # label. ORE emits it as `na` in sensitivity_config.csv.
                sim_i, remainder = divmod(index, len(tgrid) * len(strike_grid))
                sim_j, sim_k = divmod(remainder, len(strike_grid))
                expiry, term, spread = egrid[sim_i], tgrid[sim_j], strike_grid[sim_k]
                strike = "ATM" if abs(spread) <= 1e-12 else format(spread, ".12g")
                key = RiskFactorKey("SWAPTION_VOLATILITY", ccy,
                                    {"expiry": expiry, "term": term, "strike": strike,
                                     "report_index": str(index)})
                template_shift = replace(
                    state.shifts[0], key=key,
                    label=OREFactorLabel("SwaptionVolatility", ccy, index),
                    source_key=BuiltNodeKey(
                        f"swaption-volatility/{state.source_reference}/{expiry}/{term}/{strike}"))
                actual = bump
                result.append((template_shift, base, actual, base, bump, "na"))
            else:
                source_base = float(state.base_nodes[template_shift.key])
                actual = source_base * template_shift.size if template_shift.kind == "relative" else template_shift.size
                coords = dict(template_shift.key.coordinate)
                coords["report_index"] = str(index)
                report_shift = replace(template_shift, key=RiskFactorKey(
                    "SWAPTION_VOLATILITY", ccy, coords))
                result.append((report_shift, source_base, actual, base, bump, None))
    if len({row[0].key for row in result}) != len(result):
        raise UnsupportedSensitivityError("configured swaption inventory contains duplicate keys")
    return tuple(result)
