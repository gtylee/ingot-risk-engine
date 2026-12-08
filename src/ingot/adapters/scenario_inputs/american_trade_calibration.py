"""Resolve American LGM FD calibration controls and reference expiry grid."""
from __future__ import annotations

from datetime import date
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.scenario_inputs.trade_coterminal_calibration import (
    _parameters, TradeCoterminalCalibration, fit_trade_coterminal,
)
from ingot.ore_definitions._grid import _parse_grid_input, _resolve_grid
from ingot.scenario_pricing.lgm_fd import LgmFDSolver


def fit_trade_american(assembly, market, item, maturity: date, *,
                        market_role: str = "simulation") -> tuple[TradeCoterminalCalibration, int]:
    """Native ATM co-terminal reference-grid calibration, frozen FD state mesher."""
    currency = item.underlying.currency
    tree = ET.parse(assembly.source_files["pricingEnginesFile"]).getroot()
    products = tree.findall("./Product[@type='AmericanSwaption']")
    if len(products) != 1:
        raise ValueError("unique configured AmericanSwaption engine required")
    model, engine = _parameters(products[0], item.underlying.projection_index_id, currency, engine="FD")
    if engine.get("Scheme") != "Douglas":
        raise ValueError("American LGM solver requires configured Douglas scheme")
    grid_text = model.get("ReferenceCalibrationGrid")
    if not grid_text:
        raise ValueError("American engine requires explicit reference calibration grid")
    # ORE's DateGrid defaults to TARGET and ActualActual(ISDA), rather
    # than to the exercise leg calendar. This is an upstream convention.
    parameters = ET.Element("Parameters")
    ET.SubElement(parameters,"Grid").text = grid_text
    source_grid = _parse_grid_input(parameters)
    dates = _resolve_grid(source_grid,assembly.asof,"TARGET",ql.ActualActual(ql.ActualActual.ISDA),
                          None,"None",calendar=ql.TARGET()).future_pillars
    first,last=item.terms.notice_dates
    basket=tuple(d for d in dates if first <= d < last)
    if not basket:
        raise ValueError("American reference calibration grid contains no expiry within interval")
    steps=int(model["ExerciseTimeStepsPerYear"])
    if steps <= 0:
        raise ValueError("American numerical exercise grid must have positive step rate")
    result=fit_trade_coterminal(assembly,market,item,maturity,basket, market_role=market_role,
        kappa=float(model["Reversion"]),horizon_ratio=float(model.get("ShiftHorizon",".5")),
        solver_factory=lambda lgm,max_time:LgmFDSolver(lgm,max_time,int(engine["StateGridPoints"]),
            int(engine["TimeStepsPerYear"]),float(engine["MesherEpsilon"])))
    return result,steps
