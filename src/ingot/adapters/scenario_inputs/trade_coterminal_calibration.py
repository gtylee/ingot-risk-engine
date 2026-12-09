"""Resolve source co-terminal ATM trade models independently of path alphas."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from math import isfinite
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_ir_instruments import (
    _TargetSchedule, _curve_view, _instrument_for_target, _pydate,
    _select_swap_index_curve_group, _swap_index_discount_reference,
    _target_curve_query_dates,
)
from ingot.adapters.market_inputs.exposure_ccs_ir_geometry import resolve_swap_index_terms
from ingot.calibration.swaption_targets import tenor_years
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.adapters.ore_exercise_conventions import validate_standard_index_conventions
from ingot.calibration.lgm.pro_rata_fit import fit_pro_rata_lgm, ProRataFitResult
from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.ore_definitions._xml_common import parse_period
from ingot.products.multileg_swaption import _year_month_length
from ingot.scenario_pricing.lgm_convolution import LgmConvolution
from ingot.scenario_pricing.lgm_fd import LgmFDSolver
from ingot.simulation.lgm import LGM1F, LGMParams


@dataclass(frozen=True, slots=True)
class TradeCoterminalCalibration:
    solver: LgmConvolution | LgmFDSolver
    fit: ProRataFitResult
    instruments: tuple
    discount_reference: str
    projection_references: tuple[str, ...]
    clock: ql.DayCounter
    shift_horizon: float


def _engine_parameters(selected, index, currency):
    def parameters(tag):
        result = {}
        priorities = {None: 0, "": 0, currency: 1, index: 2}
        for node in selected.findall(f"./{tag}/Parameter"):
            name, qualifier = node.get("name"), node.get("key")
            if qualifier not in priorities:
                continue
            priority = priorities[qualifier]
            if name in result and priority == result[name][0]:
                raise ValueError(f"duplicate configured Bermudan parameter {name}")
            if name not in result or priority > result[name][0]:
                result[name] = (priority, (node.text or "").strip())
        return {name: value for name, (_, value) in result.items()}
    return parameters("ModelParameters"), parameters("EngineParameters")


def _parameters(selected, index, currency, *, engine="Grid"):
    model, grid = _engine_parameters(selected, index, currency)
    expected = {"Calibration": "Bootstrap", "CalibrationStrategy": "CoterminalATM",
                "ReversionType": "HullWhite", "VolatilityType": "Hagan",
                "FloatSpreadMapping": "proRata"}
    model.setdefault("FloatSpreadMapping", "proRata")
    if (selected.findtext("Model") != "LGM" or selected.findtext("Engine") != engine
            or any(model.get(k) != v for k, v in expected.items())):
        raise ValueError("native numerical lane supports configured coterminal ATM Hagan/HullWhite LGM")
    return model, grid


def fit_trade_bermudan(assembly, market, item, maturity: date, *,
                        market_role: str = "simulation") -> TradeCoterminalCalibration:
    """Use exact contractual expiry/end dates and the selected sampled market.

    The native simulation builds its pricing portfolio on ScenarioSimMarket and
    retains the initially calibrated model; the independent event path model
    is not a substitute for its trade-specific covariance.
    """
    currency, notices = item.underlying.currency, item.terms.notice_dates
    tree = ET.parse(assembly.source_files["pricingEnginesFile"]).getroot()
    product = tree.find("./Product[@type='BermudanSwaption']")
    if product is None:
        raise ValueError("configured BermudanSwaption engine is missing")
    model, grid = _parameters(product, item.underlying.projection_index_id, currency)
    return fit_trade_coterminal(assembly, market, item, maturity, notices, market_role=market_role,
        kappa=float(model["Reversion"]), horizon_ratio=float(model.get("ShiftHorizon",".5")),
        solver_factory=lambda lgm, max_time: LgmConvolution(lgm, float(grid["sx"]), int(grid["nx"]),
            float(grid["sy"]), int(grid["ny"])))


def fit_trade_coterminal(assembly, market, item, maturity: date, notices, *,
                         kappa: float, horizon_ratio: float, solver_factory,
                         market_role: str = "simulation") -> TradeCoterminalCalibration:
    """Shared source-selected co-terminal calibration, with explicit exercise basket and solver."""
    validate_standard_index_conventions(assembly, lane="exercise lane")
    currency = item.underlying.currency
    asof = assembly.asof
    qasof = ql.Date.from_date(asof)
    if not notices or any(d <= asof for d in notices):
        raise ValueError("trade calibration requires future co-terminal expiries")
    if kappa < 0 or horizon_ratio < 0 or not all(isfinite(v) for v in (kappa,horizon_ratio)):
        raise ValueError("invalid native trade-specific LGM model parameters")
    if market_role not in {"pricing", "simulation"} or (market_role == "simulation" and market is None):
        raise ValueError("trade calibration requires explicit pricing or simulation market")
    role = assembly.roles[market_role].selector
    calibration = assembly.ccs_calibration_market
    selected = role.objects["SwaptionVolatilities"].values[currency]
    surface = calibration.swaption_surfaces[selected]
    if surface.quote_type != "Normal":
        raise ValueError("native trade-specific calibration requires selected normal surface")
    candidates = [r for r in calibration.requests.requests
                  if r.family == "IR" and r.surface.object_reference == selected]
    if len(candidates) != 1:
        raise ValueError("unique selected simulation and calibration volatility reference required")
    request = candidates[0]
    conventions = ET.parse(assembly.source_files["conventionsFile"]).getroot()
    market_root = ET.parse(assembly.source_files["marketConfigFile"]).getroot()
    index_group = _select_swap_index_curve_group(market_root, role)
    long_reference = _swap_index_discount_reference(surface.swap_index_base, index_group, role)
    # Resolve the discount of the selected swap index, not an assumed currency.
    names = role.objects["IndexForwardingCurves"].values
    discount_indices = ([key for key, binding in market.projection_curves.items()
                         if binding.reference == long_reference] if market_role == "simulation"
                        else [name for name, reference in names.items() if reference == long_reference])
    if not discount_indices:
        raise ValueError("selected calibration swap-index discount curve is unavailable")
    discount_index = discount_indices[0]
    hashes = tuple(sorted(assembly.source_sha256.items()))
    qend = ql.Date.from_date(maturity)
    short_tenor = tenor_years(ql.Period(surface.short_swap_index_base.rsplit("-",1)[-1]))
    qdates = ([ql.Date.from_date(d) for d in market.conditional_curve_grid.node_dates(asof)]
              if market_role == "simulation" else ())

    def selected_curve(index):
        if market_role == "pricing":
            ref = names[index]
            curve = assembly.available_curves.get(ref)
            if curve is None:
                curve = calibration.curve_objects.get(ref)
            if curve is None or curve.referenceDate() != qasof:
                raise ValueError(f"pricing-market calibration curve {ref} is unavailable")
            return curve, curve.dayCounter()
        binding = market.projection_curves[index]
        role_curve = market.conditional_projection_curves.get(index, binding.curve)
        dc = binding.curve.term_structure.dayCounter()
        discounts = [float(market.conditional_bond(currency, asof, d, curve=role_curve)[0])
                     for d in market.conditional_curve_grid.node_dates(asof)]
        curve = ql.DiscountCurve(qdates, discounts, dc, ql.NullCalendar())
        curve.enableExtrapolation()
        return curve, dc

    with source_curve_ql_state(asof, at_par_coupons=True):
        discount_curve, clock = selected_curve(discount_index)
        instruments, projections, references, schedules = [], {}, [], []
        long_name = surface.swap_index_base
        long_terms = resolve_swap_index_terms(long_name, conventions, asof)
        if long_terms.averaging_method is not None:
            raise ValueError("trade-specific coterminal exercise requires a term swap index")
        long_index = long_terms.index
        for ordinal, expiry in enumerate(notices):
            qexpiry = ql.Date.from_date(expiry)
            long_start = long_index.valueDate(long_index.fixingCalendar().adjust(qexpiry))
            calibration_end = max(qend, long_start + ql.Period(1, ql.Months))
            length, period = _year_month_length(long_start, calibration_end)
            name = long_name if int(length+.5) > short_tenor else surface.short_swap_index_base
            terms = resolve_swap_index_terms(name, conventions, asof)
            if terms.averaging_method is not None:
                raise ValueError("trade-specific coterminal exercise requires a term swap index")
            index = terms.index
            start = index.valueDate(index.fixingCalendar().adjust(qexpiry))
            end = index.fixingCalendar().adjust(calibration_end, index.businessDayConvention())
            schedule = _TargetSchedule(name, terms.name, terms.fixed_frequency,
                                       terms.fixed_day_counter, index, qexpiry, start, end)
            schedules.append((ordinal, expiry, period, schedule, _target_curve_query_dates(schedule)))
        discount = _curve_view(discount_curve, long_reference, hashes, role="discount",
            through_date=max(_pydate(discount_curve.maxDate()), *(max(dates) for *_, dates in schedules)))
        for ordinal, expiry, period, schedule, query_dates in schedules:
            qexpiry = schedule.expiry
            index_name = schedule.index_name
            projection_q, _ = selected_curve(index_name)
            projection_ref = names[index_name]
            projection = _curve_view(projection_q, projection_ref, hashes, role="projection",
                through_date=max(_pydate(projection_q.maxDate()), max(query_dates)))
            target = replace(request.targets[0], ordinal=ordinal,
                expiry=parse_period(f"{(expiry-asof).days}D"),
                term=parse_period(f"{period.length()}M"), expiry_date=expiry)
            vol = float(surface.surface.volatility(qexpiry, period, 0.0))
            inst, ref = _instrument_for_target(request, target, surface, vol, discount, projection,
                projection_ref, conventions, asof, resolved_schedule=schedule)
            instruments.append(inst); references.append(ref); projections[source_curve_digest(projection)] = projection
        fitted = fit_pro_rata_lgm(tuple(instruments), discount, model_clock=discount.day_counter,
            kappa=kappa, max_alpha=.5, bracket_steps=64, projection_curves=projections)
    horizon = ql.ActualActual(ql.ActualActual.ISDA).yearFraction(qasof, qend)*horizon_ratio
    unshifted = LGMParams(fitted.alpha_times, fitted.alpha_values, (), (kappa,), 0.0, 1.0,
                          asof, discount.day_counter, "source-trade-coterminal-atm")
    shift = -LGM1F(unshifted).H(horizon)
    params = replace(unshifted, shift=shift)
    max_time = clock.yearFraction(qasof, qend)
    return TradeCoterminalCalibration(solver_factory(LGM1F(params), max_time), fitted,
                                    tuple(instruments), long_reference, tuple(references), clock, horizon)
