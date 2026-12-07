"""Selected-market adapter for the supported deterministic ORE swap slice."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from datetime import date
from hashlib import sha256
from math import isfinite
from typing import MutableMapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_swap_portfolio import parse_ore_swap_portfolio
from ingot.adapters.report_inputs.curvebuilding_portfolio_types import (
    CurveBuildingPortfolioError,
    CurveBuildingSwapValuation,
)
from ingot.cashflows.ore_swap import DatedSwapCouponValue, evaluate_ore_swap_leg
from ingot.cashflows.ql_evaluation import DatedDiscountCurveInput
from ingot.cashflows.schedules import compile_schedule
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.reports.ore_npv import OreNpvReportRow


def _dated_curve(
    reference: str, curves: Mapping[str, ql.YieldTermStructure], *, asof: date,
    source_identity: str,
) -> DatedDiscountCurveInput:
    curve = curves.get(reference)
    if curve is None:
        raise CurveBuildingPortfolioError(f"selected source curve {reference} was not resolved")
    if not isinstance(curve, ql.DiscountCurve):
        raise CurveBuildingPortfolioError(
            f"selected source curve {reference} is not a materialized log-linear discount curve"
        )
    try:
        ql_dates, discounts = tuple(curve.dates()), tuple(curve.discounts())
        day_count = curve.dayCounter().name()
        extrapolation = bool(curve.allowsExtrapolation())
    except (AttributeError, RuntimeError, ValueError) as exc:
        raise CurveBuildingPortfolioError(
            f"selected source curve {reference} cannot be sampled: {exc}"
        ) from exc
    knots = tuple(
        (date(day.year(), day.month(), day.dayOfMonth()), float(discount))
        for day, discount in zip(ql_dates, discounts)
    )
    if (len(knots) != len(ql_dates) or len(knots) != len(discounts)
            or not knots or knots[0][0] != asof or abs(knots[0][1] - 1.0) > 1e-12
            or any(not isfinite(value) for _, value in knots)):
        raise CurveBuildingPortfolioError(
            f"selected source curve {reference} has incomplete valuation-date nodes"
        )
    payload = repr((source_identity, reference, day_count, extrapolation, knots)).encode()
    identity = f"curvebuilding:{sha256(payload).hexdigest()}"
    try:
        return DatedDiscountCurveInput(
            asof, reference, identity, day_count, knots, "LogLinear", extrapolation,
        )
    except ValueError as exc:
        raise CurveBuildingPortfolioError(
            f"selected source curve {reference} cannot enter the generic coupon pricer: {exc}"
        ) from exc


def _selected_curve_reference(mapping, key: str, currency: str, label: str) -> str:
    reference = mapping.get(key)
    parts = reference.split("/") if reference else ()
    if len(parts) != 3 or parts[0] != "Yield" or parts[1] != currency:
        raise CurveBuildingPortfolioError(
            f"selected {label} mapping for {key} does not resolve to a {currency} curve"
        )
    return reference


def _value_swap(
    trade: ET.Element, legs, *, asof: date, base_currency: str, role,
    curves: Mapping[str, ql.YieldTermStructure],
    curve_inputs: MutableMapping[str, DatedDiscountCurveInput], source_identity: str,
    fixings, fx_rate: float, use_at_par_curves: bool, use_at_par_trades: bool,
) -> CurveBuildingSwapValuation:
    trade_id = (trade.get("id") or "").strip()
    if len(legs) != 2:
        raise CurveBuildingPortfolioError("source Swap must have exactly two resolved legs")
    currencies = {leg.currency for leg in legs}
    if len(currencies) != 1:
        raise CurveBuildingPortfolioError(
            "cross-currency Swap legs are outside the current generic pricing slice"
        )
    currency = next(iter(currencies))
    discount_reference = _selected_curve_reference(
        role.objects["DiscountingCurves"].values, currency, currency, "discounting",
    )

    def dated(reference: str) -> DatedDiscountCurveInput:
        if reference not in curve_inputs:
            curve_inputs[reference] = _dated_curve(
                reference, curves, asof=asof, source_identity=source_identity,
            )
        return curve_inputs[reference]

    discount_curve = dated(discount_reference)
    projection_curves: dict[str, DatedDiscountCurveInput] = {}
    for leg in legs:
        index_name = leg.terms.index_name
        if index_name is None:
            continue
        reference = _selected_curve_reference(
            role.objects["IndexForwardingCurves"].values,
            index_name, leg.currency, "index-forwarding",
        )
        projection_curves[index_name] = dated(reference)

    coupons: tuple[DatedSwapCouponValue, ...] = tuple(
        row for leg in legs for row in evaluate_ore_swap_leg(
            leg, asof=asof, global_fixings=fixings,
            discount_curve=discount_curve, projection_curves=projection_curves,
            today_fixing="projected", use_at_par_coupons_curves=use_at_par_curves,
            use_at_par_coupons_trades=use_at_par_trades,
        )
    )
    expected = sum(
        len(compile_schedule(leg.terms))
        + int(leg.terms.notional_initial_exchange)
        + int(leg.terms.notional_final_exchange)
        for leg in legs
    )
    if len(coupons) != expected or any(row.settled != (row.payment_date <= asof)
                                       for row in coupons):
        raise CurveBuildingPortfolioError(
            "generic coupon schedule or settled-payment selection is inconsistent"
        )
    if not coupons:
        raise CurveBuildingPortfolioError("source Swap has no payment coupons")
    local_npv = sum(row.signed_npv for row in coupons)
    maturity = max(row.payment_date for row in coupons)
    notional = legs[0].terms.notional
    envelope = trade.find("./Envelope")
    counterparty = (envelope.findtext("./CounterParty") or "").strip() if envelope is not None else ""
    netting_set = (envelope.findtext("./NettingSetId") or "").strip() if envelope is not None else ""
    if not netting_set:
        netting_set = counterparty
    row = OreNpvReportRow(
        trade_id, "Swap", maturity, _maturity_time(asof, maturity), local_npv,
        currency, local_npv * fx_rate, base_currency, notional, currency,
        notional * fx_rate, netting_set, counterparty,
    )
    return CurveBuildingSwapValuation(trade_id, currency, coupons, fx_rate, row)


def price_source_swap(
    trade: ET.Element, *, asof: date, base_currency: str, role,
    curves: Mapping[str, ql.YieldTermStructure],
    curve_inputs: MutableMapping[str, DatedDiscountCurveInput], source_identity: str,
    fixings, fx_rate_for_currency: Callable[[str], float],
    use_at_par_curves: bool, use_at_par_trades: bool,
) -> CurveBuildingSwapValuation:
    """Parse a raw Swap, bind its selected curves, then call the generic leg pricer."""
    wrapper = ET.Element("Portfolio")
    wrapper.append(deepcopy(trade))
    legs = parse_ore_swap_portfolio(ET.tostring(wrapper, encoding="unicode"))
    if any(leg.trade_id != (trade.get("id") or "").strip() for leg in legs):
        raise CurveBuildingPortfolioError("generic Swap parser changed trade identity")
    currencies = {leg.currency for leg in legs}
    if len(currencies) != 1:
        raise CurveBuildingPortfolioError(
            "cross-currency Swap legs are outside the current generic pricing slice"
        )
    currency = next(iter(currencies))
    fx_rate = fx_rate_for_currency(currency)
    return _value_swap(
        trade, legs, asof=asof, base_currency=base_currency, role=role,
        curves=curves, curve_inputs=curve_inputs, source_identity=source_identity,
        fixings=fixings, fx_rate=fx_rate, use_at_par_curves=use_at_par_curves,
        use_at_par_trades=use_at_par_trades,
    )
