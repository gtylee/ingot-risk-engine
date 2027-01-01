"""Source-configured nonresettable cross-currency basis curve bootstrap."""
from __future__ import annotations

from datetime import date
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import (
    _convention, _curve_calendar, _curve_reference, _one, _term_index,
)
from ingot.adapters.market_inputs.exposure_ccs_yield_cross_currency_fx import (
    _bool, _required_curve, _spot_for,
)
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _bday, _period
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.calibrated_cross_currency_ledgers import basis_legs_cashflows
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup
from ingot.market_builders.cross_currency_basis import (
    fair_cross_currency_basis_spread, solve_monotone_discount_pillar,
)
from ingot.market_builders.resettable_cross_currency import (
    ResettableBasisQuote, bootstrap_resettable_cross_currency_basis_curve,
)
from ingot.adapters.market_inputs.ore_helper_fixings import selected_index_history
from ingot.domain.fixings import FixingSelection


def _basis_quote_curve(
    *, segment: ET.Element, conventions: ET.Element, currency: str,
    curve_id: str, asof: date, day_counter: ql.DayCounter, extrapolate: bool,
    quote_values: Mapping[str, float], curve: ql.YieldTermStructure,
    available_curves: Mapping[str, ql.YieldTermStructure],
    selected_spots: Mapping[str, CcsFxSpot], spot: CcsFxSpot,
    fx_convention: ET.Element,
    cashflows: list[RateHelperCashflowGroup] | None = None,
    fixing_selection: FixingSelection | None = None,
) -> tuple[ql.YieldTermStructure, tuple[HelperPillar, ...]]:
    convention = _convention(conventions, "CrossCurrencyBasis", _one(segment, "Conventions"))
    resettable = _bool(convention, "IsResettable", default=False)
    flat_resets = _bool(convention, "FlatIndexIsResettable", default=False)
    if flat_resets and not resettable:
        raise UnsupportedInputError("FlatIndexIsResettable requires an active resettable basis convention")
    if _bool(convention, "EOM", default=False):
        raise UnsupportedInputError("cross-currency basis EOM schedules are unsupported")
    unsupported_optional = (
        "IncludeSpread", "Lookback", "FixingDays", "RateCutoff", "IsAveraged",
        "FlatIncludeSpread", "FlatLookback", "FlatFixingDays", "FlatRateCutoff",
        "FlatIsAveraged",
    )
    for name in unsupported_optional:
        if _one(convention, name, optional=True) is not None:
            raise UnsupportedInputError(f"cross-currency basis {name} is unsupported")
    payment_lag = int(_one(convention, "PaymentLag", optional=True) or "0")
    flat_payment_lag = int(_one(convention, "FlatPaymentLag", optional=True) or "0")
    if payment_lag != 0 or flat_payment_lag != 0:
        raise UnsupportedInputError("cross-currency basis payment lags are unsupported")

    flat_name = _one(convention, "FlatIndex")
    spread_name = _one(convention, "SpreadIndex")
    flat_currency = flat_name.split("-", 1)[0].upper()
    spread_currency = spread_name.split("-", 1)[0].upper()
    source_currency, target_currency = spot.pair[:3], spot.pair[3:]
    if ({flat_currency, spread_currency} != {source_currency, target_currency}
            or flat_currency == spread_currency or currency not in {flat_currency, spread_currency}):
        raise UnsupportedInputError("cross-currency basis indices do not match selected FX spot currencies")
    basis_spot = _spot_for(selected_spots, _one(segment, "SpotRate"))
    if basis_spot != spot:
        raise UnsupportedInputError("cross-currency basis FX spot differs from its forward segment")
    foreign_currency = spread_currency if currency == flat_currency else flat_currency
    known_discount_id = _one(segment, "DiscountCurve")
    known_discount = _required_curve(
        available_curves, _curve_reference(foreign_currency, known_discount_id))

    domestic_projection_id = _one(segment, "ProjectionCurveDomestic")
    foreign_projection_id = _one(segment, "ProjectionCurveForeign")
    if not domestic_projection_id or not foreign_projection_id:
        raise UnsupportedInputError("cross-currency basis requires both configured projection curves")
    domestic_projection = _required_curve(
        available_curves, _curve_reference(currency, domestic_projection_id))
    foreign_projection = _required_curve(
        available_curves, _curve_reference(foreign_currency, foreign_projection_id))
    if domestic_projection_id == curve_id or foreign_projection_id == curve_id:
        raise UnsupportedInputError("cross-currency basis projection curve cannot be its discount curve")
    flat_projection = domestic_projection if flat_currency == currency else foreign_projection
    spread_projection = domestic_projection if spread_currency == currency else foreign_projection
    flat_index = _term_index(flat_name, ql.YieldTermStructureHandle(flat_projection))
    spread_index = _term_index(spread_name, ql.YieldTermStructureHandle(spread_projection))
    flat_tenor_text = _one(convention, "FlatTenor", optional=True)
    spread_tenor_text = _one(convention, "SpreadTenor", optional=True)
    flat_tenor = _period(flat_tenor_text) if flat_tenor_text else flat_index.tenor()
    spread_tenor = _period(spread_tenor_text) if spread_tenor_text else spread_index.tenor()
    if flat_tenor != flat_index.tenor() or spread_tenor != spread_index.tenor():
        raise UnsupportedInputError("cross-currency basis tenor overrides must match configured indices")

    settlement_calendar = _curve_calendar(_one(convention, "SettlementCalendar"))
    if settlement_calendar is None:
        raise UnsupportedInputError("cross-currency basis convention has no settlement calendar")
    roll = _bday(_one(convention, "RollConvention"))
    settlement_days = int(_one(convention, "SettlementDays"))
    if settlement_days < 0:
        raise UnsupportedInputError("cross-currency basis SettlementDays cannot be negative")
    ql_asof = ql.Date.from_date(asof)
    ref_date = settlement_calendar.adjust(ql_asof)
    start_date = settlement_calendar.advance(ref_date, settlement_days, ql.Days)

    fx_calendar = _curve_calendar(_one(fx_convention, "AdvanceCalendar"))
    if fx_calendar is None:
        raise UnsupportedInputError("cross-currency basis has no FX settlement calendar")
    fx_spot_days = int(_one(fx_convention, "SpotDays"))
    # CrossCcyBasisSwapHelper advances the configured FX calendar with its
    # QuantLib default (Following); the ORE helper does not pass FXConvention's
    # business-day convention into this spot-settlement calculation.
    fx_settlement_date = fx_calendar.advance(ref_date, fx_spot_days, ql.Days)

    if resettable:
        # The selected resettable recipe follows the FX pair's source/target
        # orientation: the spread leg is the reference leg and the flat leg
        # resets from FX. Its selected curve must be the target currency curve.
        if (not flat_resets or currency != target_currency
                or spread_currency != source_currency or flat_currency != target_currency):
            raise UnsupportedInputError(
                "resettable CCS requires a target-currency curve with a resettable flat leg")
        if (fx_spot_days != 0 or fx_settlement_date != ref_date
                or fx_convention.findtext("SourceCurrency", "").upper() != source_currency
                or fx_convention.findtext("TargetCurrency", "").upper() != target_currency):
            raise UnsupportedInputError("resettable CCS FX spot convention differs from its pair")
        for name in unsupported_optional:
            if _one(convention, name, optional=True) is not None:
                raise UnsupportedInputError(f"resettable cross-currency basis {name} is unsupported")
        if payment_lag != 0 or flat_payment_lag != 0:
            raise UnsupportedInputError("resettable cross-currency basis payment lags are unsupported")
        quote_rows = []
        for quote_node in segment.findall("./Quotes/Quote"):
            quote_id = (quote_node.text or "").strip()
            fields = quote_id.split("/")
            if (len(fields) != 7 or fields[:2] != ["CC_BASIS_SWAP", "BASIS_SPREAD"]
                    or fields[2] != flat_currency or fields[4] != spread_currency
                    or _period(fields[3]) != flat_index.tenor()
                    or _period(fields[5]) != spread_index.tenor()):
                raise UnsupportedInputError(f"unsupported selected resettable basis quote {quote_id!r}")
            if quote_id not in quote_values:
                raise UnsupportedInputError(f"missing selected resettable basis quote {quote_id!r}")
            quote_rows.append(ResettableBasisQuote(quote_id, fields[6], quote_values[quote_id]))
        if not quote_rows:
            raise UnsupportedInputError("selected resettable basis curve has no quotes")
        # The segment discount curve is the fixed source-currency curve. The
        # target is solved as the selected cross-currency curve at each pillar.
        reset_curve, reset_pillars = bootstrap_resettable_cross_currency_basis_curve(
            asof=ql_asof, base_dates=tuple(curve.dates()),
            base_discounts=tuple(float(curve.discount(day)) for day in curve.dates()),
            quotes=tuple(quote_rows), source_currency=source_currency,
            target_currency=target_currency, fx_source_currency=source_currency,
            fx_target_currency=target_currency, spot_conversion=spot.value,
            reset_reference_date=start_date, settlement_days=settlement_days,
            calendar=settlement_calendar, fx_calendar=fx_calendar, roll=roll,
            coupon_tenor=flat_index.tenor(), reference_index=spread_index,
            reset_index=flat_index, fixed_source_discount=known_discount,
            fixed_target_discount=known_discount, calibrate_currency=target_currency,
            day_counter=day_counter,
        )
        pillars = tuple(HelperPillar(
            row.key, row.quote, row.maturity, row.implied_quote, row.residual,
        ) for row in reset_pillars)
        return reset_curve, pillars

    curve_dates = list(curve.dates())
    curve_discounts = [float(curve.discount(day)) for day in curve_dates]
    pillars: list[HelperPillar] = []
    for quote_node in segment.findall("./Quotes/Quote"):
        quote_id = (quote_node.text or "").strip()
        fields = quote_id.split("/")
        if (len(fields) != 7 or fields[:2] != ["CC_BASIS_SWAP", "BASIS_SPREAD"]
                or fields[2] != flat_currency or fields[4] != spread_currency):
            raise UnsupportedInputError(f"unsupported selected cross-currency basis quote {quote_id!r}")
        if quote_id not in quote_values:
            raise UnsupportedInputError(f"missing selected cross-currency basis quote {quote_id!r}")
        quote_flat_tenor, quote_spread_tenor, maturity_tenor = (
            _period(fields[3]), _period(fields[5]), _period(fields[6]))
        if quote_flat_tenor != flat_tenor or quote_spread_tenor != spread_tenor:
            raise UnsupportedInputError(f"basis quote indices differ from convention for {quote_id!r}")
        maturity_date = start_date + maturity_tenor
        flat_schedule = ql.Schedule(
            start_date, maturity_date, flat_tenor, settlement_calendar, roll, roll,
            ql.DateGeneration.Forward, False)
        spread_schedule = ql.Schedule(
            start_date, maturity_date, spread_tenor, settlement_calendar, roll, roll,
            ql.DateGeneration.Forward, False)
        pillar_date = max(flat_schedule[-1], spread_schedule[-1])
        if pillar_date <= curve_dates[-1]:
            raise UnsupportedInputError("basis curve maturities must follow FX-forward pillars")
        if flat_index.currency().code() != flat_currency or spread_index.currency().code() != spread_currency:
            raise UnsupportedInputError("configured cross-currency index constructor has a different currency")
        flat_is_domestic = flat_currency != source_currency
        quote = quote_values[quote_id]
        spread_nominal = 1.0 if flat_is_domestic else spot.value
        flat_nominal = spot.value if flat_is_domestic else 1.0
        spread_leg = list(ql.IborLeg(
            [spread_nominal], spread_schedule, spread_index, spreads=[quote],
            paymentLag=payment_lag))
        flat_leg = list(ql.IborLeg(
            [flat_nominal], flat_schedule, flat_index, paymentLag=flat_payment_lag))
        spread_leg.insert(0, ql.SimpleCashFlow(-spread_nominal, spread_schedule[0]))
        spread_leg.append(ql.SimpleCashFlow(spread_nominal, spread_schedule[-1]))
        flat_leg.insert(0, ql.SimpleCashFlow(-flat_nominal, flat_schedule[0]))
        flat_leg.append(ql.SimpleCashFlow(flat_nominal, flat_schedule[-1]))

        def fair_spread(discount: float) -> float:
            dates = curve_dates + [pillar_date]
            discounts = curve_discounts + [discount]
            candidate = ql.DiscountCurve(dates, discounts, day_counter)
            if extrapolate:
                candidate.enableExtrapolation()
            if currency == spread_currency:
                spread_discount, flat_discount = candidate, known_discount
            else:
                spread_discount, flat_discount = known_discount, candidate
            return fair_cross_currency_basis_spread(
                flat_leg=flat_leg, spread_leg=spread_leg,
                flat_discount=flat_discount, spread_discount=spread_discount,
                spot=spot.value, settlement_date=fx_settlement_date,
                asof=ql_asof, flat_is_domestic=flat_is_domestic, quote=quote,
            )

        anchor = float(curve.discount(pillar_date, extrapolate))
        # The legs and their observed fixings are invariant throughout a pillar
        # solve. Restore both QuantLib histories even if a trial raises.
        with selected_index_history(flat_index, fixing_selection, flat_name), \
                selected_index_history(spread_index, fixing_selection, spread_name):
            root, implied, residual = solve_monotone_discount_pillar(
                anchor_discount=anchor, quote=quote, implied_quote=fair_spread,
                quote_key=quote_id, bootstrap_dates=curve_dates,
                bootstrap_discounts=curve_discounts, maturity=pillar_date,
            )
        if fixing_selection is not None and not fixing_selection.source_is_unchanged():
            raise UnsupportedInputError("fixing source changed after request binding")
        curve_dates.append(pillar_date)
        curve_discounts.append(root)
        frozen = DiscountCurveNodes.from_quantlib(curve_dates, curve_discounts)
        curve = frozen.to_quantlib(day_counter, extrapolate=extrapolate)
        pillars.append(HelperPillar(
            quote_id, quote,
            date(pillar_date.year(), pillar_date.month(), pillar_date.dayOfMonth()),
            implied, residual,
        ))
        if cashflows is not None:
            discounts = {currency: curve, foreign_currency: known_discount}
            with selected_index_history(flat_index, fixing_selection, flat_name), \
                    selected_index_history(spread_index, fixing_selection, spread_name):
                cashflows.append(basis_legs_cashflows(
                    curve_id, quote_id, pillar_date.to_date(), asof=ql_asof,
                    source_currency=source_currency, target_currency=target_currency,
                    spot=spot.value, settlement=fx_settlement_date, curves=discounts,
                    legs={flat_currency: tuple(flat_leg), spread_currency: tuple(spread_leg)},
                ))
    return curve, tuple(pillars)




__all__ = ["_basis_quote_curve"]
