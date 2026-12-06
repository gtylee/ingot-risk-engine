"""Cross-currency and discount-ratio recipes for CurveBuilding."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Mapping

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_eur import ExposureEurSources, build_exposure_eur_closure
from ingot.adapters.market_inputs.exposure_usd import ExposureUsdSources, build_exposure_usd_closure
from ingot.adapters.market_inputs.curvebuilding_raw_contracts import (
    CurveBuildingRawError,
    CurveBuildingRawPillar,
    _bootstrap,
    _period,
    _series,
)

def _calendar(parts: tuple[str, ...]) -> ql.Calendar:
    calendars = {
        "TARGET": ql.TARGET,
        "UK": ql.UnitedKingdom,
        "US": lambda: ql.UnitedStates(ql.UnitedStates.Settlement),
        "JP": ql.Japan,
        "ZUB": ql.Switzerland,
    }
    try:
        parsed = [calendars[name]() for name in parts]
    except KeyError as exc:
        raise CurveBuildingRawError(f"unsupported raw calendar {exc.args[0]}") from exc
    if len(parsed) == 1:
        return parsed[0]
    result = parsed[0]
    for calendar in parsed[1:]:
        result = ql.JointCalendar(result, calendar, ql.JoinHolidays)
    return result

def _cross_currency_curves(
    quote_values: Mapping[str, float],
    shared_curve_config: Path,
    conventions: Path,
    market_data: Path,
    asof: date,
    domestic: Mapping[str, ql.YieldTermStructure],
) -> tuple[dict[str, ql.YieldTermStructure], tuple[CurveBuildingRawPillar, ...]]:
    usd = build_exposure_usd_closure(ExposureUsdSources(shared_curve_config, conventions, market_data, asof))
    eur = build_exposure_eur_closure(ExposureEurSources(shared_curve_config, conventions, market_data, asof))
    if usd.asof != asof or eur.asof != asof:
        raise CurveBuildingRawError("verified USD/EUR prerequisite asof does not match CurveBuilding source")
    usd3m_index = ql.USDLibor(ql.Period(3, ql.Months)).clone(ql.YieldTermStructureHandle(usd.usd3m))
    eur3m_index = ql.Euribor(ql.Period(3, ql.Months)).clone(ql.YieldTermStructureHandle(eur.eur3m))
    gbp3m_index = ql.GBPLibor(ql.Period(3, ql.Months)).clone(ql.YieldTermStructureHandle(domestic["GBP3M"]))

    eur_helpers: list[tuple[str, float, ql.RateHelper]] = []
    eur_spot = ql.QuoteHandle(ql.SimpleQuote(quote_values["FX/RATE/EUR/USD"]))
    eur_fx_calendar = _calendar(("TARGET", "US", "UK"))
    for tenor in ("3M", "6M", "9M", "12M"):
        key = f"FXFWD/RATE/EUR/USD/{tenor}"
        quote = quote_values[key]
        helper = ql.FxSwapRateHelper(
            ql.QuoteHandle(ql.SimpleQuote(quote / 10000.0)), eur_spot,
            _period(tenor), 0, eur_fx_calendar, ql.Following, False, False,
            ql.YieldTermStructureHandle(usd.usd1d),
        )
        eur_helpers.append((key, quote, helper))
    eur_basis_calendar = _calendar(("TARGET", "US", "UK"))
    eur_basis_keys = _series("CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/EUR/3M/", ("2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y", "40Y", "50Y"))
    for key in eur_basis_keys:
        quote = quote_values[key]
        helper = ql.MtMCrossCurrencyBasisSwapRateHelper(
            ql.QuoteHandle(ql.SimpleQuote(quote)), _period(key.rsplit("/", 1)[1]),
            2, eur_basis_calendar, ql.ModifiedFollowing, False,
            eur3m_index, usd3m_index, ql.YieldTermStructureHandle(usd.usd1d),
            False, True, False,
        )
        eur_helpers.append((key, quote, helper))
    resolved_asof = ql.Date(asof.day, asof.month, asof.year)
    eur_in_usd, eur_pillars = _bootstrap(
        "EUR-IN-USD", eur_helpers, asof=resolved_asof,
        day_counter=ql.Actual365Fixed(), extrapolate=True)

    gbp_helpers: list[tuple[str, float, ql.RateHelper]] = []
    gbp_calendar = _calendar(("UK", "US"))
    gbp_basis_keys = _series("CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/GBP/3M/", ("1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y", "40Y", "50Y"))
    for key in gbp_basis_keys:
        quote = quote_values[key]
        helper = ql.ConstNotionalCrossCurrencyBasisSwapRateHelper(
            ql.QuoteHandle(ql.SimpleQuote(quote)), _period(key.rsplit("/", 1)[1]),
            2, gbp_calendar, ql.ModifiedFollowing, False,
            gbp3m_index, usd3m_index, ql.YieldTermStructureHandle(usd.usd1d),
            False, True,
        )
        gbp_helpers.append((key, quote, helper))
    gbp_in_usd, gbp_pillars = _bootstrap(
        "GBP-IN-USD", gbp_helpers, asof=resolved_asof,
        day_counter=ql.Actual365Fixed(), extrapolate=True)

    dates = {ql.Date(asof.day, asof.month, asof.year)}
    for curve in (eur.eur1d, eur_in_usd, gbp_in_usd):
        dates.update(curve.dates())
    ordered_dates = sorted(dates)
    ratio_values = [
        eur.eur1d.discount(day, True)
        * gbp_in_usd.discount(day, True)
        / eur_in_usd.discount(day, True)
        for day in ordered_dates
    ]
    ratio_curve = ql.DiscountCurve(ordered_dates, ratio_values, ql.Actual365Fixed())
    ratio_curve.enableExtrapolation()
    return {
        "EUR-IN-USD": eur_in_usd,
        "GBP-IN-USD": gbp_in_usd,
        "GBP-IN-EUR": ratio_curve,
    }, eur_pillars + gbp_pillars
