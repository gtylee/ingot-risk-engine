"""Cross-currency and discount-ratio recipes for CurveBuilding."""
from __future__ import annotations

from datetime import date
from math import isfinite
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.market_builders.curve_nodes import build_discount_ratio_curve
from ingot.market_builders.resettable_cross_currency import (
    ResettableBasisQuote,
    bootstrap_resettable_cross_currency_basis_curve,
    resettable_cross_currency_basis_cashflows,
)

from ingot.adapters.market_inputs.exposure_eur import ExposureEurSources, build_exposure_eur_closure
from ingot.adapters.market_inputs.exposure_usd import ExposureUsdSources, build_exposure_usd_closure
from ingot.adapters.market_inputs.curvebuilding_raw_contracts import (
    CurveBuildingRawError,
    CurveBuildingRawCashflowGroup,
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
        parsed = [calendars[name.strip()]() for name in parts]
    except KeyError as exc:
        raise CurveBuildingRawError(f"unsupported raw calendar {exc.args[0]}") from exc
    if len(parsed) == 1:
        return parsed[0]
    result = parsed[0]
    for calendar in parsed[1:]:
        result = ql.JointCalendar(result, calendar, ql.JoinHolidays)
    return result


def _convention_fields(raw: bytes, convention_id: str) -> dict[str, str]:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise CurveBuildingRawError("invalid raw conventions XML") from exc
    matches = [node for node in root.iter()
               if (node.findtext("Id") or "").strip() == convention_id]
    if len(matches) != 1:
        raise CurveBuildingRawError(f"raw convention {convention_id} is missing or duplicated")
    return {child.tag: (child.text or "").strip()
            for child in matches[0] if child.tag != "Id"}


def _roll(value: str) -> ql.BusinessDayConvention:
    conventions = {"F": ql.Following, "MF": ql.ModifiedFollowing,
                   "P": ql.Preceding, "MP": ql.ModifiedPreceding,
                   "U": ql.Unadjusted}
    try:
        return conventions[value]
    except KeyError as exc:
        raise CurveBuildingRawError(f"unsupported raw roll convention {value!r}") from exc


def _load_fixings(
    raw: bytes,
    indexes: Mapping[str, ql.IborIndex],
    asof: date,
) -> int:
    """Load the source ORE fixing history into this isolated QL process."""
    seen: set[tuple[str, date]] = set()
    loaded = 0
    try:
        lines = raw.decode("utf-8").splitlines()
        for line in lines:
            fields = line.split()
            if len(fields) != 3 or fields[1] not in indexes:
                continue
            fixing_date = date.fromisoformat(fields[0])
            value = float(fields[2])
            marker = (fields[1], fixing_date)
            if (marker in seen or fixing_date > asof or not isfinite(value)):
                raise CurveBuildingRawError(
                    f"invalid, duplicate, or future raw fixing {fields[1]} {fields[0]}"
                )
            seen.add(marker)
            indexes[fields[1]].addFixing(ql.Date.from_date(fixing_date), value, True)
            loaded += 1
    except (UnicodeDecodeError, ValueError) as exc:
        if isinstance(exc, CurveBuildingRawError):
            raise
        raise CurveBuildingRawError("raw fixingDataFile contains an invalid relevant fixing") from exc
    if loaded == 0:
        raise CurveBuildingRawError("raw fixingDataFile has no history for selected basis indices")
    return loaded

def _cross_currency_curves(
    quote_values: Mapping[str, float],
    shared_curve_config: Path,
    conventions: Path,
    market_data: Path,
    asof: date,
    domestic: Mapping[str, ql.YieldTermStructure],
    fixings_raw: bytes,
    conventions_raw: bytes,
) -> tuple[dict[str, ql.YieldTermStructure], tuple[CurveBuildingRawPillar, ...],
           tuple[CurveBuildingRawCashflowGroup, ...]]:
    usd = build_exposure_usd_closure(ExposureUsdSources(shared_curve_config, conventions, market_data, asof))
    eur = build_exposure_eur_closure(ExposureEurSources(shared_curve_config, conventions, market_data, asof))
    if usd.asof != asof or eur.asof != asof:
        raise CurveBuildingRawError("verified USD/EUR prerequisite asof does not match CurveBuilding source")
    usd3m_index = ql.USDLibor(ql.Period(3, ql.Months)).clone(ql.YieldTermStructureHandle(usd.usd3m))
    eur3m_index = ql.Euribor(ql.Period(3, ql.Months)).clone(ql.YieldTermStructureHandle(eur.eur3m))
    gbp3m_index = ql.GBPLibor(ql.Period(3, ql.Months)).clone(ql.YieldTermStructureHandle(domestic["GBP3M"]))
    basis_convention = _convention_fields(conventions_raw, "EUR-USD-XCCY-BASIS-CONVENTIONS")
    flat_id = basis_convention.get("FlatIndex", "")
    spread_id = basis_convention.get("SpreadIndex", "")
    index_map = {
        "USD-LIBOR-3M": usd3m_index,
        "EUR-EURIBOR-3M": eur3m_index,
        "GBP-LIBOR-3M": gbp3m_index,
    }
    if flat_id not in index_map or spread_id not in index_map:
        raise CurveBuildingRawError("raw cross-currency basis indices have no resolved market index")
    _load_fixings(fixings_raw, {flat_id: index_map[flat_id], spread_id: index_map[spread_id]}, asof)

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
    eur_basis_calendar = _calendar(tuple(basis_convention.get("SettlementCalendar", "").split(",")))
    eur_basis_keys = _series("CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/EUR/3M/", ("2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y", "40Y", "50Y"))
    resolved_asof = ql.Date(asof.day, asof.month, asof.year)
    is_resettable = basis_convention.get("IsResettable", "N") == "Y"
    flat_resets = basis_convention.get("FlatIndexIsResettable", "N") == "Y"
    if is_resettable and not flat_resets:
        raise CurveBuildingRawError("resettable spread-leg orientation is not implemented")
    if flat_resets and not is_resettable:
        raise CurveBuildingRawError("FlatIndexIsResettable requires an active resettable basis convention")
    if is_resettable:
        eur_fx_curve, eur_fx_pillars, _ = _bootstrap(
            "EUR-IN-USD", eur_helpers, asof=resolved_asof,
            day_counter=ql.Actual365Fixed(), extrapolate=True)
        fx_id = f"{spread_id[:3]}-{flat_id[:3]}-FX-CONVENTIONS"
        fx_convention = _convention_fields(conventions_raw, fx_id)
        source_currency = spread_id[:3]
        target_currency = flat_id[:3]
        fx_source = fx_convention.get("SourceCurrency", "").upper()
        fx_target = fx_convention.get("TargetCurrency", "").upper()
        spot_days = int(fx_convention.get("SpotDays", "-1"))
        spot_calendar = _calendar(tuple(fx_convention.get("AdvanceCalendar", "").split(",")))
        if (source_currency != fx_source or target_currency != fx_target
                or spot_days != 0
                or spot_calendar.advance(resolved_asof, spot_days, ql.Days) != resolved_asof):
            raise CurveBuildingRawError("resettable FX orientation or spot conversion convention is unsupported")
        fx_key = f"FX/RATE/{fx_source}/{fx_target}"
        settlement_days = int(basis_convention.get("SettlementDays", "-1"))
        if settlement_days < 0:
            raise CurveBuildingRawError("resettable basis settlement days are invalid")
        reset_reference = eur_basis_calendar.advance(resolved_asof, settlement_days, ql.Days)
        eur_in_usd, resettable_pillars = bootstrap_resettable_cross_currency_basis_curve(
            asof=resolved_asof,
            base_dates=tuple(eur_fx_curve.dates()),
            base_discounts=tuple(eur_fx_curve.discounts()),
            quotes=tuple(ResettableBasisQuote(
                key, key.rsplit("/", 1)[1], quote_values[key]) for key in eur_basis_keys),
            source_currency=source_currency,
            target_currency=target_currency,
            fx_source_currency=fx_source,
            fx_target_currency=fx_target,
            spot_conversion=quote_values[fx_key],
            reset_reference_date=reset_reference,
            settlement_days=settlement_days,
            calendar=eur_basis_calendar,
            fx_calendar=eur_basis_calendar,
            roll=_roll(basis_convention.get("RollConvention", "")),
            coupon_tenor=eur3m_index.tenor(),
            reference_index=index_map[spread_id],
            reset_index=index_map[flat_id],
            fixed_source_discount=eur.eur1d,
            fixed_target_discount=usd.usd1d,
            calibrate_currency=source_currency,
            day_counter=ql.Actual365Fixed(),
        )
        resettable_quotes = tuple(ResettableBasisQuote(
            key, key.rsplit("/", 1)[1], quote_values[key]) for key in eur_basis_keys)
        resettable_cashflows = tuple(CurveBuildingRawCashflowGroup(
            "EUR-IN-USD", "XCCY Resettable Swap", target_currency,
            ((source_currency, quote_values[fx_key]), (target_currency, 1.0)),
            resettable_cross_currency_basis_cashflows(
                asof=resolved_asof,
                quote=quote,
                source_currency=source_currency,
                target_currency=target_currency,
                spot_conversion=quote_values[fx_key],
                reset_reference_date=reset_reference,
                settlement_days=settlement_days,
                calendar=eur_basis_calendar,
                fx_calendar=eur_basis_calendar,
                roll=_roll(basis_convention.get("RollConvention", "")),
                coupon_tenor=eur3m_index.tenor(),
                reference_index=index_map[spread_id],
                reset_index=index_map[flat_id],
                source_discount=eur_in_usd,
                target_discount=usd.usd1d,
                helper_pillar_date=ql.Date.from_date(pillar.maturity),
            ),
        ) for quote, pillar in zip(resettable_quotes, resettable_pillars))
        eur_pillars = eur_fx_pillars + tuple(CurveBuildingRawPillar(
            "EUR-IN-USD", item.key, item.quote, item.maturity,
            item.implied_quote, item.residual) for item in resettable_pillars)
    else:
        resettable_cashflows = ()
        for key in eur_basis_keys:
            quote = quote_values[key]
            helper = ql.MtMCrossCurrencyBasisSwapRateHelper(
                ql.QuoteHandle(ql.SimpleQuote(quote)), _period(key.rsplit("/", 1)[1]),
                int(basis_convention.get("SettlementDays", "2")), eur_basis_calendar,
                _roll(basis_convention.get("RollConvention", "MF")), False,
                eur3m_index, usd3m_index, ql.YieldTermStructureHandle(usd.usd1d),
                False, True, False,
            )
            eur_helpers.append((key, quote, helper))
        eur_in_usd, eur_pillars, _ = _bootstrap(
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
    gbp_in_usd, gbp_pillars, _ = _bootstrap(
        "GBP-IN-USD", gbp_helpers, asof=resolved_asof,
        day_counter=ql.Actual365Fixed(), extrapolate=True)

    ratio_curve = build_discount_ratio_curve(
        resolved_asof, eur.eur1d, gbp_in_usd, eur_in_usd,
        ql.Actual365Fixed(), extrapolate=True,
    )
    return {
        "EUR-IN-USD": eur_in_usd,
        "GBP-IN-USD": gbp_in_usd,
        "GBP-IN-EUR": ratio_curve,
    }, eur_pillars + gbp_pillars, resettable_cashflows
